"""
================================================================================
MODUL: GERCEK DONANIM FIZIKLI RL BENZETIM ORTAMI (TURRET ENV / GYMNASIUM)
================================================================================
Bu modul, gercek taret donaniminin olculmus fiziksel kisitlarini:
1. Donanim tasima gecikmesi (Transport Delay Buffer: 33-100 ms / 1-3 kare rastgelelestirme)
2. Gercek servo olu bolgesi (Deadband: 0.10 derece) ve 1.20 derece disli boslugu
3. Kare basi maksimum adim: 1.50 derece (30 FPS'te 45 derece/s)
4. 1. Derece viskoz motor gecikmesi (Actuator Time Constant: tau = 35-65 ms)
5. Logitech C270 gercek optik modeli (H_FOV = 48.8 derece, V_FOV = 28.6 derece)
6. Domain Randomization (YOLO gurultusu, degisken gecikme, oransal FPS dalgalanmasi)
7. Eylem Gecmisi (Action History - 2 adimlik boru hatti farkindaligi)
8. Progress odulu: r = k_p*(e_prev^2 - e^2) - k_e*e^2
   - lambda_u*|u|^2 - mu_du*|du|^2 + bullseye
birebir iceren ve Bryson Kurali ile normalize edilmis 11 boyutlu Gymnasium ortamidir.
================================================================================
"""

from collections import deque
import math
import gymnasium as gym
from gymnasium import spaces
import numpy as np

import sys
from pathlib import Path

_current_dir = Path(__file__).resolve().parent
_turret_fcs_dir = _current_dir.parent
_project_root = _turret_fcs_dir.parent
for _p in [str(_turret_fcs_dir), str(_project_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from turret_fcs.config import CONFIG
    from turret_fcs.rl.sysid_profile import (
        SysIDProfile,
        apply_centered_backlash,
        default_sysid_profile,
        load_sysid_profile,
    )
except (ImportError, ValueError):
    from config import CONFIG
    from sysid_profile import (
        SysIDProfile,
        apply_centered_backlash,
        default_sysid_profile,
        load_sysid_profile,
    )


class TurretEnv(gym.Env):
    """
    Gercek servo dinamigi, olu bolge, donanim gecikmesi, Domain Randomization,
    eylem gecmisi ve sakinlik sartli Bryson normalizasyonlu FCS ortami.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        render_mode=None,
        dt=0.033,
        latency_steps=3,
        lambda_u=CONFIG.rl.lambda_u,
        mu_du=CONFIG.rl.mu_du,
        progress_gain=CONFIG.rl.progress_gain,
        error_gain=CONFIG.rl.error_gain,
        backlash_deg=None,
        enable_randomization=True,
        action_history_len=4,
        include_gear_dir=True,
        d_err_ema_alpha=None,
        sysid_profile=None,
        ode_tau_s=0.0,
        scenario_mix="legacy",
        correlated_jitter=False,
        fractional_delay_dr=False,
        zero_wrapper_reward=False,
        obs_mode="legacy_15",
        privileged_critic=False,
        l1_u=0.012,
        l1_du=0.035,
        hinge_tol_deg=0.20,
        precision_gain=0.30,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.base_dt = float(dt)
        self.base_latency_steps = int(latency_steps)
        self.latency_steps = self.base_latency_steps
        self.obs_queue = deque(maxlen=self.latency_steps + 1)
        self.enable_randomization = enable_randomization
        self.ode_tau_s = max(0.0, float(ode_tau_s))
        self.scenario_mix = str(scenario_mix)
        self.correlated_jitter = bool(correlated_jitter)
        self.fractional_delay_dr = bool(fractional_delay_dr)
        self.zero_wrapper_reward = bool(zero_wrapper_reward)
        self.obs_mode = str(obs_mode)
        if self.obs_mode not in ("legacy_15", "raw_history_21"):
            raise ValueError(f"Desteklenmeyen obs_mode: {self.obs_mode}")
        self.privileged_critic = bool(privileged_critic)
        self.l1_u = max(0.0, float(l1_u))
        self.l1_du = max(0.0, float(l1_du))
        self.hinge_tol_deg = max(0.0, float(hinge_tol_deg))
        self.precision_gain = max(0.0, float(precision_gain))

        if sysid_profile is False:
            profile, loaded = default_sysid_profile(), False
        elif isinstance(sysid_profile, SysIDProfile):
            profile, loaded = sysid_profile, True
        else:
            profile, loaded = load_sysid_profile(None if sysid_profile is None else Path(sysid_profile))

        self.sysid_profile = profile
        self.sysid_loaded = bool(loaded)

        # Progress odulu: r = k_p * (e_prev^2 - e^2) - k_e * e^2
        #                - lambda_u * |u|^2 - mu_du * |du|^2 + bullseye
        self.lambda_u = float(lambda_u)
        self.mu_du = float(mu_du)
        self.progress_gain = float(progress_gain)
        self.error_gain = float(error_gain)
        if backlash_deg is not None:
            bl_val = max(0.0, float(backlash_deg))
            self.backlash_pan_deg = bl_val
            self.backlash_tilt_deg = bl_val
            self.backlash_deg = bl_val
            self._backlash_explicit = True
        else:
            self.backlash_pan_deg = max(0.0, float(profile.backlash_pan_deg))
            self.backlash_tilt_deg = max(0.0, float(profile.backlash_tilt_deg))
            self.backlash_deg = 0.5 * (self.backlash_pan_deg + self.backlash_tilt_deg)
            self._backlash_explicit = False
        self.lock_streak = 0

        # 1. Logitech C270 Gercek Donanim Optik Parametreleri (SSOT)
        self.screen_w = float(CONFIG.optics.default_width)
        self.screen_h = float(CONFIG.optics.default_height)
        self.center_x = self.screen_w / 2.0
        self.center_y = self.screen_h / 2.0
        self.fx = CONFIG.optics.compute_fx(int(self.screen_w))
        self.fy = CONFIG.optics.compute_fy(int(self.screen_h))
        self._hinge_tol_x = (
            math.tan(math.radians(self.hinge_tol_deg)) * self.fx / (self.screen_w / 2.0)
            if self.hinge_tol_deg > 0.0
            else 0.0
        )
        self._hinge_tol_y = (
            math.tan(math.radians(self.hinge_tol_deg)) * self.fy / (self.screen_h / 2.0)
            if self.hinge_tol_deg > 0.0
            else 0.0
        )

        # 2. Gercek Donanim Mekanik ve Servo Sinirlari (SSOT / SysID)
        self.max_pan_deg = CONFIG.mount.pan_limit_max
        self.max_tilt_deg = CONFIG.mount.tilt_limit_max
        self.max_step_pan_deg = CONFIG.actuator.max_step_pan_deg
        self.max_step_tilt_deg = CONFIG.actuator.max_step_tilt_deg
        self.tau_pan_s = float(profile.tau_pan_s)
        self.tau_tilt_up_s = float(profile.tau_tilt_up_s)
        self.tau_tilt_down_s = float(profile.tau_tilt_down_s)
        self.servo_tau = float(profile.tau_pan_s)
        self.deadband_pan_deg = float(profile.deadband_pan_deg)
        self.deadband_tilt_deg = float(profile.deadband_tilt_deg)
        self.servo_deadband = float(profile.deadband_pan_deg)
        self.gain_pan = float(profile.gain_pan)
        self.gain_tilt = float(profile.gain_tilt)
        self.delay_mean_s = float(profile.delay_mean_s)
        self.delay_std_s = float(profile.delay_std_s)
        self.max_speed_pan_dps = float(profile.max_speed_pan_dps)
        self.max_speed_tilt_up_dps = float(profile.max_speed_tilt_up_dps)
        self.max_speed_tilt_down_dps = float(profile.max_speed_tilt_down_dps)
        self.yolo_noise_std = CONFIG.rl.yolo_noise_std

        self._sim_time_s = 0.0
        self._active_delay_s = self.delay_mean_s
        self._obs_time_queue = deque(maxlen=16)
        self._ep_tau_pan_s = self.tau_pan_s
        self._ep_tau_tilt_up_s = self.tau_tilt_up_s
        self._ep_tau_tilt_down_s = self.tau_tilt_down_s
        self._ep_backlash_pan_deg = self.backlash_pan_deg
        self._ep_backlash_tilt_deg = self.backlash_tilt_deg
        self._ep_deadband_pan_deg = self.deadband_pan_deg
        self._ep_deadband_tilt_deg = self.deadband_tilt_deg
        self._ep_gain_pan = self.gain_pan
        self._ep_gain_tilt = self.gain_tilt

        # 3. Bryson Kurali ile Normalizasyon Olcekleri (RL cikarimi ile ayni kaynak)
        self.d_err_scale = CONFIG.rl.d_err_scale
        self.d_err_ema_alpha = (
            float(CONFIG.rl.d_err_ema_alpha)
            if d_err_ema_alpha is None
            else float(d_err_ema_alpha)
        )
        self.dist_min_m = CONFIG.rl.dist_min_m
        self.dist_max_m = CONFIG.rl.dist_max_m

        # Eylem Uzayı: [-1.0, 1.0] araliginda normalize motor adimi
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # 9 / 15-D (legacy_15) veya 21-D ham gecmis (+ opsiyonel 9-D Privileged Critic = 30-D)
        self.action_history_len = max(2, int(action_history_len))
        self.include_gear_dir = bool(include_gear_dir)
        self.err_history_len = 6
        if self.obs_mode == "raw_history_21":
            actor_dim = 2 * self.err_history_len + 1 + 2 * 4
            priv_dim = 9 if self.privileged_critic else 0
            obs_dim = actor_dim + priv_dim
            low = -np.ones(obs_dim, dtype=np.float32)
            high = np.ones(obs_dim, dtype=np.float32)
            low[0:12] = -1.5
            high[0:12] = 1.5
            if priv_dim > 0:
                low[actor_dim:] = -3.0
                high[actor_dim:] = 3.0
        else:
            obs_dim = 5 + 2 * self.action_history_len + (2 if self.include_gear_dir else 0)
            low = -np.ones(obs_dim, dtype=np.float32)
            high = np.ones(obs_dim, dtype=np.float32)
            low[0:2] = -1.5
            high[0:2] = 1.5
        self.observation_space = spaces.Box(
            low=low,
            high=high,
            dtype=np.float32,
        )
        self.err_history = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(self.err_history_len)],
            maxlen=self.err_history_len,
        )
        self._prev_target_az_el = (0.0, 0.0)
        self._target_ang_vel_dps = (0.0, 0.0)

        self.turret_pan = 0.0
        self.turret_tilt = 0.0
        self.actual_pan_step = 0.0
        self.actual_tilt_step = 0.0
        self.cmd_pan_deg = 0.0
        self.cmd_tilt_deg = 0.0
        self.servo_lag_pan_deg = 0.0
        self.servo_lag_tilt_deg = 0.0
        self.backlash_pan_out = 0.0
        self.backlash_tilt_out = 0.0
        self.ode_pan_deg = 0.0
        self.ode_tilt_deg = 0.0
        self._ep_ode_tau_s = self.ode_tau_s
        self._jit_w = np.array([7.3, 17.1, 9.7, 21.3], dtype=np.float64)
        self._jit_phi = np.zeros(4, dtype=np.float64)
        self._jit_amp = 2.5
        self._sine_ax = 0.0
        self._sine_ay = 0.0
        self._sine_wx = 0.0
        self._sine_wy = 0.0
        self._phase2 = 0.0
        self.gear_dir_pan = 0.0
        self.gear_dir_tilt = 0.0
        self.prev_e_sq = None
        self.init_err_sign = np.zeros(2, dtype=np.float32)
        self.prev_true_err_norm = np.zeros(2, dtype=np.float32)
        self.target_pos_3d = np.zeros(3, dtype=np.float32)
        self.target_vel_3d = np.zeros(3, dtype=np.float32)
        self.last_err = np.zeros(2, dtype=np.float32)
        self.d_err_filt = np.zeros(2, dtype=np.float32)
        self.last_action = np.zeros(2, dtype=np.float32)
        self.act_history = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(self.action_history_len)],
            maxlen=self.action_history_len,
        )
        self.act_hist_1 = np.zeros(2, dtype=np.float32)
        self.act_hist_2 = np.zeros(2, dtype=np.float32)
        self.last_pixel_pos = (self.center_x, self.center_y)
        self.true_err_norm = np.zeros(2, dtype=np.float32)
        self.trajectory_type = "linear"
        self.step_count = 0
        self.max_steps = CONFIG.rl.episode_steps
        self.dt = self.base_dt

    def _get_sensor_obs(self):
        """Kamera ve sensor olcumlerinden olusan 7-boyutlu fiziksel gozlemi hesaplar."""
        # 3B hedef koordinatlarindan taret acilarina projeksiyon
        target_azimuth = math.degrees(math.atan2(self.target_pos_3d[0], max(0.1, self.target_pos_3d[2])))
        target_elevation = math.degrees(
            math.atan2(self.target_pos_3d[1], max(0.1, math.hypot(self.target_pos_3d[0], self.target_pos_3d[2])))
        )

        rel_pan = float(np.clip(target_azimuth - self.turret_pan, -80.0, 80.0))
        rel_tilt = float(np.clip(target_elevation - self.turret_tilt, -80.0, 80.0))

        px = self.center_x + math.tan(math.radians(rel_pan)) * self.fx
        py = self.center_y - math.tan(math.radians(rel_tilt)) * self.fy

        # Domain Randomization: Korelasyonlu (Webots benzeri) + Gauss YOLO tespit kutusu titresimi
        if self.enable_randomization and (self.yolo_noise_std > 0 or self.correlated_jitter):
            if self.correlated_jitter:
                t_s = float(self._sim_time_s)
                jx_sin = self._jit_amp * (
                    0.65 * math.sin(self._jit_w[0] * t_s + self._jit_phi[0])
                    + 0.35 * math.sin(self._jit_w[1] * t_s + self._jit_phi[1])
                )
                jy_sin = self._jit_amp * (
                    0.60 * math.sin(self._jit_w[2] * t_s + self._jit_phi[2])
                    + 0.40 * math.sin(self._jit_w[3] * t_s + self._jit_phi[3])
                )
                g_std = 0.5 * max(0.0, float(self.yolo_noise_std))
                noise_x = jx_sin + (float(self.np_random.normal(0.0, g_std)) if g_std > 0 else 0.0)
                noise_y = jy_sin + (float(self.np_random.normal(0.0, g_std)) if g_std > 0 else 0.0)
            else:
                noise_x = float(self.np_random.normal(0.0, self.yolo_noise_std))
                noise_y = float(self.np_random.normal(0.0, self.yolo_noise_std))
        else:
            noise_x, noise_y = 0.0, 0.0

        px_noisy = px + noise_x
        py_noisy = py + noise_y
        self.last_pixel_pos = (float(px_noisy), float(py_noisy))

        # Gercek (gurultusuz) hedef hatasi: odul fonksiyonu YOLO gurultusunu kovalamasin
        true_err_x = float(np.clip((px - self.center_x) / (self.screen_w / 2.0), -1.5, 1.5))
        true_err_y = float(np.clip((py - self.center_y) / (self.screen_h / 2.0), -1.5, 1.5))
        self.true_err_norm = np.array([true_err_x, true_err_y], dtype=np.float32)

        # 1. Hata (Ekran yaricapina gore Bryson normalizasyonu - kamera olcumu)
        err_x_norm = np.clip((px_noisy - self.center_x) / (self.screen_w / 2.0), -1.5, 1.5)
        err_y_norm = np.clip((py_noisy - self.center_y) / (self.screen_h / 2.0), -1.5, 1.5)

        # 2. Hata Turevi (Dusuk geciren filtreli / EMA smoothed - gurultuden arindirilmis)
        if self.last_err is None:
            self.d_err_filt = np.zeros(2, dtype=np.float32)
            d_err_x = 0.0
            d_err_y = 0.0
        else:
            raw_d_err_x = (err_x_norm - self.last_err[0]) / max(self.dt, 1e-4) * self.d_err_scale
            raw_d_err_y = (err_y_norm - self.last_err[1]) / max(self.dt, 1e-4) * self.d_err_scale
            self.d_err_filt[0] = self.d_err_ema_alpha * raw_d_err_x + (1.0 - self.d_err_ema_alpha) * self.d_err_filt[0]
            self.d_err_filt[1] = self.d_err_ema_alpha * raw_d_err_y + (1.0 - self.d_err_ema_alpha) * self.d_err_filt[1]
            d_err_x = float(np.clip(self.d_err_filt[0], -1.0, 1.0))
            d_err_y = float(np.clip(self.d_err_filt[1], -1.0, 1.0))
        self.last_err = np.array([err_x_norm, err_y_norm], dtype=np.float32)

        # 3. Mesafe Normalizasyonu
        target_dist = float(np.linalg.norm(self.target_pos_3d))
        dist_norm = np.clip((target_dist - self.dist_min_m) / (self.dist_max_m - self.dist_min_m), 0.0, 1.0) * 2.0 - 1.0

        return np.array(
            [
                err_x_norm,
                err_y_norm,
                d_err_x,
                d_err_y,
                dist_norm,
            ],
            dtype=np.float32,
        )

    def _interp_delayed_sensor(self) -> np.ndarray:
        """SysID modunda kesirli tasima gecikmesi icin zaman tamponundan lineer interpolasyon yapar."""
        n = len(self._obs_time_queue)
        if n == 0:
            return self._get_sensor_obs()
        target_t = self._sim_time_s - self._active_delay_s
        items = list(self._obs_time_queue)
        if target_t <= items[0][0]:
            return items[0][1]
        if target_t >= items[-1][0]:
            return items[-1][1]
        for idx in range(1, n):
            t1, v1 = items[idx]
            if t1 >= target_t:
                t0, v0 = items[idx - 1]
                span = t1 - t0
                if span <= 1e-9:
                    return v1
                w = (target_t - t0) / span
                return (v0 + w * (v1 - v0)).astype(np.float32)
        return items[-1][1]

    def _get_delayed_sensor(self) -> np.ndarray:
        if (self.sysid_loaded or self.fractional_delay_dr) and len(self._obs_time_queue) > 0:
            return self._interp_delayed_sensor()
        return self.obs_queue[0] if (len(self.obs_queue) > 0) else self._get_sensor_obs()

    def _get_obs(self, delayed_sensor: np.ndarray | None = None):
        """
        legacy_15: Gecikmeli kamera sensor verisi (5D) + eylem gecmisi + gear_dir.
        raw_history_21: 6-kare ham hata + dist + 4-kare taze eylem (+ opsiyonel 9D privileged critic).
        """
        ds = self._get_delayed_sensor() if delayed_sensor is None else delayed_sensor
        if self.obs_mode == "raw_history_21":
            actor_obs = np.concatenate(
                [
                    *list(self.err_history),
                    np.array([float(ds[4])], dtype=np.float32),
                    *list(self.act_history)[:4],
                ],
                dtype=np.float32,
            )
            if not self.privileged_critic:
                return actor_obs
            bl_active = (
                0.5 * (self._ep_backlash_pan_deg + self._ep_backlash_tilt_deg)
                if self.sysid_loaded
                else self.backlash_deg
            )
            tau_active = self._ep_tau_pan_s if self.sysid_loaded else self.servo_tau
            delay_active = (
                self._active_delay_s
                if (self.sysid_loaded or self.fractional_delay_dr)
                else (self.latency_steps * self.dt)
            )
            priv = np.clip(
                np.array(
                    [
                        float(self.true_err_norm[0]),
                        float(self.true_err_norm[1]),
                        float(self._target_ang_vel_dps[0]) / 30.0,
                        float(self._target_ang_vel_dps[1]) / 20.0,
                        float(self.gear_dir_pan),
                        float(self.gear_dir_tilt),
                        (float(bl_active) - 1.61) / 0.5,
                        (float(tau_active) - 0.030) / 0.015,
                        (float(delay_active) - 0.105) / 0.040,
                    ],
                    dtype=np.float32,
                ),
                -3.0,
                3.0,
            )
            return np.concatenate([actor_obs, priv], dtype=np.float32)

        parts = [ds] + list(self.act_history)
        if self.include_gear_dir:
            parts.append(np.array([self.gear_dir_pan, self.gear_dir_tilt], dtype=np.float32))
        return np.concatenate(parts, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.lock_streak = 0
        self.turret_pan = 0.0
        self.turret_tilt = 0.0
        self.actual_pan_step = 0.0
        self.actual_tilt_step = 0.0
        self.cmd_pan_deg = 0.0
        self.cmd_tilt_deg = 0.0
        self.servo_lag_pan_deg = 0.0
        self.servo_lag_tilt_deg = 0.0
        self.backlash_pan_out = 0.0
        self.backlash_tilt_out = 0.0
        self.ode_pan_deg = 0.0
        self.ode_tilt_deg = 0.0
        self._ep_ode_tau_s = self.ode_tau_s
        self._jit_w = np.array([7.3, 17.1, 9.7, 21.3], dtype=np.float64)
        self._jit_phi = np.zeros(4, dtype=np.float64)
        self._jit_amp = 2.5
        self._sine_ax = 0.0
        self._sine_ay = 0.0
        self._sine_wx = 0.0
        self._sine_wy = 0.0
        self._phase2 = 0.0
        self.gear_dir_pan = 0.0
        self.gear_dir_tilt = 0.0
        self.prev_e_sq = None
        self.init_err_sign = np.zeros(2, dtype=np.float32)
        self.prev_true_err_norm = np.zeros(2, dtype=np.float32)
        self.last_err = None
        self.d_err_filt = np.zeros(2, dtype=np.float32)
        self.last_action = np.zeros(2, dtype=np.float32)
        self.act_history = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(self.action_history_len)],
            maxlen=self.action_history_len,
        )
        self.act_hist_1 = np.zeros(2, dtype=np.float32)
        self.act_hist_2 = np.zeros(2, dtype=np.float32)

        self._sim_time_s = 0.0
        self._obs_time_queue.clear()

        if self.ode_tau_s > 0.0:
            self._ep_ode_tau_s = (
                float(self.np_random.uniform(0.65, 1.45) * self.ode_tau_s)
                if self.enable_randomization
                else self.ode_tau_s
            )
        else:
            self._ep_ode_tau_s = 0.0

        if self.correlated_jitter and self.enable_randomization:
            self._jit_w = self.np_random.uniform(5.0, 22.0, size=4)
            self._jit_phi = self.np_random.uniform(0.0, 2.0 * math.pi, size=4)
            self._jit_amp = float(self.np_random.uniform(1.5, 3.8))

        if self.sysid_loaded:
            bl_pan_base = self.backlash_deg if self._backlash_explicit else self.backlash_pan_deg
            bl_tilt_base = self.backlash_deg if self._backlash_explicit else self.backlash_tilt_deg
            if self.enable_randomization:
                self._ep_tau_pan_s = float(self.np_random.uniform(0.85, 1.15) * self.tau_pan_s)
                self._ep_tau_tilt_up_s = float(self.np_random.uniform(0.85, 1.15) * self.tau_tilt_up_s)
                self._ep_tau_tilt_down_s = float(self.np_random.uniform(0.85, 1.15) * self.tau_tilt_down_s)
                self._ep_backlash_pan_deg = float(self.np_random.uniform(0.85, 1.15) * bl_pan_base)
                self._ep_backlash_tilt_deg = float(self.np_random.uniform(0.85, 1.15) * bl_tilt_base)
                self._ep_deadband_pan_deg = float(self.np_random.uniform(0.85, 1.15) * self.deadband_pan_deg)
                self._ep_deadband_tilt_deg = float(self.np_random.uniform(0.85, 1.15) * self.deadband_tilt_deg)
                self._ep_gain_pan = float(self.np_random.uniform(0.95, 1.05) * self.gain_pan)
                self._ep_gain_tilt = float(self.np_random.uniform(0.95, 1.05) * self.gain_tilt)
                self._active_delay_s = float(
                    np.clip(self.np_random.normal(self.delay_mean_s, max(self.delay_std_s, 0.008)), 0.025, 0.180)
                )
                self.dt = float(
                    np.clip(
                        self.np_random.normal(self.sysid_profile.dt_mean_s, max(self.sysid_profile.dt_std_s, 0.002)),
                        0.020,
                        0.060,
                    )
                )
                self.yolo_noise_std = float(
                    self.np_random.uniform(CONFIG.rl.yolo_noise_std_min, CONFIG.rl.yolo_noise_std_max)
                )
            else:
                self._ep_tau_pan_s = self.tau_pan_s
                self._ep_tau_tilt_up_s = self.tau_tilt_up_s
                self._ep_tau_tilt_down_s = self.tau_tilt_down_s
                self._ep_backlash_pan_deg = bl_pan_base
                self._ep_backlash_tilt_deg = bl_tilt_base
                self._ep_deadband_pan_deg = self.deadband_pan_deg
                self._ep_deadband_tilt_deg = self.deadband_tilt_deg
                self._ep_gain_pan = self.gain_pan
                self._ep_gain_tilt = self.gain_tilt
                self._active_delay_s = self.delay_mean_s
                self.dt = float(self.sysid_profile.dt_mean_s)
                self.yolo_noise_std = 0.0

            self.servo_tau = self._ep_tau_pan_s
            self.servo_deadband = self._ep_deadband_pan_deg
            self.backlash_deg = 0.5 * (self._ep_backlash_pan_deg + self._ep_backlash_tilt_deg)
            self.latency_steps = max(1, int(round(self._active_delay_s / max(self.dt, 1e-3))))
            self.obs_queue = deque(maxlen=self.latency_steps + 1)
        else:
            # Domain Randomization: 77.541 karelik gercek telemetri verisine dayali olasiliksal dagilim
            if self.enable_randomization:
                # 1. Donanim gecikmesi (%15 hafif yuk 2 kare / %70 nominal 3 kare / %15 yuk 4 kare veya kesirli DR)
                if self.fractional_delay_dr:
                    self._active_delay_s = float(self.np_random.uniform(0.075, 0.140))
                else:
                    self.latency_steps = int(self.np_random.choice([2, 3, 4], p=[0.15, 0.70, 0.15]))
                    self.obs_queue = deque(maxlen=self.latency_steps + 1)

                # 2. Gercek telemetri FPS dagilimi (%55 nominal 28.5-30 FPS, %35 yuk 22-28.5 FPS, %10 spike 18-22 FPS)
                fps_mode = str(self.np_random.choice(["nominal", "load", "drop"], p=[0.55, 0.35, 0.10]))
                if fps_mode == "nominal":
                    self.dt = float(self.np_random.uniform(0.0333, 0.0350))
                elif fps_mode == "load":
                    self.dt = float(self.np_random.uniform(0.0350, 0.0455))
                else:
                    self.dt = float(self.np_random.uniform(0.0455, 0.0555))

                if self.fractional_delay_dr:
                    self.latency_steps = max(1, int(round(self._active_delay_s / max(self.dt, 1e-3))))
                    self.obs_queue = deque(maxlen=self.latency_steps + 1)

                # 3. Servo dinamigi (olculen 30.0 ms etrafinda)
                self.servo_tau = float(self.np_random.uniform(CONFIG.rl.servo_tau_min_s, CONFIG.rl.servo_tau_max_s))
                self.servo_deadband = float(self.np_random.uniform(0.08, 0.12))

                # 4. Disli boslugu (Gercek donanim olcumu 1.61 deg etrafinda domain randomization)
                if not self._backlash_explicit:
                    base_backlash = float(CONFIG.actuator.backlash_deg)  # 1.61 deg (System ID olcumu)
                    self.backlash_deg = float(self.np_random.uniform(base_backlash * 0.85, base_backlash * 1.15))

                self.yolo_noise_std = float(self.np_random.uniform(CONFIG.rl.yolo_noise_std_min, CONFIG.rl.yolo_noise_std_max))
            else:
                if self.fractional_delay_dr:
                    self._active_delay_s = 0.105
                    self.latency_steps = max(1, int(round(self._active_delay_s / max(self.base_dt, 1e-3))))
                else:
                    self.latency_steps = self.base_latency_steps
                self.obs_queue = deque(maxlen=self.latency_steps + 1)
                self.servo_tau = float(CONFIG.mount.servo_tau)  # 0.0300 s (SSOT olculen zaman sabiti)
                self.servo_deadband = float(CONFIG.actuator.servo_deadband_deg)  # 0.10 deg
                self.dt = self.base_dt
                self.yolo_noise_std = 0.0

        if self.scenario_mix == "balanced":
            scenarios = [
                "corner_static",
                "near_lock",
                "static",
                "slow_linear",
                "sine_agile",
                "figure8",
                "zigzag",
                "evasive",
            ]
            probs = (
                [0.20, 0.16, 0.09, 0.08, 0.22, 0.14, 0.06, 0.05]
                if self.zero_wrapper_reward
                else [0.20, 0.15, 0.05, 0.10, 0.22, 0.15, 0.08, 0.05]
            )
            self.trajectory_type = str(self.np_random.choice(scenarios, p=probs))
        else:
            scenarios = ["corner_static", "static", "near_lock", "slow_linear", "zigzag", "circular"]
            self.trajectory_type = str(self.np_random.choice(scenarios, p=[0.30, 0.15, 0.25, 0.20, 0.05, 0.05]))

        if self.trajectory_type == "corner_static":
            start_z = float(self.np_random.uniform(1.2, 3.2))
            sign_p = float(self.np_random.choice([-1.0, 1.0]))
            sign_t = float(self.np_random.choice([-1.0, 1.0]))
            pan_deg = sign_p * float(self.np_random.uniform(10.0, 20.0))
            tilt_deg = sign_t * float(self.np_random.uniform(3.0, 9.0))
            start_x = start_z * math.tan(math.radians(pan_deg))
            start_y = math.hypot(start_x, start_z) * math.tan(math.radians(tilt_deg))
            pre_dir = float(self.np_random.choice([-1.0, 1.0]))
            pan_bl_active = self._ep_backlash_pan_deg if self.sysid_loaded else self.backlash_deg
            self.cmd_pan_deg = pre_dir * (0.5 * pan_bl_active)
            self.servo_lag_pan_deg = self.cmd_pan_deg
            self.gear_dir_pan = pre_dir
            if self.zero_wrapper_reward:
                pre_dir_t = float(self.np_random.choice([-1.0, 1.0]))
                tilt_bl_active = self._ep_backlash_tilt_deg if self.sysid_loaded else self.backlash_deg
                self.cmd_tilt_deg = pre_dir_t * (0.5 * tilt_bl_active)
                self.servo_lag_tilt_deg = self.cmd_tilt_deg
                self.gear_dir_tilt = pre_dir_t
            self.target_vel_3d = np.zeros(3, dtype=np.float32)
        elif self.trajectory_type == "near_lock":
            # Kilit yakini salinimi ve ters-yonlu disli boslugu senaryosu (0.5 - 2.5 deg ofset)
            start_z = float(self.np_random.uniform(1.0, 3.0))
            start_x = float(self.np_random.uniform(-0.08, 0.08))
            start_y = float(self.np_random.uniform(-0.05, 0.05))
            # Disliyi ters tarafa yasli baslat ki ajan boslugu gercekten hissetsin
            pre_dir = float(self.np_random.choice([-1.0, 1.0]))
            pan_bl_active = self._ep_backlash_pan_deg if self.sysid_loaded else self.backlash_deg
            self.cmd_pan_deg = pre_dir * (0.5 * pan_bl_active)
            self.servo_lag_pan_deg = self.cmd_pan_deg
            self.gear_dir_pan = pre_dir
            if self.zero_wrapper_reward:
                pre_dir_t = float(self.np_random.choice([-1.0, 1.0]))
                tilt_bl_active = self._ep_backlash_tilt_deg if self.sysid_loaded else self.backlash_deg
                self.cmd_tilt_deg = pre_dir_t * (0.5 * tilt_bl_active)
                self.servo_lag_tilt_deg = self.cmd_tilt_deg
                self.gear_dir_tilt = pre_dir_t
            self.target_vel_3d = np.zeros(3, dtype=np.float32)
        elif self.trajectory_type == "static" and self.zero_wrapper_reward:
            start_z = float(self.np_random.uniform(1.4, 2.8))
            if float(self.np_random.random()) < 0.5:
                start_x = float(self.np_random.uniform(-0.08, 0.08))
                sign_t = float(self.np_random.choice([-1.0, 1.0]))
                start_y = sign_t * float(self.np_random.uniform(0.12, 0.30))
            else:
                start_x = float(self.np_random.uniform(-0.55, 0.55))
                start_y = float(self.np_random.uniform(-0.22, 0.22))
            pre_dir_p = float(self.np_random.choice([-1.0, 1.0]))
            pre_dir_t = float(self.np_random.choice([-1.0, 1.0]))
            pan_bl_active = self._ep_backlash_pan_deg if self.sysid_loaded else self.backlash_deg
            tilt_bl_active = self._ep_backlash_tilt_deg if self.sysid_loaded else self.backlash_deg
            self.cmd_pan_deg = pre_dir_p * (0.5 * pan_bl_active)
            self.servo_lag_pan_deg = self.cmd_pan_deg
            self.gear_dir_pan = pre_dir_p
            self.cmd_tilt_deg = pre_dir_t * (0.5 * tilt_bl_active)
            self.servo_lag_tilt_deg = self.cmd_tilt_deg
            self.gear_dir_tilt = pre_dir_t
        elif self.trajectory_type == "sine_agile":
            start_z = float(self.np_random.uniform(1.1, 3.2))
            dist_scale = start_z / 1.615
            self._sine_ax = float(self.np_random.uniform(0.30, 0.60)) * dist_scale
            self._sine_ay = float(self.np_random.uniform(0.08, 0.18)) * dist_scale
            self._sine_wx = float(self.np_random.uniform(0.55, 0.90))
            self._sine_wy = float(self.np_random.uniform(0.65, 1.05))
            self.phase = float(self.np_random.uniform(0.0, 2.0 * math.pi))
            self._phase2 = float(self.np_random.uniform(0.0, 2.0 * math.pi))
            start_x = self._sine_ax * math.sin(self.phase)
            start_y = self._sine_ay * math.sin(self._phase2)
        elif self.trajectory_type == "figure8":
            start_z = float(self.np_random.uniform(1.1, 3.2))
            dist_scale = start_z / 1.615
            self._sine_ax = float(self.np_random.uniform(0.32, 0.48)) * dist_scale
            self._sine_ay = float(self.np_random.uniform(0.10, 0.18)) * dist_scale
            self._sine_wx = float(self.np_random.uniform(0.50, 0.75))
            self._sine_wy = 2.0 * self._sine_wx
            self.phase = float(self.np_random.uniform(0.0, 2.0 * math.pi))
            start_x = self._sine_ax * math.sin(self.phase)
            start_y = self._sine_ay * math.sin(2.0 * self.phase)
        else:
            start_x = float(self.np_random.uniform(-0.75, 0.75))
            start_y = float(self.np_random.uniform(-0.28, 0.28))
            start_z = float(self.np_random.uniform(1.0, 3.2))

        self.target_pos_3d = np.array([start_x, start_y, start_z], dtype=np.float32)

        if self.trajectory_type in ("corner_static", "static", "near_lock"):
            self.target_vel_3d = np.zeros(3, dtype=np.float32)
        elif self.trajectory_type == "slow_linear":
            vx = float(self.np_random.uniform(-0.25, 0.25))
            vy = float(self.np_random.uniform(-0.10, 0.10))
            self.target_vel_3d = np.array([vx, vy, 0.0], dtype=np.float32)
        elif self.trajectory_type == "sine_agile":
            self.target_vel_3d = np.array(
                [
                    self._sine_ax * self._sine_wx * math.cos(self.phase),
                    self._sine_ay * self._sine_wy * math.cos(self._phase2),
                    0.0,
                ],
                dtype=np.float32,
            )
        elif self.trajectory_type == "figure8":
            self.target_vel_3d = np.array(
                [
                    self._sine_ax * self._sine_wx * math.cos(self.phase),
                    self._sine_ay * self._sine_wy * math.cos(2.0 * self.phase),
                    0.0,
                ],
                dtype=np.float32,
            )
        else:
            self.target_vel_3d = np.array([0.5 * float(self.np_random.choice([-1, 1])), 0.0, 0.0], dtype=np.float32)

        if self.trajectory_type not in ("sine_agile", "figure8"):
            self.phase = float(self.np_random.uniform(0, 2 * math.pi))

        sensor_obs = self._get_sensor_obs()
        az0 = math.degrees(math.atan2(self.target_pos_3d[0], max(0.1, self.target_pos_3d[2])))
        el0 = math.degrees(
            math.atan2(self.target_pos_3d[1], max(0.1, math.hypot(self.target_pos_3d[0], self.target_pos_3d[2])))
        )
        self._prev_target_az_el = (az0, el0)
        self._target_ang_vel_dps = (0.0, 0.0)

        if self.zero_wrapper_reward:
            ex_eff = max(0.0, abs(float(self.true_err_norm[0])) - self._hinge_tol_x)
            ey_eff = max(0.0, abs(float(self.true_err_norm[1])) - self._hinge_tol_y)
            self.prev_e_sq = ex_eff * ex_eff + ey_eff * ey_eff
        else:
            self.prev_e_sq = float(self.true_err_norm[0] ** 2 + self.true_err_norm[1] ** 2)
        self.init_err_sign = np.array(
            [
                math.copysign(1.0, float(self.true_err_norm[i])) if abs(float(self.true_err_norm[i])) > 0.08 else 0.0
                for i in (0, 1)
            ],
            dtype=np.float32,
        )
        self.prev_true_err_norm = self.true_err_norm.copy()
        self.obs_queue.clear()
        for _ in range(self.latency_steps + 1):
            self.obs_queue.append(sensor_obs.copy())
        self._obs_time_queue.clear()
        if self.sysid_loaded or self.fractional_delay_dr:
            self._obs_time_queue.append((0.0, sensor_obs.copy()))
        init_err_2d = np.array([float(sensor_obs[0]), float(sensor_obs[1])], dtype=np.float32)
        self.err_history = deque(
            [init_err_2d.copy() for _ in range(self.err_history_len)],
            maxlen=self.err_history_len,
        )

        return self._get_obs(delayed_sensor=sensor_obs), {}

    def _apply_backlash(self, target_deg, last_output_deg, backlash_deg=None):
        """Merkezlenmis tam genislikli (backlash_deg) mekanik disli boslugu modeli."""
        bl = self.backlash_deg if backlash_deg is None else float(backlash_deg)
        return apply_centered_backlash(target_deg, last_output_deg, bl)

    def step(self, action):
        self.step_count += 1
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        # =====================================================================
        # 1. TEMIZ EYLEM ESLEME (Sarmalayicisiz dogrudan motor adimi)
        # =====================================================================
        applied_action = action.copy()
        if self.sysid_loaded:
            cmd_pan_step = float(action[0]) * self.max_step_pan_deg * self._ep_gain_pan
            cmd_tilt_step = float(action[1]) * self.max_step_tilt_deg * self._ep_gain_tilt
            max_p = self.max_speed_pan_dps * self.dt
            cmd_pan_step = float(np.clip(cmd_pan_step, -max_p, max_p))
            if cmd_tilt_step >= 0.0:
                cmd_tilt_step = min(cmd_tilt_step, self.max_speed_tilt_up_dps * self.dt)
            else:
                cmd_tilt_step = max(cmd_tilt_step, -self.max_speed_tilt_down_dps * self.dt)
        else:
            cmd_pan_step = float(action[0]) * self.max_step_pan_deg
            cmd_tilt_step = float(action[1]) * self.max_step_tilt_deg

        # =====================================================================
        # 2. GERCEK SERVO AKTUATOR FIZIGI (STM32 0.1 deg Quant + ZOH Lag + Backlash)
        # =====================================================================
        # A) Inkremental komut biriktirici + mekanik limitler (fcs_comm + STM32 birebir)
        self.cmd_pan_deg = float(np.clip(self.cmd_pan_deg + cmd_pan_step, -self.max_pan_deg, self.max_pan_deg))
        self.cmd_tilt_deg = float(np.clip(self.cmd_tilt_deg + cmd_tilt_step, -self.max_tilt_deg, self.max_tilt_deg))

        if self.sysid_loaded:
            # B) Eksen-ayrik kuantalama / deadband
            q_pan = (
                round(self.cmd_pan_deg / self._ep_deadband_pan_deg) * self._ep_deadband_pan_deg
                if self._ep_deadband_pan_deg > 0.0
                else self.cmd_pan_deg
            )
            q_tilt = (
                round(self.cmd_tilt_deg / self._ep_deadband_tilt_deg) * self._ep_deadband_tilt_deg
                if self._ep_deadband_tilt_deg > 0.0
                else self.cmd_tilt_deg
            )
            # C) Yon-asimetrik ZOH 1. derece servo tepkisi
            alpha_pan = 1.0 - math.exp(-self.dt / max(1e-4, self._ep_tau_pan_s))
            tau_tilt_active = (
                self._ep_tau_tilt_up_s if q_tilt >= self.servo_lag_tilt_deg else self._ep_tau_tilt_down_s
            )
            alpha_tilt = 1.0 - math.exp(-self.dt / max(1e-4, tau_tilt_active))
            prev_lag_pan = self.servo_lag_pan_deg
            prev_lag_tilt = self.servo_lag_tilt_deg
            self.servo_lag_pan_deg += alpha_pan * (q_pan - self.servo_lag_pan_deg)
            self.servo_lag_tilt_deg += alpha_tilt * (q_tilt - self.servo_lag_tilt_deg)
            self.actual_pan_step = self.servo_lag_pan_deg - prev_lag_pan
            self.actual_tilt_step = self.servo_lag_tilt_deg - prev_lag_tilt
            bl_pan_lim = self._ep_backlash_pan_deg
            bl_tilt_lim = self._ep_backlash_tilt_deg
        else:
            # B) STM32 0.10 deg UART kuantalama (kalinti biriktirici cmd_pan_deg icinde korunur)
            if self.servo_deadband > 0.0:
                q_pan = round(self.cmd_pan_deg / self.servo_deadband) * self.servo_deadband
                q_tilt = round(self.cmd_tilt_deg / self.servo_deadband) * self.servo_deadband
            else:
                q_pan, q_tilt = self.cmd_pan_deg, self.cmd_tilt_deg

            # C) Tam ZOH 1. derece servo gecikmesi: 1 - exp(-dt / tau) (webots_hardware_interface ile birebir)
            alpha_zoh = 1.0 - math.exp(-self.dt / max(1e-4, self.servo_tau))
            prev_lag_pan = self.servo_lag_pan_deg
            prev_lag_tilt = self.servo_lag_tilt_deg
            self.servo_lag_pan_deg += alpha_zoh * (q_pan - self.servo_lag_pan_deg)
            self.servo_lag_tilt_deg += alpha_zoh * (q_tilt - self.servo_lag_tilt_deg)
            self.actual_pan_step = self.servo_lag_pan_deg - prev_lag_pan
            self.actual_tilt_step = self.servo_lag_tilt_deg - prev_lag_tilt
            bl_pan_lim = self.backlash_deg
            bl_tilt_lim = self.backlash_deg

        # D) Mekanik disli boslugu (backlash) + gozlemlenebilir temas yonu + 2. kademe ODE eylemsizligi
        prev_bl_pan = self.backlash_pan_out
        prev_bl_tilt = self.backlash_tilt_out
        bl_pan_out = float(
            np.clip(self._apply_backlash(self.servo_lag_pan_deg, self.backlash_pan_out, bl_pan_lim), -self.max_pan_deg, self.max_pan_deg)
        )
        bl_tilt_out = float(
            np.clip(self._apply_backlash(self.servo_lag_tilt_deg, self.backlash_tilt_out, bl_tilt_lim), -self.max_tilt_deg, self.max_tilt_deg)
        )
        self.backlash_pan_out = bl_pan_out
        self.backlash_tilt_out = bl_tilt_out

        if abs(bl_pan_out - prev_bl_pan) > 1e-4:
            self.gear_dir_pan = float(math.copysign(1.0, bl_pan_out - prev_bl_pan))
        if abs(bl_tilt_out - prev_bl_tilt) > 1e-4:
            self.gear_dir_tilt = float(math.copysign(1.0, bl_tilt_out - prev_bl_tilt))

        if self._ep_ode_tau_s > 0.0:
            alpha_ode = 1.0 - math.exp(-self.dt / max(1e-4, self._ep_ode_tau_s))
            self.ode_pan_deg += alpha_ode * (bl_pan_out - self.ode_pan_deg)
            self.ode_tilt_deg += alpha_ode * (bl_tilt_out - self.ode_tilt_deg)
            self.turret_pan = float(np.clip(self.ode_pan_deg, -self.max_pan_deg, self.max_pan_deg))
            self.turret_tilt = float(np.clip(self.ode_tilt_deg, -self.max_tilt_deg, self.max_tilt_deg))
        else:
            self.turret_pan = bl_pan_out
            self.turret_tilt = bl_tilt_out

        # E) Eylem Gecmisi Kaydi (4-kare taze kuyruk: [t-1, t-2, t-3, t-4])
        self.act_history.appendleft(applied_action.copy())
        self.act_hist_2 = self.act_hist_1.copy()
        self.act_hist_1 = applied_action.copy()

        # =====================================================================
        # 2. HEDEF KİNEMATİĞİ
        # =====================================================================
        t = self.step_count * self.dt
        if self.trajectory_type == "zigzag":
            self.target_vel_3d[0] = 0.6 * math.cos(2.2 * t + self.phase)
            self.target_vel_3d[1] = 0.2 * math.sin(2.4 * t + self.phase)
        elif self.trajectory_type == "circular":
            self.target_vel_3d[0] = 0.5 * math.cos(1.8 * t + self.phase)
            self.target_vel_3d[1] = 0.3 * math.sin(1.8 * t + self.phase)
        elif self.trajectory_type == "sine_agile":
            self.target_vel_3d[0] = self._sine_ax * self._sine_wx * math.cos(self._sine_wx * t + self.phase)
            self.target_vel_3d[1] = self._sine_ay * self._sine_wy * math.cos(self._sine_wy * t + self._phase2)
        elif self.trajectory_type == "figure8":
            self.target_vel_3d[0] = self._sine_ax * self._sine_wx * math.cos(self._sine_wx * t + self.phase)
            self.target_vel_3d[1] = self._sine_ay * self._sine_wy * math.cos(self._sine_wy * t + 2.0 * self.phase)
        elif self.trajectory_type == "evasive":
            if self.step_count % 35 == 0:
                self.target_vel_3d[0] = float(self.np_random.uniform(-0.7, 0.7))
                self.target_vel_3d[1] = float(self.np_random.uniform(-0.3, 0.3))

        self.target_pos_3d += self.target_vel_3d * self.dt

        if abs(self.target_pos_3d[0]) > 1.8:
            self.target_vel_3d[0] *= -1.0
        if abs(self.target_pos_3d[1]) > 0.8:
            self.target_vel_3d[1] *= -1.0

        az1 = math.degrees(math.atan2(self.target_pos_3d[0], max(0.1, self.target_pos_3d[2])))
        el1 = math.degrees(
            math.atan2(self.target_pos_3d[1], max(0.1, math.hypot(self.target_pos_3d[0], self.target_pos_3d[2])))
        )
        self._target_ang_vel_dps = (
            (az1 - self._prev_target_az_el[0]) / max(1e-4, self.dt),
            (el1 - self._prev_target_az_el[1]) / max(1e-4, self.dt),
        )
        self._prev_target_az_el = (az1, el1)

        # =====================================================================
        # 3. GECIKMELI GOZLEM VE PROGRESS ODULU
        # =====================================================================
        self._sim_time_s += self.dt
        sensor_obs = self._get_sensor_obs()
        self.obs_queue.append(sensor_obs.copy())
        if self.sysid_loaded or self.fractional_delay_dr:
            self._obs_time_queue.append((self._sim_time_s, sensor_obs.copy()))
        delayed_sensor = self._get_delayed_sensor()
        if self.obs_mode == "raw_history_21":
            self.err_history.appendleft(
                np.array([float(delayed_sensor[0]), float(delayed_sensor[1])], dtype=np.float32)
            )
        obs = self._get_obs(delayed_sensor=delayed_sensor)

        # Odul daima GERCEK (gurultusuz) hedef hatasindan hesaplanir;
        # gozlem (obs) YOLO gurultusunu icerir, boylece ajan gurultuyu filtrelemeyi ogrenir.
        err_x_norm, err_y_norm = float(self.true_err_norm[0]), float(self.true_err_norm[1])
        e_norm_sq = err_x_norm**2 + err_y_norm**2
        current_dist = math.sqrt(e_norm_sq)

        prev_act = self.last_action.copy()
        u_norm_sq = float(action[0]**2 + action[1]**2)
        du_norm_sq = float((action[0] - prev_act[0])**2 + (action[1] - prev_act[1])**2)
        self.last_action = action.copy()

        if self.zero_wrapper_reward:
            ex_eff = max(0.0, abs(err_x_norm) - self._hinge_tol_x)
            ey_eff = max(0.0, abs(err_y_norm) - self._hinge_tol_y)
            e_eff_sq = ex_eff * ex_eff + ey_eff * ey_eff
            e_eff_dist = math.sqrt(e_eff_sq)

            progress = 0.0 if self.prev_e_sq is None else (self.prev_e_sq - e_eff_sq)
            self.prev_e_sq = e_eff_sq

            u_l1 = abs(float(action[0])) + abs(float(action[1]))
            du_l1 = abs(float(action[0] - prev_act[0])) + abs(float(action[1] - prev_act[1]))
            reversal_pen = sum(
                0.12 * abs(float(action[idx] - prev_act[idx]))
                for idx in (0, 1)
                if float(action[idx]) * float(prev_act[idx]) < -1e-3
            )
            near_lock_scale = 2.2 if e_eff_dist < 0.030 else 1.0
            r_tracking = self.progress_gain * float(np.clip(progress, -2.0, 2.0))
            r_error = -self.error_gain * e_eff_sq - self.precision_gain * e_eff_dist
            r_effort = -self.lambda_u * near_lock_scale * u_norm_sq - self.l1_u * near_lock_scale * u_l1
            r_jerk = -self.mu_du * near_lock_scale * du_norm_sq - self.l1_du * near_lock_scale * du_l1 - reversal_pen
            calm_factor = float(math.exp(-7.0 * (u_l1 + du_l1)))
            r_alive = 0.15 * float(math.exp(-6.0 * e_eff_sq))
            r_bullseye = (0.55 * calm_factor if e_eff_dist < 0.012 else 0.0) + r_alive
        else:
            progress = 0.0 if self.prev_e_sq is None else (self.prev_e_sq - e_norm_sq)
            self.prev_e_sq = e_norm_sq

            # 1. MEKANIZMA: Yon Degistirme (Reversal / Flip) Cezasi
            reversal_pen = sum(
                0.08 * abs(float(action[idx] - prev_act[idx]))
                for idx in (0, 1)
                if float(action[idx]) * float(prev_act[idx]) < -1e-3
            )

            # 2. MEKANIZMA: Merkezde / Kilit Yakininda Ivme & Efor Olceklemesi
            near_lock_scale = 1.8 if current_dist < 0.08 else 1.0

            # 1. Takip ilerlemesi (Progress)
            r_tracking = self.progress_gain * float(np.clip(progress, -2.0, 2.0))
            # 2. Kalici durum hatasi cezasi (L2)
            r_error = -self.error_gain * e_norm_sq
            # 3. Kilit yakini olcekli efor ve jerk cezasi + reversal bariyeri
            r_effort = -self.lambda_u * near_lock_scale * u_norm_sq
            r_jerk = -self.mu_du * near_lock_scale * du_norm_sq - reversal_pen
            # 4. Sakinlik sartli Gauss hedef kilit ve hayatta kalma odulu
            calm_factor = float(math.exp(-3.0 * (u_norm_sq + du_norm_sq)))
            r_alive = 0.15 * float(math.exp(-2.5 * e_norm_sq))
            r_bullseye = (float(CONFIG.rl.bullseye_reward) * calm_factor if current_dist < float(CONFIG.rl.bullseye_threshold_norm) else 0.0) + r_alive

        # Kilit serisi (Lock Streak) sayaci (metrik/telemetri icin guncellenir)
        seri_esik = 0.030
        if current_dist < seri_esik:
            self.lock_streak += 1
        else:
            self.lock_streak = 0

        # 5. Statik / kose giris senaryolarinda asim (overshoot) ve salinim (ringing) cezasi
        r_overshoot = 0.0
        if self.trajectory_type in ("corner_static", "static", "near_lock"):
            for idx, err_val in enumerate((err_x_norm, err_y_norm)):
                if self.init_err_sign[idx] != 0.0:
                    over = max(0.0, -float(self.init_err_sign[idx]) * err_val - 0.020)
                    r_overshoot -= 2.5 * over + 8.0 * (over ** 2)
                if float(self.prev_true_err_norm[idx]) * err_val < 0.0 and abs(err_val) > 0.015:
                    r_overshoot -= 0.35 * abs(err_val)
        self.prev_true_err_norm = self.true_err_norm.copy()

        reward = float(r_tracking + r_error + r_effort + r_jerk + r_bullseye + r_overshoot)

        terminated = False
        truncated = self.step_count >= self.max_steps

        # Hedef kadrajdan cikarsa yumusak ceza uygulanir (bolum truncation'a kadar devam eder)
        if current_dist > 1.4:
            reward -= 0.50

        return obs, reward, terminated, truncated, {"pixel_dist": current_dist, "lock_streak": self.lock_streak}

    def render(self):
        """Gorsel test modu (human veya rgb_array) icin 2B taktiksel kadraj cizer."""
        if self.render_mode not in ("human", "rgb_array"):
            return None
        import cv2

        w, h = int(self.screen_w), int(self.screen_h)
        cx, cy = int(self.center_x), int(self.center_y)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        cv2.line(canvas, (cx - 40, cy), (cx + 40, cy), (80, 180, 80), 1)
        cv2.line(canvas, (cx, cy - 40), (cx, cy + 40), (80, 180, 80), 1)
        cv2.circle(canvas, (cx, cy), 30, (0, 200, 0), 1)

        tx = int(np.clip(self.last_pixel_pos[0], 0, w - 1))
        ty = int(np.clip(self.last_pixel_pos[1], 0, h - 1))
        cv2.circle(canvas, (tx, ty), 14, (0, 0, 255), -1)

        info_text = (
            f"Step: {self.step_count:03d} | Trajectory: {self.trajectory_type} | "
            f"Pan: {self.turret_pan:+.1f} deg | Tilt: {self.turret_tilt:+.1f} deg"
        )
        cv2.putText(canvas, info_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)

        if self.render_mode == "human":
            cv2.imshow("TurretEnv RL Simulation", canvas)
            return None
        return canvas[:, :, ::-1]

    def close(self):
        if self.render_mode == "human":
            import cv2
            cv2.destroyAllWindows()

