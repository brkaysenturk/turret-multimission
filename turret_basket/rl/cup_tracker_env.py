"""
================================================================================
BASKET CHALLENGE: 1. MODEL - STATIK KUPA KILITLENME EGITIM ORTAMI (CUP TRACKER ENV)
================================================================================
`turret_fcs.rl.turret_env.TurretEnv` (21-D ham gozlem + 9-D Privileged Critic)
tabanini yalnizca statik kupa kilitleme senaryolarina (`static`, `corner_static`,
`near_lock`, 1.0..3.0 m Webots kupa acilari) ve sifir asim / sifir yon
degistirme odul sekillendirmesine uyarlar.
================================================================================
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Optional

import numpy as np

from turret_fcs.rl.turret_env import TurretEnv


class CupTrackerEnv(TurretEnv):
    """Statik kupaya 0-wrapper olarak sifir asim ve sifir titresimle kilitlenen 21-D ortam."""

    def __init__(
        self,
        render_mode: Optional[str] = None,
        dt: float = 0.032,
        latency_steps: int = 3,
        lambda_u: float = 0.030,
        mu_du: float = 0.40,
        progress_gain: float = 1.55,
        error_gain: float = 0.040,
        l1_u: float = 0.012,
        l1_du: float = 0.025,
        hinge_tol_deg: float = 0.085,
        precision_gain: float = 0.55,
        enable_randomization: bool = True,
        ode_tau_s: float = 0.004,
        max_steps: int = 135,
        pixel_quant: bool = True,
    ):
        super().__init__(
            render_mode=render_mode,
            dt=dt,
            latency_steps=latency_steps,
            lambda_u=lambda_u,
            mu_du=mu_du,
            progress_gain=progress_gain,
            error_gain=error_gain,
            backlash_deg=None,
            enable_randomization=enable_randomization,
            action_history_len=4,
            include_gear_dir=True,
            d_err_ema_alpha=None,
            sysid_profile=False,
            ode_tau_s=ode_tau_s,
            scenario_mix="balanced",
            correlated_jitter=True,
            fractional_delay_dr=True,
            zero_wrapper_reward=True,
            obs_mode="raw_history_21",
            privileged_critic=True,
            l1_u=l1_u,
            l1_du=l1_du,
            hinge_tol_deg=hinge_tol_deg,
            precision_gain=precision_gain,
        )
        self.max_steps = int(max_steps)
        self.pixel_quant = bool(pixel_quant)
        self._prev_cup_action = np.zeros(2, dtype=np.float32)
        self._det_ema_alpha = 1.0
        self._det_ema_px: Optional[tuple[float, float]] = None

    def _get_sensor_obs(self):
        obs = super()._get_sensor_obs()
        if self._det_ema_alpha < 0.999:
            raw_x, raw_y = self.last_pixel_pos
            if self._det_ema_px is None:
                self._det_ema_px = (raw_x, raw_y)
            else:
                a = self._det_ema_alpha
                self._det_ema_px = (
                    a * raw_x + (1.0 - a) * self._det_ema_px[0],
                    a * raw_y + (1.0 - a) * self._det_ema_px[1],
                )
            px_s, py_s = self._det_ema_px
            if self.pixel_quant:
                px_s = float(round(px_s))
                py_s = float(round(py_s))
            self.last_pixel_pos = (float(px_s), float(py_s))
            obs[0] = float(np.clip((px_s - self.center_x) / (self.screen_w / 2.0), -1.5, 1.5))
            obs[1] = float(np.clip((py_s - self.center_y) / (self.screen_h / 2.0), -1.5, 1.5))
        elif self.pixel_quant:
            px_s = float(round(self.last_pixel_pos[0]))
            py_s = float(round(self.last_pixel_pos[1]))
            self.last_pixel_pos = (px_s, py_s)
            obs[0] = float(np.clip((px_s - self.center_x) / (self.screen_w / 2.0), -1.5, 1.5))
            obs[1] = float(np.clip((py_s - self.center_y) / (self.screen_h / 2.0), -1.5, 1.5))
        return obs

    def reset(self, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        super().reset(seed=seed, options=options)
        self._prev_cup_action = np.zeros(2, dtype=np.float32)
        self._det_ema_px = None

        if self.enable_randomization:
            # Webots (32 ms, 3 kare = 96 ms + CupDetector EMA 0.80) ile C270 (33-38 ms) hizalamasi
            self.dt = float(self.np_random.uniform(0.031, 0.038))
            self._active_delay_s = float(self.np_random.uniform(0.088, 0.118))
            self.latency_steps = max(1, int(round(self._active_delay_s / max(self.dt, 1e-3))))
            self.yolo_noise_std = float(self.np_random.uniform(0.4, 2.6))
            self._jit_amp = float(self.np_random.uniform(0.3, 1.6))
            self._ep_ode_tau_s = float(self.np_random.uniform(0.0, 0.008))
            self._det_ema_alpha = float(self.np_random.uniform(0.78, 1.00))
        else:
            self.dt = self.base_dt
            self._active_delay_s = 3.0 * self.base_dt
            self.latency_steps = 3
            self.yolo_noise_std = 0.0
            self._jit_amp = 0.0
            self._ep_ode_tau_s = 0.0
            self._det_ema_alpha = 0.85

        # Yalnizca statik kupa kilitlenme senaryolari (options['trajectory_type'] destekli)
        forced_type = options.get("trajectory_type") if isinstance(options, dict) else None
        scenarios = ("static", "corner_static", "near_lock")
        if forced_type in scenarios:
            self.trajectory_type = str(forced_type)
        else:
            self.trajectory_type = str(self.np_random.choice(scenarios, p=[0.55, 0.25, 0.20]))

        if self.trajectory_type == "static":
            start_z = float(self.np_random.uniform(0.95, 3.15))
            sign_p = float(self.np_random.choice([-1.0, 1.0]))
            sign_t = float(self.np_random.choice([-1.0, 1.0]))
            pan_deg = sign_p * float(self.np_random.uniform(2.0, 14.0))
            tilt_deg = sign_t * float(self.np_random.uniform(1.5, 13.8))
            start_x = start_z * math.tan(math.radians(pan_deg))
            start_y = math.hypot(start_x, start_z) * math.tan(math.radians(tilt_deg))
            pre_p = float(self.np_random.choice([-1.0, 0.0, 1.0]))
            pre_t = float(self.np_random.choice([-1.0, 0.0, 1.0]))
        elif self.trajectory_type == "corner_static":
            start_z = float(self.np_random.uniform(1.0, 3.15))
            sign_p = float(self.np_random.choice([-1.0, 1.0]))
            sign_t = float(self.np_random.choice([-1.0, 1.0]))
            pan_deg = sign_p * float(self.np_random.uniform(10.0, 20.0))
            tilt_deg = sign_t * float(self.np_random.uniform(4.0, 13.8))
            start_x = start_z * math.tan(math.radians(pan_deg))
            start_y = math.hypot(start_x, start_z) * math.tan(math.radians(tilt_deg))
            pre_p = float(self.np_random.choice([-1.0, 0.0, 1.0]))
            pre_t = float(self.np_random.choice([-1.0, 0.0, 1.0]))
        else:
            start_z = float(self.np_random.uniform(1.0, 3.0))
            sign_p = float(self.np_random.choice([-1.0, 1.0]))
            sign_t = float(self.np_random.choice([-1.0, 1.0]))
            pan_deg = sign_p * float(self.np_random.uniform(0.3, 2.5))
            tilt_deg = sign_t * float(self.np_random.uniform(0.3, 2.2))
            start_x = start_z * math.tan(math.radians(pan_deg))
            start_y = math.hypot(start_x, start_z) * math.tan(math.radians(tilt_deg))
            pre_p = float(self.np_random.choice([-1.0, 1.0]))
            pre_t = float(self.np_random.choice([-1.0, 1.0]))

        self.target_pos_3d = np.array([start_x, start_y, start_z], dtype=np.float32)
        self.target_vel_3d = np.zeros(3, dtype=np.float32)

        self.cmd_pan_deg = pre_p * (0.5 * self.backlash_deg)
        self.servo_lag_pan_deg = self.cmd_pan_deg
        self.gear_dir_pan = pre_p
        self.cmd_tilt_deg = pre_t * (0.5 * self.backlash_deg)
        self.servo_lag_tilt_deg = self.cmd_tilt_deg
        self.gear_dir_tilt = pre_t

        self.last_err = None
        self.d_err_filt = np.zeros(2, dtype=np.float32)
        sensor_obs = self._get_sensor_obs()
        az0 = math.degrees(math.atan2(float(self.target_pos_3d[0]), max(0.1, float(self.target_pos_3d[2]))))
        el0 = math.degrees(
            math.atan2(
                float(self.target_pos_3d[1]),
                max(0.1, math.hypot(float(self.target_pos_3d[0]), float(self.target_pos_3d[2]))),
            )
        )
        self._prev_target_az_el = (az0, el0)
        self._target_ang_vel_dps = (0.0, 0.0)

        ex_eff = max(0.0, abs(float(self.true_err_norm[0])) - self._hinge_tol_x)
        ey_eff = max(0.0, abs(float(self.true_err_norm[1])) - self._hinge_tol_y)
        self.prev_e_sq = ex_eff * ex_eff + ey_eff * ey_eff
        self.init_err_sign = np.array(
            [
                math.copysign(1.0, float(self.true_err_norm[i])) if abs(float(self.true_err_norm[i])) > 0.04 else 0.0
                for i in (0, 1)
            ],
            dtype=np.float32,
        )
        self.prev_true_err_norm = self.true_err_norm.copy()
        self.obs_queue = deque(maxlen=self.latency_steps + 1)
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

    def step(self, action):
        act_arr = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        prev_act = self._prev_cup_action.copy()
        obs, base_reward, terminated, truncated, info = super().step(act_arr)
        self._prev_cup_action = act_arr

        az = math.degrees(math.atan2(float(self.target_pos_3d[0]), max(0.1, float(self.target_pos_3d[2]))))
        el = math.degrees(
            math.atan2(
                float(self.target_pos_3d[1]),
                max(0.1, math.hypot(float(self.target_pos_3d[0]), float(self.target_pos_3d[2]))),
            )
        )
        err_pan_deg = az - float(self.turret_pan)
        err_tilt_deg = el - float(self.turret_tilt)

        # Sifir asim (zero-overshoot) cezasi: 0 derece gecisinde sinirli sert ceza
        extra_over = 0.0
        for idx, err_deg_val in enumerate((err_pan_deg, err_tilt_deg)):
            sgn = float(self.init_err_sign[idx])
            if sgn != 0.0:
                # Tilt ekseninde true_err_norm[1] (-Y yukari) ile err_tilt_deg (+yukari) zit isaretlidir
                sgn_deg = sgn if idx == 0 else -sgn
                over_deg = max(0.0, -sgn_deg * err_deg_val - 0.015)
                extra_over += max(-2.0, -0.50 * over_deg - 1.50 * (over_deg ** 2))

        # Kilit bolgesi icinde tam durgunluk ve uzak menzilde duraksama onleme
        quiet_bonus = 0.0
        err_tot_deg = math.hypot(err_pan_deg, err_tilt_deg)
        if err_tot_deg <= 0.16:
            step_pan = abs(float(act_arr[0])) * self.max_step_pan_deg
            step_tilt = abs(float(act_arr[1])) * self.max_step_tilt_deg
            if step_pan < 0.035 and step_tilt < 0.035:
                quiet_bonus += 0.30
        elif err_tot_deg <= 0.50:
            quiet_bonus += 0.10

        for idx in (0, 1):
            if abs(err_pan_deg if idx == 0 else err_tilt_deg) <= 0.30:
                if float(act_arr[idx]) * float(prev_act[idx]) < -1e-4:
                    quiet_bonus -= 0.35 * abs(float(act_arr[idx]) - float(prev_act[idx]))

        total_reward = float(np.clip(base_reward + extra_over + quiet_bonus, -5.0, 5.0))
        return obs, total_reward, terminated, truncated, info
