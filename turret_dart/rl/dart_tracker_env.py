"""
================================================================================
DART CHALLENGE: 1. MODEL - STATIK + DONEN HEDEF VE RL ATESLEME ORTAMI
================================================================================
`turret_fcs.rl.turret_env.TurretEnv` (21-D ham gozlem + 9-D Privileged Critic)
tabanini dart tahtasi icin hem statik (`static`, `corner_static`, `near_lock`)
hem de carkifelek benzeri dairesel donen dilim (`circular_spin`) yorungelerine
ve 3-boyutlu `[pan_cmd, tilt_cmd, fire_raw]` RL atesleme zamanlayicisi
(`FIRE = 1`) odul sekillendirmesine uyarlar.
================================================================================
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Optional

import numpy as np
from gymnasium import spaces

from turret_fcs.rl.turret_env import TurretEnv


class DartTrackerEnv(TurretEnv):
    """Statik ve donen dart dilimi hedeflerine kilitlenen + RL atesleme kararli 21-D ortam."""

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
        hinge_tol_deg: float = 0.045,
        precision_gain: float = 0.55,
        enable_randomization: bool = True,
        ode_tau_s: float = 0.007,
        max_steps: int = 135,
        lock_tol_deg: float = 1.10,
        stable_vel_dps: float = 5.0,
        settle_grace_steps: int = 18,
        spin_prob: float = 0.35,
        fire_reward_weight: float = 1.0,
        pixel_quant: bool = True,
        delay_range_s: tuple[float, float] = (0.094, 0.130),
        ema_range: tuple[float, float] = (0.74, 0.92),
        ode_tau_range_s: tuple[float, float] = (0.003, 0.012),
        omega_range: tuple[float, float] = (0.45, 1.40),
        lead_aware: bool = False,
        nominal_dart_speed_mps: float = 11.7,
        static_overshoot_tol_deg: float = 0.005,
        static_overshoot_weight: float = 1.50,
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
        self.lock_tol_deg = float(lock_tol_deg)
        self.stable_vel_dps = float(stable_vel_dps)
        self.settle_grace_steps = int(settle_grace_steps)
        self.spin_prob = float(np.clip(spin_prob, 0.0, 1.0))
        self.fire_reward_weight = max(0.0, float(fire_reward_weight))
        self.pixel_quant = bool(pixel_quant)
        self.delay_range_s = (float(delay_range_s[0]), float(delay_range_s[1]))
        self.ema_range = (float(ema_range[0]), float(ema_range[1]))
        self.ode_tau_range_s = (float(ode_tau_range_s[0]), float(ode_tau_range_s[1]))
        self.omega_range = (float(omega_range[0]), float(omega_range[1]))
        self.lead_aware = bool(lead_aware)
        self.nominal_dart_speed_mps = max(4.0, float(nominal_dart_speed_mps))
        self.static_overshoot_tol_deg = max(0.0, float(static_overshoot_tol_deg))
        self.static_overshoot_weight = max(0.0, float(static_overshoot_weight))

        # 3-D Eylem Uzayi: [pan_cmd, tilt_cmd, fire_raw]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self._prev_dart_action = np.zeros(2, dtype=np.float32)
        self._det_ema_alpha = 1.0
        self._det_ema_px: Optional[tuple[float, float]] = None

        self._spin_cx = 0.0
        self._spin_cy = 0.0
        self._spin_cz = 1.65
        self._spin_r = 0.08
        self._spin_omega = 1.2
        self._spin_phase = 0.0

        self._shot_fired = False
        self._valid_windows_seen = 0
        self._prev_true_err_deg = (0.0, 0.0)
        self._prev_lead_err_deg = (0.0, 0.0)
        self._prev_lead_e_eff_sq: Optional[float] = None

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
            obs[0] = float(
                np.clip((px_s - self.center_x) / (self.screen_w / 2.0), -1.5, 1.5)
            )
            obs[1] = float(
                np.clip((py_s - self.center_y) / (self.screen_h / 2.0), -1.5, 1.5)
            )
        elif self.pixel_quant:
            px_s = float(round(self.last_pixel_pos[0]))
            py_s = float(round(self.last_pixel_pos[1]))
            self.last_pixel_pos = (px_s, py_s)
            obs[0] = float(
                np.clip((px_s - self.center_x) / (self.screen_w / 2.0), -1.5, 1.5)
            )
            obs[1] = float(
                np.clip((py_s - self.center_y) / (self.screen_h / 2.0), -1.5, 1.5)
            )
        return obs

    def _true_err_deg(self) -> tuple[float, float]:
        az = math.degrees(
            math.atan2(
                float(self.target_pos_3d[0]), max(0.1, float(self.target_pos_3d[2]))
            )
        )
        el = math.degrees(
            math.atan2(
                float(self.target_pos_3d[1]),
                max(
                    0.1,
                    math.hypot(
                        float(self.target_pos_3d[0]), float(self.target_pos_3d[2])
                    ),
                ),
            )
        )
        return az - float(self.turret_pan), el - float(self.turret_tilt)

    def _lead_target_err_deg(self) -> tuple[float, float]:
        """Ucus suresi (t_flight) sonrasi donen dilimin olacagi konuma gore acisal hata (yalnizca egitim odulunde kullanilir)."""
        if self.trajectory_type != "circular_spin" or not self.lead_aware:
            return self._true_err_deg()
        t_flight = float(np.clip(self._spin_cz / max(4.0, self.nominal_dart_speed_mps), 0.08, 0.28))
        ang_lead = self._spin_omega * (self.step_count * self.dt + t_flight) + self._spin_phase
        lx = self._spin_cx + self._spin_r * math.cos(ang_lead)
        ly = self._spin_cy + self._spin_r * math.sin(ang_lead)
        lz = max(0.1, float(self._spin_cz))
        az_lead = math.degrees(math.atan2(lx, lz))
        el_lead = math.degrees(math.atan2(ly, max(0.1, math.hypot(lx, lz))))
        return az_lead - float(self.turret_pan), el_lead - float(self.turret_tilt)

    def _lead_err_norm(self, lead_err_p: float, lead_err_t: float) -> tuple[float, float]:
        """Ucus suresi hedefli acisal hatayi TurretEnv ile ayni [-1.5, 1.5] ekran eksenine cevirir."""
        half_tan_x = self.center_x / max(1.0, float(self.fx))
        half_tan_y = self.center_y / max(1.0, float(self.fy))
        ex = float(np.clip(math.tan(math.radians(lead_err_p)) / max(1e-6, half_tan_x), -1.5, 1.5))
        ey = float(np.clip(-math.tan(math.radians(lead_err_t)) / max(1e-6, half_tan_y), -1.5, 1.5))
        return ex, ey

    def _is_valid_fire_window(
        self,
        err_pan_deg: float,
        err_tilt_deg: float,
        slip_vel_dps: float,
    ) -> bool:
        if self.step_count < self.settle_grace_steps:
            return False
        err_tot = math.hypot(err_pan_deg, err_tilt_deg)
        if err_tot > self.lock_tol_deg:
            return False
        vel_limit = (
            self.stable_vel_dps
            if self.trajectory_type == "circular_spin"
            else min(2.5, self.stable_vel_dps)
        )
        return slip_vel_dps <= vel_limit

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ):
        super().reset(seed=seed, options=options)
        self._prev_dart_action = np.zeros(2, dtype=np.float32)
        self._det_ema_px = None
        self._shot_fired = False
        self._valid_windows_seen = 0

        if self.enable_randomization:
            self.dt = float(self.np_random.uniform(0.031, 0.038))
            self._active_delay_s = float(self.np_random.uniform(*self.delay_range_s))
            self.latency_steps = max(
                1, int(round(self._active_delay_s / max(self.dt, 1e-3)))
            )
            self.yolo_noise_std = float(self.np_random.uniform(0.4, 2.4))
            self._jit_amp = float(self.np_random.uniform(0.3, 1.5))
            self._ep_ode_tau_s = float(self.np_random.uniform(*self.ode_tau_range_s))
            self._det_ema_alpha = float(self.np_random.uniform(*self.ema_range))
        else:
            self.dt = self.base_dt
            self._active_delay_s = 3.0 * self.base_dt
            self.latency_steps = 3
            self.yolo_noise_std = 0.0
            self._jit_amp = 0.0
            self._ep_ode_tau_s = 0.0
            self._det_ema_alpha = 0.80

        forced_type = (
            options.get("trajectory_type") if isinstance(options, dict) else None
        )
        if forced_type in ("static", "corner_static", "near_lock", "circular_spin"):
            self.trajectory_type = str(forced_type)
        else:
            scenarios = ("static", "corner_static", "near_lock", "circular_spin")
            st_rem = max(0.0, 1.0 - self.spin_prob)
            probs = [0.54 * st_rem, 0.23 * st_rem, 0.23 * st_rem, self.spin_prob]
            self.trajectory_type = str(self.np_random.choice(scenarios, p=probs))

        if self.trajectory_type == "static":
            start_z = float(self.np_random.uniform(0.95, 3.15))
            sign_p = float(self.np_random.choice([-1.0, 1.0]))
            sign_t = float(self.np_random.choice([-1.0, 1.0]))
            pan_deg = sign_p * float(self.np_random.uniform(1.5, 14.0))
            if float(self.np_random.random()) < 0.5:
                tilt_deg = sign_t * float(self.np_random.uniform(0.8, 5.0))
            else:
                tilt_deg = sign_t * float(self.np_random.uniform(2.0, 11.0))
            start_x = start_z * math.tan(math.radians(pan_deg))
            start_y = math.hypot(start_x, start_z) * math.tan(math.radians(tilt_deg))
            pre_p = float(self.np_random.choice([-1.0, 0.0, 1.0]))
            pre_t = float(self.np_random.choice([-1.0, 0.0, 1.0]))
            self.target_vel_3d = np.zeros(3, dtype=np.float32)
        elif self.trajectory_type == "corner_static":
            start_z = float(self.np_random.uniform(1.0, 3.15))
            sign_p = float(self.np_random.choice([-1.0, 1.0]))
            sign_t = float(self.np_random.choice([-1.0, 1.0]))
            pan_deg = sign_p * float(self.np_random.uniform(10.0, 20.0))
            tilt_deg = sign_t * float(self.np_random.uniform(3.0, 9.5))
            start_x = start_z * math.tan(math.radians(pan_deg))
            start_y = math.hypot(start_x, start_z) * math.tan(math.radians(tilt_deg))
            pre_p = float(self.np_random.choice([-1.0, 0.0, 1.0]))
            pre_t = float(self.np_random.choice([-1.0, 0.0, 1.0]))
            self.target_vel_3d = np.zeros(3, dtype=np.float32)
        elif self.trajectory_type == "near_lock":
            start_z = float(self.np_random.uniform(1.0, 3.0))
            sign_p = float(self.np_random.choice([-1.0, 1.0]))
            sign_t = float(self.np_random.choice([-1.0, 1.0]))
            pan_deg = sign_p * float(self.np_random.uniform(0.3, 2.5))
            tilt_deg = sign_t * float(self.np_random.uniform(0.3, 2.2))
            start_x = start_z * math.tan(math.radians(pan_deg))
            start_y = math.hypot(start_x, start_z) * math.tan(math.radians(tilt_deg))
            pre_p = float(self.np_random.choice([-1.0, 1.0]))
            pre_t = float(self.np_random.choice([-1.0, 1.0]))
            self.target_vel_3d = np.zeros(3, dtype=np.float32)
        else:
            # Carkifelek benzeri donen dart tahtasi dilim yorungesi
            start_z = float(self.np_random.uniform(1.0, 3.05))
            pan_c_deg = (
                float(self.np_random.uniform(-11.0, 11.0))
                if self.enable_randomization
                else 0.0
            )
            tilt_c_deg = (
                float(self.np_random.uniform(-5.5, 6.5))
                if self.enable_randomization
                else 2.4
            )
            self._spin_cx = start_z * math.tan(math.radians(pan_c_deg))
            self._spin_cy = math.hypot(self._spin_cx, start_z) * math.tan(
                math.radians(tilt_c_deg)
            )
            self._spin_cz = start_z
            self._spin_r = float(self.np_random.uniform(0.03, 0.170))
            spin_dir = float(self.np_random.choice([-1.0, 1.0]))
            self._spin_omega = spin_dir * float(self.np_random.uniform(*self.omega_range))
            self._spin_phase = float(self.np_random.uniform(0.0, 2.0 * math.pi))
            start_x = self._spin_cx + self._spin_r * math.cos(self._spin_phase)
            start_y = self._spin_cy + self._spin_r * math.sin(self._spin_phase)
            self.target_vel_3d = np.array(
                [
                    -self._spin_r * self._spin_omega * math.sin(self._spin_phase),
                    self._spin_r * self._spin_omega * math.cos(self._spin_phase),
                    0.0,
                ],
                dtype=np.float32,
            )
            pre_p = float(self.np_random.choice([-1.0, 0.0, 1.0]))
            pre_t = float(self.np_random.choice([-1.0, 0.0, 1.0]))

        self.target_pos_3d = np.array([start_x, start_y, start_z], dtype=np.float32)

        self.cmd_pan_deg = pre_p * (0.5 * self.backlash_deg)
        self.servo_lag_pan_deg = self.cmd_pan_deg
        self.gear_dir_pan = pre_p
        self.cmd_tilt_deg = pre_t * (0.5 * self.backlash_deg)
        self.servo_lag_tilt_deg = self.cmd_tilt_deg
        self.gear_dir_tilt = pre_t

        self.last_err = None
        self.d_err_filt = np.zeros(2, dtype=np.float32)
        sensor_obs = self._get_sensor_obs()
        az0 = math.degrees(
            math.atan2(
                float(self.target_pos_3d[0]), max(0.1, float(self.target_pos_3d[2]))
            )
        )
        el0 = math.degrees(
            math.atan2(
                float(self.target_pos_3d[1]),
                max(
                    0.1,
                    math.hypot(
                        float(self.target_pos_3d[0]), float(self.target_pos_3d[2])
                    ),
                ),
            )
        )
        self._prev_target_az_el = (az0, el0)
        self._target_ang_vel_dps = (0.0, 0.0)
        self._prev_true_err_deg = self._true_err_deg()
        self._prev_lead_err_deg = self._lead_target_err_deg()
        lead_ex0, lead_ey0 = self._lead_err_norm(*self._prev_lead_err_deg)
        lex_eff = max(0.0, abs(lead_ex0) - self._hinge_tol_x)
        ley_eff = max(0.0, abs(lead_ey0) - self._hinge_tol_y)
        self._prev_lead_e_eff_sq = lex_eff * lex_eff + ley_eff * ley_eff

        ex_eff = max(0.0, abs(float(self.true_err_norm[0])) - self._hinge_tol_x)
        ey_eff = max(0.0, abs(float(self.true_err_norm[1])) - self._hinge_tol_y)
        self.prev_e_sq = ex_eff * ex_eff + ey_eff * ey_eff
        self.init_err_sign = np.array(
            [
                math.copysign(1.0, float(self.true_err_norm[i]))
                if abs(float(self.true_err_norm[i])) > 0.04
                else 0.0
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
        init_err_2d = np.array(
            [float(sensor_obs[0]), float(sensor_obs[1])], dtype=np.float32
        )
        self.err_history = deque(
            [init_err_2d.copy() for _ in range(self.err_history_len)],
            maxlen=self.err_history_len,
        )
        return self._get_obs(delayed_sensor=sensor_obs), {}

    def step(self, action):
        act3 = np.clip(np.asarray(action, dtype=np.float32).reshape(3), -1.0, 1.0)
        act_pan_tilt = act3[:2]
        fire_raw = float(act3[2])
        fire_triggered = fire_raw >= 0.0
        prev_act = self._prev_dart_action.copy()

        if self.trajectory_type == "circular_spin":
            t_next = (self.step_count + 1) * self.dt
            ang = self._spin_omega * t_next + self._spin_phase
            next_x = self._spin_cx + self._spin_r * math.cos(ang)
            next_y = self._spin_cy + self._spin_r * math.sin(ang)
            dt_safe = max(1e-5, float(self.dt))
            self.target_vel_3d = np.array(
                [
                    (next_x - float(self.target_pos_3d[0])) / dt_safe,
                    (next_y - float(self.target_pos_3d[1])) / dt_safe,
                    0.0,
                ],
                dtype=np.float32,
            )

        obs, base_reward, terminated, truncated, info = super().step(act_pan_tilt)
        self._prev_dart_action = act_pan_tilt.copy()

        err_pan_deg, err_tilt_deg = self._true_err_deg()
        err_tot_deg = math.hypot(err_pan_deg, err_tilt_deg)
        dt_safe = max(1e-4, float(self.dt))
        slip_vel_dps = math.hypot(
            (err_pan_deg - self._prev_true_err_deg[0]) / dt_safe,
            (err_tilt_deg - self._prev_true_err_deg[1]) / dt_safe,
        )
        self._prev_true_err_deg = (err_pan_deg, err_tilt_deg)

        lead_err_p, lead_err_t = self._lead_target_err_deg()
        lead_err_tot = math.hypot(lead_err_p, lead_err_t)
        lead_slip_vel_dps = math.hypot(
            (lead_err_p - self._prev_lead_err_deg[0]) / dt_safe,
            (lead_err_t - self._prev_lead_err_deg[1]) / dt_safe,
        )
        self._prev_lead_err_deg = (lead_err_p, lead_err_t)

        # Statik senaryolarda sifir asim ve kilit ici tam durgunluk odulu
        extra_shaping = 0.0
        if self.trajectory_type != "circular_spin":
            for idx, err_deg_val in enumerate((err_pan_deg, err_tilt_deg)):
                sgn = float(self.init_err_sign[idx])
                if sgn != 0.0:
                    # Tilt ekseninde true_err_norm[1] (-Y yukari) ile err_tilt_deg (+yukari) zit isaretlidir
                    sgn_deg = sgn if idx == 0 else -sgn
                    over_deg = max(0.0, -sgn_deg * err_deg_val - self.static_overshoot_tol_deg)
                    extra_shaping += max(
                        -3.0,
                        -self.static_overshoot_weight * over_deg - 2.5 * self.static_overshoot_weight * (over_deg**2),
                    )

            if err_tot_deg <= 0.16:
                step_pan = abs(float(act_pan_tilt[0])) * self.max_step_pan_deg
                step_tilt = abs(float(act_pan_tilt[1])) * self.max_step_tilt_deg
                if step_pan < 0.035 and step_tilt < 0.035:
                    extra_shaping += 0.30
            elif err_tot_deg <= 0.50:
                extra_shaping += 0.10

            for idx in (0, 1):
                if abs(err_pan_deg if idx == 0 else err_tilt_deg) <= 0.30:
                    if float(act_pan_tilt[idx]) * float(prev_act[idx]) < -1e-4:
                        extra_shaping -= 0.40 * abs(
                            float(act_pan_tilt[idx]) - float(prev_act[idx])
                        )
        elif self.lead_aware:
            lead_ex, lead_ey = self._lead_err_norm(lead_err_p, lead_err_t)
            ex_eff = max(0.0, abs(lead_ex) - self._hinge_tol_x)
            ey_eff = max(0.0, abs(lead_ey) - self._hinge_tol_y)
            e_eff_sq = ex_eff * ex_eff + ey_eff * ey_eff
            e_eff_dist = math.sqrt(e_eff_sq)
            progress = (
                0.0
                if self._prev_lead_e_eff_sq is None
                else (self._prev_lead_e_eff_sq - e_eff_sq)
            )
            self._prev_lead_e_eff_sq = e_eff_sq

            u_norm_sq = float(act_pan_tilt[0] ** 2 + act_pan_tilt[1] ** 2)
            du_norm_sq = float(
                (act_pan_tilt[0] - prev_act[0]) ** 2 + (act_pan_tilt[1] - prev_act[1]) ** 2
            )
            u_l1 = abs(float(act_pan_tilt[0])) + abs(float(act_pan_tilt[1]))
            du_l1 = abs(float(act_pan_tilt[0] - prev_act[0])) + abs(
                float(act_pan_tilt[1] - prev_act[1])
            )
            reversal_pen = sum(
                0.12 * abs(float(act_pan_tilt[i] - prev_act[i]))
                for i in (0, 1)
                if float(act_pan_tilt[i]) * float(prev_act[i]) < -1e-3
            )
            r_tracking = self.progress_gain * float(np.clip(progress, -2.0, 2.0))
            r_error = -self.error_gain * e_eff_sq - self.precision_gain * e_eff_dist
            r_effort = -self.lambda_u * u_norm_sq - self.l1_u * u_l1
            r_jerk = -self.mu_du * du_norm_sq - self.l1_du * du_l1 - reversal_pen
            r_bullseye = 0.45 * math.exp(-12.0 * e_eff_sq) + 0.15 * math.exp(-6.0 * e_eff_sq)
            base_reward = float(r_tracking + r_error + r_effort + r_jerk + r_bullseye)
            extra_shaping = 0.0
        else:
            # Donen dilimde yumusak takip ve kilit yakini dusuk salinim odulu
            if err_tot_deg <= 1.20:
                extra_shaping += 0.25 * math.exp(-2.5 * (err_tot_deg**2))
            for idx in (0, 1):
                if abs(err_pan_deg if idx == 0 else err_tilt_deg) <= 0.45:
                    if float(act_pan_tilt[idx]) * float(prev_act[idx]) < -1e-4:
                        extra_shaping -= 0.20 * abs(
                            float(act_pan_tilt[idx]) - float(prev_act[idx])
                        )

        # RL Atesleme Zamanlayicisi (FIRE = 1) Mandalli Odul / Ceza Semantigi
        if self.trajectory_type == "circular_spin" and self.lead_aware:
            win_ep, win_et, win_vel, win_tot = lead_err_p, lead_err_t, lead_slip_vel_dps, lead_err_tot
        else:
            win_ep, win_et, win_vel, win_tot = err_pan_deg, err_tilt_deg, slip_vel_dps, err_tot_deg

        is_valid_window = self._is_valid_fire_window(win_ep, win_et, win_vel)
        if is_valid_window:
            self._valid_windows_seen += 1

        r_fire_shot = 0.0
        if not self._shot_fired and fire_triggered:
            self._shot_fired = True
            if is_valid_window:
                err_q = max(0.0, 1.0 - win_tot / max(1e-4, self.lock_tol_deg))
                vel_q = max(0.0, 1.0 - win_vel / max(1e-4, self.stable_vel_dps))
                r_fire_shot = 4.0 + 3.0 * (0.60 * err_q + 0.40 * vel_q)
            else:
                over_err = max(0.0, win_tot - self.lock_tol_deg)
                over_vel = max(0.0, win_vel - self.stable_vel_dps)
                r_fire_shot = -4.0 - min(3.0, 1.2 * over_err + 0.15 * over_vel)

        if truncated and not self._shot_fired:
            if self.trajectory_type == "circular_spin" or self._valid_windows_seen > 0:
                r_fire_shot -= 6.5

        if is_valid_window:
            r_fire_cons = 0.18 if fire_triggered else -0.06
        else:
            r_fire_cons = -0.08 if fire_triggered else 0.01

        total_reward = float(
            np.clip(
                base_reward
                + extra_shaping
                + self.fire_reward_weight * (r_fire_shot + r_fire_cons),
                -9.0,
                9.0,
            )
        )
        info = dict(info)
        info.update(
            {
                "err_pan_deg": float(err_pan_deg),
                "err_tilt_deg": float(err_tilt_deg),
                "err_tot_deg": float(err_tot_deg),
                "lead_err_tot_deg": float(lead_err_tot),
                "slip_vel_dps": float(slip_vel_dps),
                "is_valid_fire_window": bool(is_valid_window),
                "fire_triggered": bool(fire_triggered),
                "shot_fired": bool(self._shot_fired),
                "trajectory_type": self.trajectory_type,
            }
        )
        return obs, total_reward, terminated, truncated, info


class DartTrackerPanTiltEnv(DartTrackerEnv):
    """Sifirdan 2-B Pan/Tilt CAPSPPO egitimi icin 3. ates boyutunu ayristiran ortam sarmalayicisi."""

    def __init__(self, **kwargs: Any):
        kwargs["fire_reward_weight"] = 0.0
        super().__init__(**kwargs)
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def step(self, action):
        act2 = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        act3 = np.array([float(act2[0]), float(act2[1]), -1.0], dtype=np.float32)
        return super().step(act3)
