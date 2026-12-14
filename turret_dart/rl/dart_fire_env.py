"""
================================================================================
DART CHALLENGE: SIFIR-ORACLE 27-D BAGLAMSAL RL ATESLEME ORTAMI (DART FIRE ENV)
================================================================================
Mevcut sabit (`dart_tracker_policy.npz`) ve donen (`dart_rotating_tracker_policy.npz`)
21-D takip politikalarini DONDURULMUS (frozen) halde calistirarak, yalnizca gercek
donanimda ve Webots'ta %100 gozlemlenebilen sinyallerle "ATES ET (1) / BEKLE (0)"
kararini ogrenen deneysel Gymnasium ortamidir.

27-Boyutlu Aktor Gozlem Uzayi (Tamami Gercek Donanimda Mevcut - Sifir Oracle):
  [0..20]  : 21-D standart takipci gozlemi (6 kare ham hata + mesafe + 4 kare aksiyon)
  [21]     : Hedef dilim/halka acisal yaricap toleransi (norm_target_tol_deg)
  [22]     : Tahmini dart ucus suresi (norm_t_flight)
  [23]     : Kayan pencereli gorsel hareket hizi (norm_rel_speed, update_target_motion ile 1:1)
  [24]     : Dedektor / YOLO guven skoru (norm_det_conf)
  [25]     : Atis belirsizligi tahmini (norm_shot_unc; shot_idx & onceki atis artigi)
  [26]     : Oturma suresi ilerlemesi (norm_settle_progress; gercek gecen sure)

Opsiyonel +9-D Privileged Critic (Toplam 36-D; yalnizca egitimde kullanilir):
  [27]     : Gurultusuz gercek vurus hatasi / hedef yaricapi orani
  [28..29] : Gurultusuz acisal hatalar (ep_deg, et_deg)
  [30]     : Gercek kayma hizi (slip_vel_dps)
  [31]     : Gercek balistik dagilim standart sapmasi (true_sigma_m)
  [32..33] : Disli temas yonu (gear_dir_pan, gear_dir_tilt)
  [34]     : Aktif disli boslugu (backlash_deg)
  [35]     : Aktif tasima gecikmesi (delay_s)
================================================================================
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from turret_dart.config import CONFIG as DART_CONFIG
from turret_dart.rl.dart_tracker_env import DartTrackerEnv
from turret_dart.rl_fire import build_fire_27_obs
from turret_fcs.rl_controller import RLController


MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_STATIC_TRACKER_PATH = MODELS_DIR / "dart_tracker_policy.npz"
DEFAULT_ROTATING_TRACKER_PATH = MODELS_DIR / "dart_rotating_tracker_policy.npz"

SCENARIO_GROUPS = ("static_bullseye", "static_ring", "rotating_segment")
BOARD_RADIUS_M = float(DART_CONFIG.board.board_radius_m)


def _load_frozen_tracker(model_path: Path) -> RLController:
    """0-wrapper uretim takip politikasini salt cikarim icin dondurulmus yukler."""
    ctrl = RLController(
        model_path=str(model_path),
        auto_load=True,
        soft_deadband_enabled=False,
        reversal_damping=1.0,
        taper_pan_deg=0.0,
        taper_tilt_deg=0.0,
        in_flight_damping=0.0,
        cmd_accel_pan_deg_s2=0.0,
        cmd_accel_tilt_deg_s2=0.0,
        asymmetric_braking=False,
    )
    if not ctrl.is_loaded or ctrl.model is None:
        raise FileNotFoundError(f"Dondurulmus takip politikasi yuklenemedi: {model_path} ({ctrl.load_error})")
    return ctrl


class DartFireEnv(gym.Env):
    """Dondurulmus Pan/Tilt takipcileri uzerinde 27-D sifir-oracle (+9-D critic) RL atesleme ortami."""

    metadata = {"render_modes": [], "render_fps": 30}

    ACTOR_OBS_DIM = 27
    PRIV_DIM = 9

    def __init__(
        self,
        static_tracker_path: Optional[Path] = None,
        rotating_tracker_path: Optional[Path] = None,
        max_steps: int = 135,
        settle_grace_steps: int = 18,
        nominal_dart_speed_mps: float = 11.7,
        enable_randomization: bool = True,
        enable_blur_bursts: bool = True,
        terminate_on_fire: bool = False,
        privileged_critic: bool = True,
        static_tracker: Optional[RLController] = None,
        rotating_tracker: Optional[RLController] = None,
    ):
        super().__init__()
        self.max_steps = int(max_steps)
        self.settle_grace_steps = int(settle_grace_steps)
        self.nominal_dart_speed_mps = max(4.0, float(nominal_dart_speed_mps))
        self.enable_randomization = bool(enable_randomization)
        self.enable_blur_bursts = bool(enable_blur_bursts)
        self.terminate_on_fire = bool(terminate_on_fire)
        self.privileged_critic = bool(privileged_critic)

        st_path = Path(static_tracker_path) if static_tracker_path is not None else DEFAULT_STATIC_TRACKER_PATH
        rot_path = Path(rotating_tracker_path) if rotating_tracker_path is not None else DEFAULT_ROTATING_TRACKER_PATH

        self._static_tracker = static_tracker if static_tracker is not None else _load_frozen_tracker(st_path)
        self._rotating_tracker = rotating_tracker if rotating_tracker is not None else _load_frozen_tracker(rot_path)

        self._inner = DartTrackerEnv(
            render_mode=None,
            dt=0.032,
            latency_steps=3,
            enable_randomization=self.enable_randomization,
            max_steps=self.max_steps,
            settle_grace_steps=self.settle_grace_steps,
            fire_reward_weight=0.0,
            lead_aware=True,
            nominal_dart_speed_mps=self.nominal_dart_speed_mps,
        )

        total_obs_dim = self.ACTOR_OBS_DIM + (self.PRIV_DIM if self.privileged_critic else 0)
        low = -np.ones(total_obs_dim, dtype=np.float32) * 1.5
        high = np.ones(total_obs_dim, dtype=np.float32) * 1.5
        if self.privileged_critic:
            low[self.ACTOR_OBS_DIM :] = -3.0
            high[self.ACTOR_OBS_DIM :] = 3.0
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Discrete(2)

        self.scenario_group: str = "static_bullseye"
        self.target_radius_m: float = 0.015
        self._base_yolo_noise_std: float = 1.2
        self._det_conf: float = 0.90
        self._shot_idx: int = 0
        self._true_sigma_m: float = 0.003
        self._shot_unc: float = 0.50
        self._rel_speed_est: float = 0.0
        self._motion_window: deque[tuple[float, float, float]] = deque(maxlen=6)
        self._burst_steps_left: int = 0
        self._hittable_seen: bool = False
        self._shot_fired: bool = False
        self._last_obs_21: np.ndarray = np.zeros(21, dtype=np.float32)
        self._step_idx: int = 0
        self._prev_err_pair: tuple[float, float] = (0.0, 0.0)
        self._active_tracker: RLController = self._static_tracker

    def _get_dist_m(self) -> float:
        return float(max(0.4, np.linalg.norm(self._inner.target_pos_3d)))

    def _update_visual_rel_speed(self) -> float:
        """`turret_dart/rl_tracker.py` kayan pencereli gorsel hiz kestiricisiyle 1:1 uyumlu."""
        dist_m = self._get_dist_m()
        if self.scenario_group == "rotating_segment":
            rx_true = (float(self._inner.target_pos_3d[0]) - float(self._inner._spin_cx)) / BOARD_RADIUS_M
            ry_true = (float(self._inner.target_pos_3d[1]) - float(self._inner._spin_cy)) / BOARD_RADIUS_M
        else:
            rx_true, ry_true = 0.0, 0.0

        board_r_px = max(12.0, float(self._inner.fx) * (BOARD_RADIUS_M / max(0.3, dist_m)))
        px_noise_std = float(self._inner.yolo_noise_std)
        rx_noise = float(self.np_random.normal(0.0, px_noise_std / board_r_px)) if px_noise_std > 0 else 0.0
        ry_noise = float(self.np_random.normal(0.0, px_noise_std / board_r_px)) if px_noise_std > 0 else 0.0

        sim_t = float(self._step_idx * self._inner.dt)
        self._motion_window.append((sim_t, rx_true + rx_noise, ry_true + ry_noise))
        if len(self._motion_window) < 5:
            self._rel_speed_est = 0.0
            return 0.0

        pts = list(self._motion_window)
        dt_win = pts[-1][0] - pts[0][0]
        if dt_win < 0.11:
            self._rel_speed_est = 0.0
            return 0.0
        net_dist = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
        self._rel_speed_est = float(net_dist / dt_win)
        return self._rel_speed_est

    def _build_obs(
        self,
        obs_21: np.ndarray,
        hit_err_noiseless_m: float,
        ep_deg: float,
        et_deg: float,
        slip_vel_dps: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        dist_m = self._get_dist_m()
        elapsed_s = float(self._step_idx * self._inner.dt)
        obs_27 = build_fire_27_obs(
            obs_21=obs_21,
            target_radius_m=self.target_radius_m,
            dist_m=dist_m,
            speed_mps=self.nominal_dart_speed_mps,
            rel_speed=self._rel_speed_est,
            det_conf=self._det_conf,
            shot_unc=self._shot_unc,
            elapsed_s=elapsed_s,
        )
        if not self.privileged_critic:
            return obs_27, obs_27

        priv = np.clip(
            np.array(
                [
                    float(hit_err_noiseless_m) / max(0.01, self.target_radius_m) - 1.0,
                    float(ep_deg) / 3.0,
                    float(et_deg) / 3.0,
                    float(slip_vel_dps) / 15.0,
                    (float(self._true_sigma_m) - 0.004) / 0.003,
                    float(self._inner.gear_dir_pan),
                    float(self._inner.gear_dir_tilt),
                    (float(self._inner.backlash_deg) - 1.61) / 0.5,
                    (float(self._inner._active_delay_s) - 0.105) / 0.04,
                ],
                dtype=np.float32,
            ),
            -3.0,
            3.0,
        )
        return np.concatenate([obs_27, priv], dtype=np.float32), obs_27

    def _compute_impact_error_m(
        self,
        ep_deg: float,
        et_deg: float,
        slip_vel_dps: float,
        dist_m: float,
        *,
        add_dispersion: bool,
    ) -> float:
        dx_m = dist_m * math.tan(math.radians(float(np.clip(ep_deg, -45.0, 45.0))))
        dy_m = dist_m * math.tan(math.radians(float(np.clip(et_deg, -45.0, 45.0))))
        slip_deg = min(8.0, 0.015 * max(0.0, float(slip_vel_dps)))
        slip_m = dist_m * math.tan(math.radians(slip_deg))
        if not add_dispersion:
            return float(math.hypot(dx_m, dy_m) + slip_m)
        sigma_m = float(self._true_sigma_m)
        disp_x = float(self.np_random.normal(0.0, sigma_m))
        disp_y = float(self.np_random.normal(0.0, sigma_m))
        return float(math.hypot(dx_m + disp_x, dy_m + disp_y) + slip_m)

    def _sample_conf_and_noise(self) -> None:
        if (not self.enable_randomization) or (not self.enable_blur_bursts):
            self._det_conf = 0.92 if self.enable_randomization else 0.95
            self._inner.yolo_noise_std = self._base_yolo_noise_std
            return

        if self._burst_steps_left > 0:
            self._burst_steps_left -= 1
            self._det_conf = float(self.np_random.uniform(0.25, 0.39))
            self._inner.yolo_noise_std = self._base_yolo_noise_std * 2.5
        else:
            if self._step_idx >= 8 and float(self.np_random.random()) < 0.045:
                self._burst_steps_left = int(self.np_random.integers(4, 10))
                self._det_conf = float(self.np_random.uniform(0.25, 0.39))
                self._inner.yolo_noise_std = self._base_yolo_noise_std * 2.5
            else:
                self._det_conf = float(np.clip(self.np_random.uniform(0.70, 0.99), 0.45, 1.0))
                self._inner.yolo_noise_std = self._base_yolo_noise_std

    def _sample_shot_uncertainty(self) -> None:
        if not self.enable_randomization:
            self._shot_idx = 1
            self._true_sigma_m = 0.0025
            self._shot_unc = 0.30
            return

        self._shot_idx = int(self.np_random.choice([0, 1, 2, 3], p=[0.40, 0.20, 0.20, 0.20]))
        if self._shot_idx == 0:
            self._true_sigma_m = float(self.np_random.uniform(0.0040, 0.0070))
            self._shot_unc = 1.0
        else:
            self._true_sigma_m = float(self.np_random.uniform(0.0018, 0.0045))
            noisy_est = (self._true_sigma_m - 0.0018) / 0.003 + float(self.np_random.normal(0.0, 0.15))
            self._shot_unc = float(np.clip(0.15 + 0.70 * noisy_est, 0.10, 0.90))

    def _reseed_inner_queues(self) -> np.ndarray:
        sensor_obs = self._inner._get_sensor_obs()
        self._inner.obs_queue.clear()
        for _ in range(self._inner.latency_steps + 1):
            self._inner.obs_queue.append(sensor_obs.copy())
        self._inner._obs_time_queue.clear()
        if self._inner.sysid_loaded or self._inner.fractional_delay_dr:
            self._inner._obs_time_queue.append((0.0, sensor_obs.copy()))
        init_err_2d = np.array([float(sensor_obs[0]), float(sensor_obs[1])], dtype=np.float32)
        self._inner.err_history.clear()
        for _ in range(self._inner.err_history_len):
            self._inner.err_history.append(init_err_2d.copy())
        return self._inner._get_obs(delayed_sensor=sensor_obs)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        forced_group = options.get("scenario_group") if isinstance(options, dict) else None
        if forced_group in SCENARIO_GROUPS:
            self.scenario_group = str(forced_group)
        else:
            idx = int(self.np_random.integers(0, 3))
            self.scenario_group = SCENARIO_GROUPS[idx]

        if self.scenario_group == "static_bullseye":
            traj_type = str(self.np_random.choice(["static", "corner_static", "near_lock"], p=[0.55, 0.25, 0.20]))
            self.target_radius_m = 0.015
        elif self.scenario_group == "static_ring":
            traj_type = str(self.np_random.choice(["static", "corner_static", "near_lock"], p=[0.55, 0.25, 0.20]))
            self.target_radius_m = float(self.np_random.uniform(0.025, 0.045))
        else:
            traj_type = "circular_spin"
            self.target_radius_m = float(self.np_random.uniform(0.020, 0.040))

        inner_seed = int(self.np_random.integers(0, 2**31 - 1))
        obs_full, _ = self._inner.reset(seed=inner_seed, options={"trajectory_type": traj_type})

        if self.scenario_group == "rotating_segment":
            start_z = float(self.np_random.uniform(1.05, 3.00))
            pan_c_deg = float(self.np_random.uniform(-10.0, 10.0)) if self.enable_randomization else 0.0
            tilt_c_deg = float(self.np_random.uniform(-5.0, 6.0)) if self.enable_randomization else 2.0
            self._inner._spin_cx = start_z * math.tan(math.radians(pan_c_deg))
            self._inner._spin_cy = math.hypot(self._inner._spin_cx, start_z) * math.tan(math.radians(tilt_c_deg))
            self._inner._spin_cz = start_z
            self._inner._spin_r = float(self.np_random.uniform(0.05, 0.15))
            spin_dir = float(self.np_random.choice([-1.0, 1.0]))
            self._inner._spin_omega = spin_dir * float(self.np_random.uniform(0.50, 1.45))
            self._inner._spin_phase = float(self.np_random.uniform(0.0, 2.0 * math.pi))
            sx = self._inner._spin_cx + self._inner._spin_r * math.cos(self._inner._spin_phase)
            sy = self._inner._spin_cy + self._inner._spin_r * math.sin(self._inner._spin_phase)
            self._inner.target_pos_3d = np.array([sx, sy, start_z], dtype=np.float32)
            self._inner.target_vel_3d = np.array(
                [
                    -self._inner._spin_r * self._inner._spin_omega * math.sin(self._inner._spin_phase),
                    self._inner._spin_r * self._inner._spin_omega * math.cos(self._inner._spin_phase),
                    0.0,
                ],
                dtype=np.float32,
            )
            obs_full = self._reseed_inner_queues()
            self._active_tracker = self._rotating_tracker
        else:
            cur_z = float(self._inner.target_pos_3d[2])
            if cur_z < 1.05 or cur_z > 3.00:
                new_z = float(self.np_random.uniform(1.05, 3.00))
                scale = new_z / max(0.1, cur_z)
                self._inner.target_pos_3d[0] *= scale
                self._inner.target_pos_3d[1] *= scale
                self._inner.target_pos_3d[2] = new_z
                obs_full = self._reseed_inner_queues()
            self._active_tracker = self._static_tracker

        self._base_yolo_noise_std = float(self._inner.yolo_noise_std)
        self._sample_shot_uncertainty()
        self._burst_steps_left = 0
        self._step_idx = 0
        self._hittable_seen = False
        self._shot_fired = False
        self._motion_window.clear()
        self._rel_speed_est = 0.0
        self._sample_conf_and_noise()
        self._update_visual_rel_speed()

        ep0, et0 = (
            self._inner._lead_target_err_deg()
            if self.scenario_group == "rotating_segment"
            else self._inner._true_err_deg()
        )
        self._prev_err_pair = (float(ep0), float(et0))
        self._last_obs_21 = np.asarray(obs_full[:21], dtype=np.float32).copy()
        err0_nl = self._compute_impact_error_m(ep0, et0, 0.0, self._get_dist_m(), add_dispersion=False)

        obs_full_out, obs_27 = self._build_obs(self._last_obs_21, err0_nl, ep0, et0, 0.0)
        return obs_full_out, {
            "scenario_group": self.scenario_group,
            "target_radius_m": float(self.target_radius_m),
            "distance_m": self._get_dist_m(),
            "obs_21": self._last_obs_21.copy(),
            "obs_27": obs_27.copy(),
            "det_conf": float(self._det_conf),
            "shot_unc": float(self._shot_unc),
            "rel_speed": float(self._rel_speed_est),
            "step_idx": 0,
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_fire = int(action)
        self._step_idx += 1

        # 1. Dondurulmus takipciyle mevcut gozlemden Pan/Tilt adimini uret
        pan_tilt_act, _ = self._active_tracker.model.predict(self._last_obs_21, deterministic=True)
        pan_tilt_act = np.clip(np.asarray(pan_tilt_act, dtype=np.float32).reshape(2), -1.0, 1.0)

        conf_at_decision = float(self._det_conf)
        self._sample_conf_and_noise()

        # 2. Alttaki DartTrackerEnv fizigini ilerlet
        act3 = np.array([float(pan_tilt_act[0]), float(pan_tilt_act[1]), -1.0], dtype=np.float32)
        obs_full, _, _, _, inner_info = self._inner.step(act3)
        self._last_obs_21 = np.asarray(obs_full[:21], dtype=np.float32).copy()

        # 3. Gercek dart vurus hatasini ve gorsel hiz kestirimini guncelle
        dist_m = self._get_dist_m()
        if self.scenario_group == "rotating_segment":
            ep_deg, et_deg = self._inner._lead_target_err_deg()
        else:
            ep_deg, et_deg = self._inner._true_err_deg()

        dt_safe = max(1e-4, float(self._inner.dt))
        slip_vel_dps = math.hypot(
            (ep_deg - self._prev_err_pair[0]) / dt_safe,
            (et_deg - self._prev_err_pair[1]) / dt_safe,
        )
        self._prev_err_pair = (float(ep_deg), float(et_deg))

        hit_err_noiseless = self._compute_impact_error_m(
            ep_deg, et_deg, slip_vel_dps, dist_m, add_dispersion=False
        )
        hit_err_m = self._compute_impact_error_m(
            ep_deg, et_deg, slip_vel_dps, dist_m, add_dispersion=True
        )
        self._update_visual_rel_speed()

        sigma_m = float(self._true_sigma_m)
        safe_r = max(0.005, self.target_radius_m - 0.8 * sigma_m)
        good_now = (
            (self._step_idx >= self.settle_grace_steps)
            and (conf_at_decision >= 0.45)
            and (hit_err_noiseless <= safe_r)
        )
        is_hittable_now = (
            (self._step_idx >= self.settle_grace_steps)
            and (conf_at_decision >= 0.45)
            and (hit_err_noiseless <= self.target_radius_m)
        )
        if is_hittable_now:
            self._hittable_seen = True

        terminated = False
        truncated = False
        fired = act_fire == 1
        premature = False
        low_conf_fire = False
        is_hit = False

        r_fire_shot = 0.0
        if fired and (not self._shot_fired):
            self._shot_fired = True
            if self._step_idx < self.settle_grace_steps:
                premature = True
                r_fire_shot = -8.0
            elif conf_at_decision < 0.40:
                low_conf_fire = True
                r_fire_shot = -7.0
            elif hit_err_m <= self.target_radius_m:
                is_hit = True
                center_q = max(0.0, 1.0 - hit_err_m / max(1e-5, self.target_radius_m))
                r_fire_shot = 10.0 + 4.0 * center_q
            else:
                miss_m = hit_err_m - self.target_radius_m
                r_fire_shot = -6.0 - min(6.0, 40.0 * miss_m)

        if self.terminate_on_fire:
            if fired:
                terminated = True
                reward = r_fire_shot
            else:
                reward = -0.015
                if self._step_idx >= self.max_steps:
                    truncated = True
                    reward += -9.0 if self._hittable_seen else -2.0
        else:
            r_cons = (0.25 if fired else -0.10) if good_now else (-0.15 if fired else 0.02)
            timeout_pen = 0.0
            if self._step_idx >= self.max_steps:
                truncated = True
                if not self._shot_fired:
                    timeout_pen = -9.0 if self._hittable_seen else -2.0
            reward = r_fire_shot + r_cons + timeout_pen

        obs_full_out, obs_27 = self._build_obs(
            self._last_obs_21, hit_err_noiseless, ep_deg, et_deg, slip_vel_dps
        )
        info = {
            "fired": bool(fired),
            "hit": bool(is_hit),
            "hit_err_m": float(hit_err_m),
            "hit_err_noiseless_m": float(hit_err_noiseless),
            "target_radius_m": float(self.target_radius_m),
            "scenario_group": self.scenario_group,
            "det_conf": float(conf_at_decision),
            "shot_unc": float(self._shot_unc),
            "rel_speed": float(self._rel_speed_est),
            "fire_time_s": float(self._step_idx * self._inner.dt),
            "step_idx": int(self._step_idx),
            "premature": bool(premature),
            "low_conf_fire": bool(low_conf_fire),
            "hittable_seen": bool(self._hittable_seen),
            "obs_21": self._last_obs_21.copy(),
            "obs_27": obs_27.copy(),
            "err_tot_deg": float(inner_info.get("err_tot_deg", math.hypot(ep_deg, et_deg))),
            "slip_vel_dps": float(slip_vel_dps),
            "distance_m": float(dist_m),
        }
        return obs_full_out, float(reward), terminated, truncated, info
