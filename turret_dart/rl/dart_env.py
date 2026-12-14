"""
================================================================================
DART CHALLENGE: 2. MODEL - 4-ATISLIK COK-ADIMLI 3B BALISTIK RL ORTAMI
================================================================================
Taret hedefe kilitlendikten sonra mesafe (1.05 - 3.00 m), dikey kot farki
(-0.42 - +0.42 m), gizli sabit yan ruzgar (-3.0 - +3.0 m/s), kalibrasyon
ofseti (-1.5 - +1.5 deg) ve aerodinamik surukleme rasgelelestirmesi altinda
4 atislik episodik ortam sunar:
  - 8 boyutlu gozlem: [norm_dist, norm_delta_z, norm_shot_idx,
                       prev_err_x, prev_err_z,
                       prev_act_tilt, prev_act_speed, prev_act_pan]
  - 3 boyutlu eylem:  [tilt_offset_deg, speed_mps, pan_trim_deg]

Her adimda tam 3B karesel hava direncli ve yan ruzgarli RK4 yorunge
entegrasyonu kosturulur; ajan onceki atisin 2B darbe hatasina bakarak
yan ruzgari ve egim sapmasini calisma zamaninda RK4 veya analitik ILC
olmadan dogrudan sinir agindan ogrenir.
================================================================================
"""

import math
from typing import Any, Dict, Optional, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from turret_dart.config import CONFIG
from turret_dart.yolo.dart_detector import compute_dartboard_score


def solve_rk4_dart_trajectory(
    dist_m: float,
    v0: float,
    theta_launch_rad: float,
    target_rel_y: float = 0.0,
    floor_rel_y: float = -1.0387,
    g: float = CONFIG.ballistics.gravity,
    k_drag: float = CONFIG.ballistics.drag_k,
    dt: float = 0.0005,
    max_time_s: float = 1.5,
) -> Tuple[float, float, float, float, float, bool]:
    """
    1.25 g sunger dartin namludan (x=0, y=0) cikip karesel hava direnci
    (a_drag = -k_drag * |v| * v) altinda dikey dart tahtasi duzlemine (x=dist_m)
    ulasmasini 4. derece Runge-Kutta (RK4) ile simule eder.

    Donus: (final_y, t_flight, v_impact, vy, radial_err_m, hit_floor)
    """
    x = 0.0
    y = 0.0
    vx = v0 * math.cos(theta_launch_rad)
    vy = v0 * math.sin(theta_launch_rad)
    t = 0.0
    hit_floor = False

    while x < dist_m and t < max_time_s:
        step_dt = dt
        if vx > 1e-4 and (dist_m - x) < vx * step_dt:
            step_dt = max(1e-5, (dist_m - x) / vx)

        def deriv(s_vx: float, s_vy: float):
            spd = math.hypot(s_vx, s_vy)
            ax = -k_drag * spd * s_vx
            ay = -g - k_drag * spd * s_vy
            return s_vx, s_vy, ax, ay

        vx1, vy1, ax1, ay1 = deriv(vx, vy)
        vx2, vy2, ax2, ay2 = deriv(vx + 0.5 * step_dt * ax1, vy + 0.5 * step_dt * ay1)
        vx3, vy3, ax3, ay3 = deriv(vx + 0.5 * step_dt * ax2, vy + 0.5 * step_dt * ay2)
        vx4, vy4, ax4, ay4 = deriv(vx + step_dt * ax3, vy + step_dt * ay3)

        x += (step_dt / 6.0) * (vx1 + 2.0 * vx2 + 2.0 * vx3 + vx4)
        y += (step_dt / 6.0) * (vy1 + 2.0 * vy2 + 2.0 * vy3 + vy4)
        vx += (step_dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vy += (step_dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
        t += step_dt

        if y <= floor_rel_y:
            hit_floor = True
            break

    radial_err_m = abs(y - target_rel_y)
    return y, t, math.hypot(vx, vy), vy, radial_err_m, hit_floor


def solve_rk4_dart_3d(
    dist_m: float,
    v0: float,
    theta_launch_rad: float,
    pan_trim_rad: float = 0.0,
    wind_mps: float = 0.0,
    floor_rel_z: float = -1.0387,
    g: float = CONFIG.ballistics.gravity,
    k_drag: float = CONFIG.ballistics.drag_k,
    k_side: float = CONFIG.ballistics.wind_side_drag_k,
    dt: float = 0.0005,
    max_time_s: float = 1.5,
) -> Tuple[float, float, float, float, float, bool]:
    """
    1.25 g sunger dartin tam 3B koordinatlarda (x_fwd, y_lat, z_vert)
    karesel hava direnci ve yan ruzgar (wind_mps) altinda tahta duzlemine
    (x_fwd = dist_m) ulasmasini 4. derece Runge-Kutta (RK4) ile simule eder.

    Isaret kurali:
      +pan_trim_rad -> saga (+y_lat) yonelim
      +wind_mps     -> saga (+y_lat) ruzgar suruklemesi

    Donus: (impact_y_lat, impact_z_vert, t_flight, v_impact, vz_impact, hit_floor)
    """
    x_fwd = 0.0
    y_lat = 0.0
    z_vert = 0.0
    cos_th = math.cos(theta_launch_rad)
    vx = v0 * cos_th * math.cos(pan_trim_rad)
    vy = v0 * cos_th * math.sin(pan_trim_rad)
    vz = v0 * math.sin(theta_launch_rad)
    t = 0.0
    hit_floor = False

    def deriv(s_vx: float, s_vy: float, s_vz: float):
        v_rel_y = s_vy - wind_mps
        spd_rel = math.sqrt(s_vx * s_vx + v_rel_y * v_rel_y + s_vz * s_vz)
        ax = -k_drag * spd_rel * s_vx
        ay = k_side * abs(wind_mps - s_vy) * (wind_mps - s_vy)
        az = -g - k_drag * spd_rel * s_vz
        return s_vx, s_vy, s_vz, ax, ay, az

    while x_fwd < dist_m and t < max_time_s and vx > 1e-4:
        step_dt = dt
        if (dist_m - x_fwd) < vx * step_dt:
            step_dt = max(1e-5, (dist_m - x_fwd) / vx)

        vx1, vy1, vz1, ax1, ay1, az1 = deriv(vx, vy, vz)
        vx2, vy2, vz2, ax2, ay2, az2 = deriv(
            vx + 0.5 * step_dt * ax1,
            vy + 0.5 * step_dt * ay1,
            vz + 0.5 * step_dt * az1,
        )
        vx3, vy3, vz3, ax3, ay3, az3 = deriv(
            vx + 0.5 * step_dt * ax2,
            vy + 0.5 * step_dt * ay2,
            vz + 0.5 * step_dt * az2,
        )
        vx4, vy4, vz4, ax4, ay4, az4 = deriv(
            vx + step_dt * ax3,
            vy + step_dt * ay3,
            vz + step_dt * az3,
        )

        x_fwd += (step_dt / 6.0) * (vx1 + 2.0 * vx2 + 2.0 * vx3 + vx4)
        y_lat += (step_dt / 6.0) * (vy1 + 2.0 * vy2 + 2.0 * vy3 + vy4)
        z_vert += (step_dt / 6.0) * (vz1 + 2.0 * vz2 + 2.0 * vz3 + vz4)
        vx += (step_dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vy += (step_dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
        vz += (step_dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        t += step_dt

        if z_vert <= floor_rel_z:
            hit_floor = True
            break

    v_impact = math.sqrt(vx * vx + vy * vy + vz * vz)
    return y_lat, z_vert, t, v_impact, vz, hit_floor


class BallisticDartEnv(gym.Env):
    """
    2. Model: 4 atislik cok-adimli 3B dart tahtasi balistik ve ruzgar adaptasyon ortami.
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, domain_randomization: bool = True, max_shots: int = 4):
        super().__init__()
        self.domain_randomization = bool(domain_randomization)
        self.max_shots = int(max_shots)

        # Gozlem Uzayi: 8 Boyut [-1.0, 1.0]
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(CONFIG.rl.obs_dim,),
            dtype=np.float32,
        )

        # Eylem Uzayi: 3 Boyut [-1.0, 1.0] -> [norm_tilt_offset, norm_speed, norm_pan_trim]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(CONFIG.rl.act_dim,),
            dtype=np.float32,
        )

        self.board_distance_m = 1.65
        self.board_height_offset_m = 0.0
        self.wind_mps = 0.0
        self.ep_k_drag = float(CONFIG.ballistics.drag_k)
        self.ep_k_side = float(CONFIG.ballistics.wind_side_drag_k)
        self.ep_pitch_offset_deg = 0.0

        self.shot_idx = 0
        self.prev_meas_dx_m = 0.0
        self.prev_meas_dz_m = 0.0
        self.prev_action = np.zeros(CONFIG.rl.act_dim, dtype=np.float32)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        if self.domain_randomization:
            self.board_distance_m = float(self.np_random.uniform(1.05, 3.00))
            self.board_height_offset_m = float(self.np_random.uniform(-0.42, 0.42))
            self.wind_mps = float(self.np_random.uniform(-3.0, 3.0))
            self.ep_k_drag = float(CONFIG.ballistics.drag_k) * float(self.np_random.uniform(0.90, 1.10))
            self.ep_k_side = float(CONFIG.ballistics.wind_side_drag_k) * float(self.np_random.uniform(0.90, 1.10))
            self.ep_pitch_offset_deg = float(self.np_random.uniform(-1.5, 1.5))
        else:
            self.board_distance_m = 1.65
            self.board_height_offset_m = 0.0
            self.wind_mps = 0.0
            self.ep_k_drag = float(CONFIG.ballistics.drag_k)
            self.ep_k_side = float(CONFIG.ballistics.wind_side_drag_k)
            self.ep_pitch_offset_deg = 0.0

        if options:
            if "distance_m" in options:
                self.board_distance_m = float(options["distance_m"])
            if "delta_z_m" in options:
                self.board_height_offset_m = float(options["delta_z_m"])
            if "wind_mps" in options:
                self.wind_mps = float(options["wind_mps"])
            if "ep_k_drag" in options:
                self.ep_k_drag = float(options["ep_k_drag"])
            if "ep_k_side" in options:
                self.ep_k_side = float(options["ep_k_side"])
            if "ep_pitch_offset_deg" in options:
                self.ep_pitch_offset_deg = float(options["ep_pitch_offset_deg"])

        self.shot_idx = 0
        self.prev_meas_dx_m = 0.0
        self.prev_meas_dz_m = 0.0
        self.prev_action = np.zeros(CONFIG.rl.act_dim, dtype=np.float32)

        obs = self._get_obs()
        info = {
            "distance_m": self.board_distance_m,
            "delta_z_m": self.board_height_offset_m,
            "wind_mps": self.wind_mps,
            "shot_idx": self.shot_idx,
        }
        return obs, info

    def _get_obs(self) -> np.ndarray:
        norm_dist = float(np.clip((self.board_distance_m - 2.0) / 1.05, -1.0, 1.0))
        norm_delta_z = float(np.clip(self.board_height_offset_m / 0.45, -1.0, 1.0))
        norm_shot_idx = float(np.clip((float(self.shot_idx) / 3.0) * 2.0 - 1.0, -1.0, 1.0))
        if self.shot_idx > 0:
            prev_err_x_norm = float(np.clip(self.prev_meas_dx_m / 0.25, -1.0, 1.0))
            prev_err_z_norm = float(np.clip(self.prev_meas_dz_m / 0.25, -1.0, 1.0))
            prev_act_tilt = float(np.clip(self.prev_action[0], -1.0, 1.0))
            prev_act_speed = float(np.clip(self.prev_action[1], -1.0, 1.0))
            prev_act_pan = float(np.clip(self.prev_action[2], -1.0, 1.0))
        else:
            prev_err_x_norm = 0.0
            prev_err_z_norm = 0.0
            prev_act_tilt = 0.0
            prev_act_speed = 0.0
            prev_act_pan = 0.0
        return np.array(
            [
                norm_dist,
                norm_delta_z,
                norm_shot_idx,
                prev_err_x_norm,
                prev_err_z_norm,
                prev_act_tilt,
                prev_act_speed,
                prev_act_pan,
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(CONFIG.rl.act_dim), -1.0, 1.0)

        tilt_min = float(CONFIG.rl.tilt_offset_min_deg)
        tilt_max = float(CONFIG.rl.tilt_offset_max_deg)
        tilt_offset_deg = float(tilt_min + 0.5 * (float(act[0]) + 1.0) * (tilt_max - tilt_min))

        speed_min = float(CONFIG.rl.speed_min_mps)
        speed_max = float(CONFIG.rl.speed_max_mps)
        launch_speed = float(speed_min + 0.5 * (float(act[1]) + 1.0) * (speed_max - speed_min))

        pan_min = float(CONFIG.rl.pan_trim_min_deg)
        pan_max = float(CONFIG.rl.pan_trim_max_deg)
        pan_trim_deg = float(pan_min + 0.5 * (float(act[2]) + 1.0) * (pan_max - pan_min))

        v0 = launch_speed
        pitch_jitter_deg = 0.0
        pan_jitter_deg = 0.0
        sens_dx_noise = 0.0
        sens_dz_noise = 0.0
        if self.domain_randomization:
            v0 = max(1.0, v0 + float(self.np_random.normal(0.0, 0.05)))
            pitch_jitter_deg = float(self.np_random.normal(0.0, 0.15))
            pan_jitter_deg = float(self.np_random.normal(0.0, 0.15))
            sens_dx_noise = float(self.np_random.normal(0.0, 0.003))
            sens_dz_noise = float(self.np_random.normal(0.0, 0.003))

        theta_rad = math.radians(tilt_offset_deg + self.ep_pitch_offset_deg + pitch_jitter_deg)
        pan_rad = math.radians(pan_trim_deg + pan_jitter_deg)

        impact_y_lat, impact_z_vert, t_flight, v_impact, vz_impact, hit_floor = solve_rk4_dart_3d(
            dist_m=self.board_distance_m,
            v0=v0,
            theta_launch_rad=theta_rad,
            pan_trim_rad=pan_rad,
            wind_mps=self.wind_mps,
            k_drag=self.ep_k_drag,
            k_side=self.ep_k_side,
        )

        horizontal_err_m = float(impact_y_lat)
        vertical_err_m = float(impact_z_vert - self.board_height_offset_m)
        radial_err_m = float(math.hypot(horizontal_err_m, vertical_err_m))

        score, ring_name = compute_dartboard_score(radial_err_m)
        is_bullseye = radial_err_m <= CONFIG.board.bullseye_radius_m
        is_outer_bull = radial_err_m <= CONFIG.board.outer_bull_radius_m

        speed_penalty = float(CONFIG.rl.speed_penalty_weight * (launch_speed ** 2))
        if hit_floor:
            reward = -50.0 - 30.0 * radial_err_m
        else:
            bullseye_gauss = 80.0 * math.exp(-0.5 * (radial_err_m / 0.020) ** 2)
            wide_gauss = 30.0 * math.exp(-0.5 * (radial_err_m / 0.080) ** 2)
            reward = float(score * 2.0 + bullseye_gauss + wide_gauss - 30.0 * radial_err_m - speed_penalty)

        meas_dx_m = horizontal_err_m + sens_dx_noise
        meas_dz_m = vertical_err_m + sens_dz_noise
        shot_idx_taken = self.shot_idx

        self.prev_meas_dx_m = meas_dx_m
        self.prev_meas_dz_m = meas_dz_m
        self.prev_action = act.copy()
        self.shot_idx += 1

        terminated = bool(self.shot_idx >= self.max_shots)
        truncated = False
        obs = self._get_obs()

        info = {
            "bullseye": is_bullseye,
            "outer_bull": is_outer_bull,
            "score": score,
            "ring_name": ring_name,
            "miss_dist_m": radial_err_m,
            "horizontal_err_m": horizontal_err_m,
            "vertical_err_m": vertical_err_m,
            "meas_dx_m": meas_dx_m,
            "meas_dz_m": meas_dz_m,
            "tilt_deg": tilt_offset_deg,
            "speed_mps": launch_speed,
            "pan_trim_deg": pan_trim_deg,
            "shot_idx": shot_idx_taken,
            "wind_mps": self.wind_mps,
            "distance_m": self.board_distance_m,
            "delta_z_m": self.board_height_offset_m,
            "flight_time_s": t_flight,
            "impact_speed_mps": v_impact,
            "vy_mps": vz_impact,
            "hit_floor": hit_floor,
        }
        return obs, float(reward), terminated, truncated, info


DartboardEnv = BallisticDartEnv
