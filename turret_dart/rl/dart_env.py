"""
================================================================================
DART CHALLENGE: 2. MODEL - BALISTIK ACI VE VOLAN HIZI ORTAMI (DARTBOARD ENV)
================================================================================
Taret bullseye merkezine kilitlendikten sonra (1. Model sayesinde), tahtanin
mesafesine (1.0 - 3.1 m) ve dikey kot farkina (-0.45 - +0.45 m) gore:
  1. Mutlak Atis Egim Acisini (Tilt Offset: -5.0 - +28.0 deg)
  2. Volan Firlatici Cikis Hizini (Dart Muzzle Velocity: 4.0 - 12.0 m/s)
belirleyen 2. Asama Balistik RL ortami.

Odul fonksiyonu dart tahtasi halkalarina (50/25/20/10/5) ve bullseye merkezine
uzaklik uzerinden yogun Gauss yakinlik odulu verir.
================================================================================
"""

import math
from typing import Any, Dict, Tuple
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


class BallisticDartEnv(gym.Env):
    """
    2. Model: Dart tahtasi mesafesi ve yuksekligine gore atis acisi ve volan hizi ortami.
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, domain_randomization: bool = True):
        super().__init__()
        self.domain_randomization = domain_randomization

        # Gozlem Uzayi: 2 Boyut [-1.0, 1.0] -> [norm_distance, norm_height_offset]
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(CONFIG.rl.obs_dim,),
            dtype=np.float32,
        )

        # Eylem Uzayi: 2 Boyut [-1.0, 1.0] -> [norm_tilt_offset, norm_flywheel_speed]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(CONFIG.rl.act_dim,),
            dtype=np.float32,
        )

        self.board_distance_m = 1.65
        self.board_height_offset_m = 0.0

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        if self.domain_randomization:
            self.board_distance_m = float(self.np_random.uniform(1.10, 2.95))
            self.board_height_offset_m = float(self.np_random.uniform(-0.40, 0.40))
        else:
            self.board_distance_m = 1.65
            self.board_height_offset_m = 0.0

        obs = self._get_obs()
        return obs, {"distance_m": self.board_distance_m, "delta_z_m": self.board_height_offset_m}

    def _get_obs(self) -> np.ndarray:
        norm_dist = np.clip((self.board_distance_m - 2.05) / 1.05, -1.0, 1.0)
        norm_height = np.clip(self.board_height_offset_m / 0.45, -1.0, 1.0)
        return np.array([norm_dist, norm_height], dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        tilt_min = CONFIG.rl.tilt_offset_min_deg
        tilt_max = CONFIG.rl.tilt_offset_max_deg
        tilt_offset_deg = float(tilt_min + (action[0] + 1.0) * 0.5 * (tilt_max - tilt_min))

        speed_min = CONFIG.rl.speed_min_mps
        speed_max = CONFIG.rl.speed_max_mps
        launch_speed = float(speed_min + (action[1] + 1.0) * 0.5 * (speed_max - speed_min))

        v0 = launch_speed
        k_drag = float(CONFIG.ballistics.drag_k)
        lateral_err_m = 0.0
        if self.domain_randomization:
            v0 += float(self.np_random.normal(0.0, 0.05))
            k_drag *= float(self.np_random.uniform(0.92, 1.08))
            lateral_err_m = float(self.np_random.normal(0.0, 0.003))

        theta_launch_rad = math.radians(tilt_offset_deg)
        final_y, t_flight, v_end, vy, vert_err_m, hit_floor = solve_rk4_dart_trajectory(
            dist_m=self.board_distance_m,
            v0=v0,
            theta_launch_rad=theta_launch_rad,
            target_rel_y=self.board_height_offset_m,
            k_drag=k_drag,
        )

        radial_err_m = float(math.hypot(vert_err_m, lateral_err_m))
        score, ring_name = compute_dartboard_score(radial_err_m)
        is_bullseye = radial_err_m <= CONFIG.board.bullseye_radius_m
        is_outer_bull = radial_err_m <= CONFIG.board.outer_bull_radius_m

        speed_penalty = float(CONFIG.rl.speed_penalty_weight * (launch_speed ** 2))
        if hit_floor:
            reward = -50.0 - 15.0 * radial_err_m
        else:
            bullseye_gauss = 80.0 * math.exp(-0.5 * (radial_err_m / 0.020) ** 2)
            reward = float(score * 2.0 + bullseye_gauss - speed_penalty)

        info = {
            "bullseye": is_bullseye,
            "outer_bull": is_outer_bull,
            "score": score,
            "ring_name": ring_name,
            "miss_dist_m": radial_err_m,
            "vertical_err_m": float(final_y - self.board_height_offset_m),
            "tilt_deg": tilt_offset_deg,
            "speed_mps": launch_speed,
            "distance_m": self.board_distance_m,
            "flight_time_s": t_flight,
            "impact_speed_mps": v_end,
            "vy_mps": vy,
            "hit_floor": hit_floor,
        }

        terminated = True
        truncated = False
        obs = self._get_obs()
        return obs, float(reward), terminated, truncated, info


DartboardEnv = BallisticDartEnv
