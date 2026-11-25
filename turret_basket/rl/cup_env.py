"""
================================================================================
BASKET CHALLENGE: 2. MODEL - FIZIK + REZIDUEL PPO BALISTIK ORTAMI (CUP ENV)
================================================================================
Bu ortam; taret bardaga kilitlendikten sonra (1. Model sayesinde), kupanin
yatay mesafesine ve dikey kot farkina gore:
  1. Karesel hava direncli (1.2 g sunger dart) RK4 taban cozucusu
     (solve_basket_baseline) ile fiziksel referans (base_tilt, base_speed) uretir.
  2. Gercek PPO RL ajani bu fizik tabaninin uzerine sinirli reziduel duzeltme
     (delta_tilt: +/- 2.0 deg, delta_speed: +/- 0.30 m/s) ogrenir.
  3. Gercek 2B agiz duzlemi gecisi (x_at_rim in [dist - r_in, dist + r_in])
     ile bardagin on ve arka yarisini tam fiziksel hassasiyetle denetler.
================================================================================
"""

import math
from typing import Any, Dict, Optional, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from turret_basket.config import CONFIG

RESIDUAL_TILT_SPAN_DEG: float = 2.0
RESIDUAL_SPEED_SPAN_MPS: float = 0.30


def solve_rk4_trajectory(
    dist_m: float,
    v0: float,
    theta_launch_rad: float,
    table_rel_y: float = -0.3287,   # Masa yuzeyi (0.710m - 1.0387m CAD v10 namlu)
    rim_rel_y: float = -0.2222,     # Bardak agzi kenari (0.8165m - 1.0387m CAD v10 namlu)
    cup_outer_r: float = CONFIG.cup.mouth_diameter_m / 2.0,       # 4.5 cm dis yaricap (SSOT)
    cup_inner_r: float = CONFIG.cup.inner_mouth_diameter_m / 2.0, # 4.3 cm ic agiz yaricapi (SSOT)
    g: float = CONFIG.ballistics.gravity,
    k_drag: float = CONFIG.ballistics.drag_k,
    dt: float = 0.001,
    max_time_s: float = 1.5,
) -> Tuple[float, float, float, float, float, bool, bool]:
    """
    1.2 g sunger dartin namludan (x=0, y=0) cikip karesel hava direnci
    (a_drag = -k_drag * |v| * v) altinda hedef yatay mesafesine (dist_m)
    ulasmasini 4. derece Runge-Kutta (RK4) ile simule eder.

    Donus: (final_y, t_flight, v_end, vy, apex_y, hit_table, hit_front_lip)
    """
    x = 0.0
    y = 0.0
    vx = v0 * math.cos(theta_launch_rad)
    vy = v0 * math.sin(theta_launch_rad)
    t = 0.0
    apex_y = 0.0
    hit_table = False
    hit_front_lip = False
    front_lip_x = dist_m - cup_outer_r

    while x < dist_m and t < max_time_s:
        prev_x = x
        prev_y = y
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
        if y > apex_y:
            apex_y = y

        # 1. Masa yuzeyi carpismasi (yalnizca kupanin bulundugu masa bolgesinde kontrol edilir)
        if x >= (dist_m - 0.35) and y <= table_rel_y:
            hit_table = True
            break

        # 2. Bardagin on ceper duvar engeli (dt-bagimsiz dogrusal gecis enterpolasyonu)
        if prev_x < front_lip_x <= x and (x - prev_x) > 1e-9:
            frac = (front_lip_x - prev_x) / (x - prev_x)
            y_at_lip = prev_y + frac * (y - prev_y)
            if y_at_lip < rim_rel_y:
                hit_front_lip = True
                break

    return y, t, math.hypot(vx, vy), vy, apex_y, hit_table, hit_front_lip


def simulate_cup_shot(
    dist_m: float,
    v0: float,
    theta_launch_rad: float,
    table_rel_y: float = -0.3287,
    rim_rel_y: float = -0.2222,
    cup_outer_r: float = CONFIG.cup.mouth_diameter_m / 2.0,
    cup_inner_r: float = CONFIG.cup.inner_mouth_diameter_m / 2.0,
    g: float = CONFIG.ballistics.gravity,
    k_drag: float = CONFIG.ballistics.drag_k,
    dt: float = 0.002,
    max_time_s: float = 1.5,
) -> Tuple[bool, float, Optional[float], float, bool, bool]:
    """
    Dartin bardak agzi duzleminden (y = rim_rel_y) inis halinde gectigi gercek
    yatay konumu (x_at_rim) karesel hava direncli RK4 ile hesaplar.

    Donus: (is_basket, horiz_miss_m, x_at_rim, vy_at_rim, hit_table, hit_front_lip)
    """
    x = 0.0
    y = 0.0
    vx = v0 * math.cos(theta_launch_rad)
    vy = v0 * math.sin(theta_launch_rad)
    t = 0.0
    hit_table = False
    hit_front_lip = False
    x_at_rim: Optional[float] = None
    vy_at_rim = vy
    front_lip_x = dist_m - cup_outer_r
    x_stop = dist_m + cup_outer_r + 0.15

    while t < max_time_s and x < x_stop:
        prev_x = x
        prev_y = y

        def deriv(s_vx: float, s_vy: float):
            spd = math.hypot(s_vx, s_vy)
            ax = -k_drag * spd * s_vx
            ay = -g - k_drag * spd * s_vy
            return s_vx, s_vy, ax, ay

        vx1, vy1, ax1, ay1 = deriv(vx, vy)
        vx2, vy2, ax2, ay2 = deriv(vx + 0.5 * dt * ax1, vy + 0.5 * dt * ay1)
        vx3, vy3, ax3, ay3 = deriv(vx + 0.5 * dt * ax2, vy + 0.5 * dt * ay2)
        vx4, vy4, ax4, ay4 = deriv(vx + dt * ax3, vy + dt * ay3)

        x += (dt / 6.0) * (vx1 + 2.0 * vx2 + 2.0 * vx3 + vx4)
        y += (dt / 6.0) * (vy1 + 2.0 * vy2 + 2.0 * vy3 + vy4)
        vx += (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vy += (dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
        t += dt

        if prev_x < front_lip_x <= x and (x - prev_x) > 1e-9:
            frac = (front_lip_x - prev_x) / (x - prev_x)
            y_at_lip = prev_y + frac * (y - prev_y)
            if y_at_lip < rim_rel_y:
                hit_front_lip = True
                break

        if prev_y >= rim_rel_y > y and vy < -0.30 and x_at_rim is None:
            frac = (rim_rel_y - prev_y) / (y - prev_y)
            x_at_rim = prev_x + frac * (x - prev_x)
            vy_at_rim = vy

        if x >= (dist_m - 0.35) and y <= table_rel_y:
            hit_table = True
            break

    if x_at_rim is not None:
        horiz_miss_m = abs(x_at_rim - dist_m)
    else:
        horiz_miss_m = abs(x - dist_m) + abs(y - rim_rel_y)

    is_basket = (
        (not hit_front_lip)
        and (x_at_rim is not None)
        and (vy_at_rim < -0.30)
        and (abs(x_at_rim - dist_m) <= cup_inner_r)
    )
    return is_basket, horiz_miss_m, x_at_rim, vy_at_rim, hit_table, hit_front_lip


def _solve_speed_for_tilt(
    safe_dist: float,
    delta_z_m: float,
    tilt_deg: float,
    k_drag: float,
    g: float,
) -> Tuple[float, float, bool, float]:
    """Verilen sabit atis acisi icin karesel RK4 uzerinden en uygun volan hizini ikili arama ile bulur."""
    theta_rad = math.radians(tilt_deg)
    target_x = safe_dist - 0.006  # Merkezden 6 mm onde: hem tam merkez hem x=dist'te agiz icinde

    v_low = float(CONFIG.rl.speed_min_mps)
    v_high = float(CONFIG.rl.speed_max_mps)
    for _ in range(18):
        v_mid = 0.5 * (v_low + v_high)
        _, _, x_rim, _, hit_table, hit_lip = simulate_cup_shot(
            dist_m=safe_dist,
            v0=v_mid,
            theta_launch_rad=theta_rad,
            table_rel_y=float(delta_z_m) - 0.50,
            rim_rel_y=float(delta_z_m),
            g=g,
            k_drag=k_drag,
            dt=0.004,
        )
        if hit_lip or hit_table or (x_rim is not None and x_rim < target_x):
            v_low = v_mid
        else:
            v_high = v_mid

    best_v = float(0.5 * (v_low + v_high))
    is_basket, miss_m, _, _, _, _ = simulate_cup_shot(
        dist_m=safe_dist,
        v0=best_v,
        theta_launch_rad=theta_rad,
        table_rel_y=float(delta_z_m) - 0.50,
        rim_rel_y=float(delta_z_m),
        g=g,
        k_drag=k_drag,
        dt=0.002,
    )
    return float(tilt_deg), best_v, is_basket, float(miss_m)


def solve_basket_baseline(
    dist_m: float,
    delta_z_m: float,
    k_drag: float = CONFIG.ballistics.drag_k,
    g: float = CONFIG.ballistics.gravity,
) -> Tuple[float, float]:
    """
    Karesel suruklemeli RK4 uzerinden bardagin on dudagini temiz asip
    agiz duzlemini tam merkez bolgesinde (dist_m - 0.006 m) kesen fiziksel
    taban (base_tilt_deg, base_speed_mps) ciftini ikili arama ile cozer.
    """
    safe_dist = max(0.40, float(dist_m))
    los_deg = math.degrees(math.atan2(float(delta_z_m), safe_dist))
    base_tilt_deg = float(
        np.clip(
            max(25.0 - (safe_dist - 1.2) * 1.2, los_deg + 19.0),
            max(20.0, CONFIG.rl.tilt_offset_min_deg),
            min(40.0, CONFIG.rl.tilt_offset_max_deg),
        )
    )
    best_tilt, best_v, ok, best_miss = _solve_speed_for_tilt(
        safe_dist, delta_z_m, base_tilt_deg, k_drag, g
    )
    if ok and best_miss <= 0.025:
        return best_tilt, best_v

    # Ekstrem kot/menzil fallback: aci adaylarini dene (normal bolgeye dokunmaz)
    best_cand = (ok, -best_miss, best_tilt, best_v)
    lo_t = float(CONFIG.rl.tilt_offset_min_deg)
    hi_t = float(CONFIG.rl.tilt_offset_max_deg)
    candidates = [
        min(hi_t, base_tilt_deg + 4.0),
        min(hi_t, base_tilt_deg + 8.0),
        hi_t,
        16.0,
        12.0,
        8.0,
    ]
    for cand_t in candidates:
        if lo_t <= cand_t <= hi_t and abs(cand_t - base_tilt_deg) > 0.5:
            t_c, v_c, ok_c, miss_c = _solve_speed_for_tilt(safe_dist, delta_z_m, cand_t, k_drag, g)
            score = (ok_c, -miss_c, t_c, v_c)
            if score > best_cand:
                best_cand = score
    return float(best_cand[2]), float(best_cand[3])


class BallisticBasketEnv(gym.Env):
    """
    2. Model: Karesel RK4 Fizik Tabani + Reziduel PPO RL Ortami.
    Tek adimlik karar ve balistik atis (Contextual Bandit / Episodic RL).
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

        # Reziduel Eylem Uzayi: 2 Boyut [-1.0, 1.0] -> [delta_tilt_norm, delta_speed_norm]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(CONFIG.rl.act_dim,),
            dtype=np.float32,
        )

        self.cup_distance_m = 2.0
        self.cup_height_offset_m = 0.0
        self.cup_mouth_radius_m = CONFIG.cup.mouth_diameter_m / 2.0

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        if self.domain_randomization:
            self.cup_distance_m = float(self.np_random.uniform(1.15, 2.85))
            self.cup_height_offset_m = float(self.np_random.uniform(-0.45, 0.45))
        else:
            self.cup_distance_m = 2.0
            self.cup_height_offset_m = 0.0

        obs = self._get_obs()
        return obs, {"distance_m": self.cup_distance_m}

    def _get_obs(self) -> np.ndarray:
        norm_dist = np.clip((self.cup_distance_m - 2.05) / 1.05, -1.0, 1.0)
        delta_z = -0.2222 + self.cup_height_offset_m
        norm_height = np.clip((delta_z - (-0.25)) / 0.60, -1.0, 1.0)
        return np.array([norm_dist, norm_height], dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)

        cur_table_y = -0.3287 + self.cup_height_offset_m
        cur_rim_y = -0.2222 + self.cup_height_offset_m

        # 1. Karesel RK4 fizik tabanindan nominal (tilt, speed) coz
        base_tilt_deg, base_speed_mps = solve_basket_baseline(
            dist_m=self.cup_distance_m,
            delta_z_m=cur_rim_y,
        )

        # 2. PPO reziduel duzeltmesini sinirli aralikta ekle
        tilt_offset_deg = float(
            np.clip(
                base_tilt_deg + float(act[0]) * RESIDUAL_TILT_SPAN_DEG,
                CONFIG.rl.tilt_offset_min_deg,
                CONFIG.rl.tilt_offset_max_deg,
            )
        )
        launch_speed = float(
            np.clip(
                base_speed_mps + float(act[1]) * RESIDUAL_SPEED_SPAN_MPS,
                CONFIG.rl.speed_min_mps,
                CONFIG.rl.speed_max_mps,
            )
        )

        # 3. Gercekci kapali alan donanim domain randomization (%2 surukleme + 0.035 m/s volan)
        v0 = launch_speed
        k_drag = float(CONFIG.ballistics.drag_k)
        if self.domain_randomization:
            v0 += float(self.np_random.normal(0.0, 0.035))
            k_drag *= float(np.clip(1.0 + self.np_random.normal(0.0, 0.02), 0.92, 1.08))

        is_basket, horiz_miss_m, _, vy_rim, hit_table, hit_front_lip = simulate_cup_shot(
            dist_m=self.cup_distance_m,
            v0=max(0.5, v0),
            theta_launch_rad=math.radians(tilt_offset_deg),
            table_rel_y=cur_table_y,
            rim_rel_y=cur_rim_y,
            k_drag=k_drag,
            dt=0.002,
        )

        # Simetrik unimodal odul + reziduel regularizasyonu
        residual_pen = float(2.0 * (act[0] ** 2 + act[1] ** 2))
        speed_penalty = float(CONFIG.rl.speed_penalty_weight * (launch_speed ** 2))
        proximity = 60.0 * math.exp(-0.5 * (horiz_miss_m / 0.040) ** 2) - 40.0 * horiz_miss_m

        if hit_table or hit_front_lip:
            reward = proximity - 20.0 - residual_pen
        elif is_basket:
            center_bonus = 30.0 * math.exp(-0.5 * (horiz_miss_m / 0.015) ** 2)
            steep_bonus = min(15.0, abs(vy_rim) * 5.0)
            reward = CONFIG.rl.basket_reward + center_bonus + steep_bonus - speed_penalty - residual_pen
        else:
            reward = proximity - 15.0 - speed_penalty - residual_pen

        info = {
            "basket": is_basket,
            "miss_dist_m": horiz_miss_m,
            "tilt_deg": tilt_offset_deg,
            "speed_mps": launch_speed,
            "base_tilt_deg": base_tilt_deg,
            "base_speed_mps": base_speed_mps,
            "distance_m": self.cup_distance_m,
            "descending": bool(vy_rim < -0.30),
            "hit_table": hit_table,
            "hit_front_lip": hit_front_lip,
        }

        return self._get_obs(), float(reward), True, False, info


# Geriye donuk isim uyumlulugu
CupBasketEnv = BallisticBasketEnv
