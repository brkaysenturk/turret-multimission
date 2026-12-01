"""
================================================================================
BASKET CHALLENGE: 2. MODEL - FIZIK + REZIDUEL PPO BALISTIK MOTORU
================================================================================
Yatay menzile ve dikey kot farkina gore:
  - Karesel hava direncli (1.2 g sunger dart) RK4 fiziksel taban cozumu
  - Egitilmis Stable-Baselines3 PPO reziduel duzeltme politikasi (.npz)
bilesimiyle bardağa yuksek isabetli atis egimini ve volan hizini hesaplar.
================================================================================
"""

import math
from pathlib import Path
from typing import NamedTuple, Optional, Tuple
import numpy as np

from turret_basket.config import CONFIG
from turret_basket.rl.cup_env import (
    RESIDUAL_SPEED_SPAN_MPS,
    RESIDUAL_TILT_SPAN_DEG,
    solve_basket_baseline,
)


def compute_basket_3d_geometry(
    dist_m: float,
    cam_tilt_deg: float,
    err_tilt_deg: float = 0.0,
    target_tilt_hint_deg: float = 23.5,
    mouth_rim_offset_m: float = 0.011,
) -> Tuple[float, float]:
    """
    CAD v10 tam 3B sensor fuzyonu ile namlu ucu balistik menzili (d_flight)
    ve namludan kupa agzina dikey kot farkini (delta_z_m) hesaplar.
    """
    cam_tilt_rad = math.radians(float(cam_tilt_deg))
    los_tilt_rad = math.radians(float(cam_tilt_deg) + float(err_tilt_deg))
    # Kamera lensinin tilt eksenine (pivot) gore konumu: (+0.055m ileri, -0.0314m asagi)
    y_cam = 0.055 * math.cos(cam_tilt_rad) + 0.0314 * math.sin(cam_tilt_rad)
    z_cam_rel_pivot = 0.055 * math.sin(cam_tilt_rad) - 0.0314 * math.cos(cam_tilt_rad)
    # dist_m = raw_lidar + 0.055m sensor on cikintisi + 0.045m kupa yaricapi
    r_from_cam = max(0.30, float(dist_m) - 0.055)
    y_cup = y_cam + r_from_cam * math.cos(los_tilt_rad)
    z_rim_rel_pivot = z_cam_rel_pivot + r_from_cam * math.sin(los_tilt_rad) + float(mouth_rim_offset_m)
    th_est = math.radians(float(target_tilt_hint_deg) if float(target_tilt_hint_deg) > 5.0 else 23.5)
    r_muzzle = 0.075 * math.cos(th_est) - 0.0256 * math.sin(th_est)
    z_muzzle_rel_pivot = 0.075 * math.sin(th_est) + 0.0256 * math.cos(th_est)
    d_flight = max(0.50, y_cup - r_muzzle)
    delta_z_m = z_rim_rel_pivot - z_muzzle_rel_pivot
    return float(d_flight), float(delta_z_m)


def check_cup_ccd_3d(
    prev_pos,
    curr_pos,
    cup_pos,
    cup_inner_r_m: float,
    cup_height_m: float = 0.1065,
    substeps: int = 20,
    cup_rot=None,
    dart_radius_m: float = 0.006,
    require_descending: bool = True,
) -> Tuple[bool, float]:
    """
    Kupa yerel ekseninde 3B surekli carpisma tespiti (CCD):
    1. Kupa devrilmisse (rot[2,2] < 0.85) giris gecersizdir.
    2. Agiz duzlemi (z = cup_height_m) yalnizca yukaridan asagiya geciste ve
       dart yaricapi dusulmus efektif yaricap (cup_inner_r_m - dart_radius_m) icinde kabul edilir.
    3. Kupa ic hacminde (0.012 <= dz <= cup_height_m - 0.015) tirmanmayan hareketler yakalanir.
    """
    cup_vec = np.asarray(cup_pos, dtype=np.float64)
    prev_vec = np.asarray(prev_pos, dtype=np.float64)
    curr_vec = np.asarray(curr_pos, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64) if cup_rot is None else np.asarray(cup_rot, dtype=np.float64).reshape(3, 3)

    dist_to_cup = math.hypot(float(curr_vec[0] - cup_vec[0]), float(curr_vec[1] - cup_vec[1]))
    if float(rot[2, 2]) < 0.85:
        return False, float(dist_to_cup)

    prev_loc = rot.T @ (prev_vec - cup_vec)
    curr_loc = rot.T @ (curr_vec - cup_vec)

    is_inside_cup = False
    best_radial_off = float(dist_to_cup)
    eff_mouth_r = max(0.010, float(cup_inner_r_m) - float(dart_radius_m))

    # Yol A: Kupa agiz duzleminden (z = cup_height_m) yukaridan asagiya (inis halinde) gecis
    if float(prev_loc[2]) > float(cup_height_m) >= float(curr_loc[2]):
        denom = float(curr_loc[2] - prev_loc[2])
        alpha = (float(cup_height_m) - float(prev_loc[2])) / denom if abs(denom) > 1e-9 else 1.0
        alpha = max(0.0, min(1.0, alpha))
        cross = prev_loc + alpha * (curr_loc - prev_loc)
        r_cross = math.hypot(float(cross[0]), float(cross[1]))
        if r_cross <= eff_mouth_r:
            is_inside_cup = True
            if r_cross < best_radial_off:
                best_radial_off = r_cross

    # Yol B: Kupa agiz kenarinin belirgin bicimde altindaki ic hacimden gecis (yukari cikis reddedilir)
    not_ascending = (not require_descending) or (float(curr_loc[2]) <= float(prev_loc[2]) + 0.005)
    if not_ascending:
        z_top_cavity = float(cup_height_m) - 0.015
        for step_i in range(1, max(1, int(substeps)) + 1):
            alpha_s = step_i / float(substeps)
            loc_i = prev_loc + alpha_s * (curr_loc - prev_loc)
            r_i = math.hypot(float(loc_i[0]), float(loc_i[1]))
            dz_i = float(loc_i[2])
            if (r_i <= float(cup_inner_r_m)) and (0.012 <= dz_i <= z_top_cavity):
                is_inside_cup = True
                if r_i < best_radial_off:
                    best_radial_off = r_i

    return is_inside_cup, float(best_radial_off)


def is_dart_settled_in_cup(
    dart_pos,
    cup_pos,
    cup_inner_r_m: float,
    cup_height_m: float = 0.1065,
    cup_rot=None,
) -> Tuple[bool, float, float]:
    """Dartin yerlesme penceresi sonunda dik kupa icinde kaldigini dogrular."""
    cup_vec = np.asarray(cup_pos, dtype=np.float64)
    dart_vec = np.asarray(dart_pos, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64) if cup_rot is None else np.asarray(cup_rot, dtype=np.float64).reshape(3, 3)
    loc = rot.T @ (dart_vec - cup_vec)
    r_loc = math.hypot(float(loc[0]), float(loc[1]))
    dz_loc = float(loc[2])
    if float(rot[2, 2]) < 0.85:
        return False, float(r_loc), float(dz_loc)
    settled = (r_loc <= float(cup_inner_r_m)) and (0.008 <= dz_loc <= float(cup_height_m))
    return bool(settled), float(r_loc), float(dz_loc)


class LaunchParameters(NamedTuple):
    tilt_offset_deg: float
    speed_mps: float


class RLBallistics:
    """2. Model: Karesel RK4 + Reziduel PPO ile atis egimi ve volan hizi hesaplayicisi."""

    def __init__(self, models_dir: Optional[Path] = None, model_name: str = "cup_ballistic_policy.npz"):
        if models_dir is None:
            models_dir = Path(__file__).resolve().parent / "rl" / "models"
        self.models_dir = Path(models_dir)
        self.model_name = model_name
        self.policy_type = "baseline_only"
        self.res_tilt_span = RESIDUAL_TILT_SPAN_DEG
        self.res_speed_span = RESIDUAL_SPEED_SPAN_MPS
        self.predict_fn = self._load_model()

        self.tilt_min = CONFIG.rl.tilt_offset_min_deg
        self.tilt_max = CONFIG.rl.tilt_offset_max_deg
        self.speed_min = CONFIG.rl.speed_min_mps
        self.speed_max = CONFIG.rl.speed_max_mps
        self.default_parallax_margin_deg = CONFIG.ballistics.parallax_pitch_margin_deg

    def _load_model(self):
        """Hizli ve bagimsiz NumPy MLP Balistik Politika yukleyicisi."""
        model_npz = self.models_dir / self.model_name
        model_zip = self.models_dir / "cup_ballistic_policy.zip"

        if model_npz.exists():
            try:
                data = np.load(str(model_npz), allow_pickle=False)
                w1, b1, w2, b2, w3, b3 = (
                    data["w1"],
                    data["b1"],
                    data["w2"],
                    data["b2"],
                    data["w3"],
                    data["b3"],
                )
                if "policy_type" in data and str(data["policy_type"]) == "residual_ppo":
                    self.policy_type = "residual_ppo"
                    if "res_tilt_span" in data:
                        self.res_tilt_span = float(data["res_tilt_span"])
                    if "res_speed_span" in data:
                        self.res_speed_span = float(data["res_speed_span"])
                else:
                    self.policy_type = "direct_mlp"

                def predict_npz(obs: np.ndarray) -> np.ndarray:
                    h1 = np.tanh(np.dot(w1, obs) + b1)
                    h2 = np.tanh(np.dot(w2, h1) + b2)
                    return np.clip(np.dot(w3, h2) + b3, -1.0, 1.0)

                return predict_npz
            except Exception:
                pass

        if model_zip.exists():
            try:
                from stable_baselines3 import PPO

                sb3_model = PPO.load(str(model_zip), device="cpu")
                self.policy_type = "residual_ppo"
                return lambda obs: sb3_model.predict(obs, deterministic=True)[0]
            except Exception:
                pass

        # Fallback: Saf karesel RK4 tabani (sifir reziduel)
        self.policy_type = "baseline_only"
        return lambda obs: np.zeros(2, dtype=np.float32)

    def compute_launch_parameters(self, dist_m: float, delta_z_m: float = -0.2222) -> LaunchParameters:
        """Yatay menzile (metre) ve dikey kot farkina (delta_z_m) gore atis acisi ve volan hizini hesaplar."""
        norm_dist = np.clip((dist_m - 2.05) / 1.05, -1.0, 1.0)
        norm_h = np.clip((delta_z_m - (-0.25)) / 0.60, -1.0, 1.0)
        obs = np.array([norm_dist, norm_h], dtype=np.float32)
        act = self.predict_fn(obs)

        if self.policy_type in ("residual_ppo", "baseline_only"):
            base_tilt, base_speed = solve_basket_baseline(dist_m=dist_m, delta_z_m=delta_z_m)
            target_tilt_offset = float(
                np.clip(base_tilt + float(act[0]) * self.res_tilt_span, self.tilt_min, self.tilt_max)
            )
            target_speed_mps = float(
                np.clip(base_speed + float(act[1]) * self.res_speed_span, self.speed_min, self.speed_max)
            )
            return LaunchParameters(target_tilt_offset, target_speed_mps)

        # Geriye donuk dogrudan MLP haritalamasi (orn. legacy / Webots ODE modeli)
        target_tilt_offset = float(np.clip(17.5 + float(act[0]) * 12.5, self.tilt_min, self.tilt_max))
        target_speed_mps = float(np.clip(7.0 + float(act[1]) * 5.0, self.speed_min, self.speed_max))
        return LaunchParameters(target_tilt_offset, target_speed_mps)

    def compute_super_elevation(
        self,
        tilt_offset_deg: float,
        parallax_margin_deg: Optional[float] = None,
    ) -> float:
        """Model 2'nin hesapladigi mutlak atis egim acisini mekanik sinirlarla dondurur."""
        margin = self.default_parallax_margin_deg if parallax_margin_deg is None else parallax_margin_deg
        return float(np.clip(tilt_offset_deg + margin, self.tilt_min, self.tilt_max))
