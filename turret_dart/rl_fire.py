"""
================================================================================
DART CHALLENGE: SAF NUMPY BAGIMSIZ 27-D RL ATESLEME CIKARIM MOTORU
================================================================================
PyTorch veya Stable-Baselines3 bagimliligi olmadan calisma zamaninda (gercek
donanim ve Webots) 27-D sifir-oracle gozlem vektoru uzerinden Klein-4 (`Z_2 x Z_2`)
degismez atesleme karari (`predict_fire`) ureten hafif yaprak moduldur.
================================================================================
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

from turret_fcs.rl_controller import make_axis_symmetry_masks


DEFAULT_DART_FIRE_POLICY_PATH = (
    Path(__file__).resolve().parent / "rl" / "models" / "dart_fire_policy.npz"
)
ACTOR_OBS_DIM = 27


def make_fire_27_symmetry_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """27-D gozlem icin Klein-4 (Z_2 x Z_2) ayna simetrisi maskeleri (21..26 cift/+1)."""
    m_p21, m_t21, m_pt21 = make_axis_symmetry_masks(21)
    ctx_ones = np.ones(6, dtype=np.float32)
    return (
        np.concatenate([m_p21, ctx_ones]).astype(np.float32),
        np.concatenate([m_t21, ctx_ones]).astype(np.float32),
        np.concatenate([m_pt21, ctx_ones]).astype(np.float32),
    )


def build_fire_27_obs(
    obs_21: np.ndarray,
    target_radius_m: float,
    dist_m: float,
    speed_mps: float,
    rel_speed: float,
    det_conf: float,
    shot_unc: float,
    elapsed_s: float,
) -> np.ndarray:
    """
    DartFireEnv, Webots ve gercek donanim cikarimi icin ortak SSOT 27-D gozlem uretici.
    Tum ek 6 ozellik calisma zamaninda sifir-oracle olarak dogrudan sensorlerden uretilir.
    """
    o21 = np.asarray(obs_21, dtype=np.float32).reshape(21)
    safe_dist = max(0.30, float(dist_m))
    safe_r = max(0.005, float(target_radius_m))
    safe_spd = max(4.0, float(speed_mps))

    tol_deg = math.degrees(math.atan2(safe_r, safe_dist))
    norm_tol = float(np.clip((tol_deg - 0.25) / (2.25 - 0.25), 0.0, 1.0) * 2.0 - 1.0)

    t_flight = float(np.clip(safe_dist / safe_spd, 0.08, 0.30))
    norm_t_flight = float(np.clip((t_flight - 0.08) / (0.30 - 0.08), 0.0, 1.0) * 2.0 - 1.0)

    norm_rel_speed = float(np.clip(float(rel_speed) / 1.5, 0.0, 1.0) * 2.0 - 1.0)
    norm_conf = float(np.clip((float(det_conf) - 0.25) / (1.0 - 0.25), 0.0, 1.0) * 2.0 - 1.0)
    norm_shot_unc = float(np.clip(float(shot_unc), 0.0, 1.0) * 2.0 - 1.0)
    norm_settle = float(np.clip(float(elapsed_s) / 1.50, 0.0, 1.0) * 2.0 - 1.0)

    ctx = np.array(
        [norm_tol, norm_t_flight, norm_rel_speed, norm_conf, norm_shot_unc, norm_settle],
        dtype=np.float32,
    )
    return np.concatenate([o21, ctx], dtype=np.float32)


def compute_shot_uncertainty(
    shot_idx: int,
    prev_err_x_m: float = 0.0,
    prev_err_z_m: float = 0.0,
) -> float:
    """Atis sirasi ve onceki post_frame darbe artigindan nedensel atis belirsizligi uretir."""
    if int(shot_idx) <= 0:
        return 1.0
    prev_err = math.hypot(float(prev_err_x_m), float(prev_err_z_m))
    return float(np.clip(0.15 + 0.70 * (prev_err / 0.12), 0.15, 0.90))


class StandaloneFirePolicy:
    """SB3/torch bagimsiz 27-D Klein-4 degismez NumPy atesleme cikarim sinifi."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_DART_FIRE_POLICY_PATH,
        threshold: Optional[float] = None,
    ):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Bagimsiz fire politikasi bulunamadi: {path}")
        with np.load(path, allow_pickle=False) as data:
            self.obs_dim = int(data["obs_dim"][0])
            self.w1 = data["w1"].astype(np.float32)
            self.b1 = data["b1"].astype(np.float32)
            self.w2 = data["w2"].astype(np.float32)
            self.b2 = data["b2"].astype(np.float32)
            self.w3 = data["w3"].astype(np.float32)
            self.b3 = data["b3"].astype(np.float32)
            saved_thr = float(data["fire_threshold"].item()) if "fire_threshold" in data else 0.5

        if self.obs_dim != ACTOR_OBS_DIM or self.w1.shape[1] != ACTOR_OBS_DIM or self.w3.shape[0] != 2:
            raise ValueError(
                f"Gecersiz dart_fire_policy boyutu: obs={self.obs_dim}, w1={self.w1.shape}, w3={self.w3.shape}"
            )
        for arr in (self.w1, self.b1, self.w2, self.b2, self.w3, self.b3):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"dart_fire_policy agirliklarinda sonlu olmayan deger: {path}")

        self.model_path = path
        self.threshold = saved_thr if threshold is None else float(threshold)
        self._m_p, self._m_t, self._m_pt = make_fire_27_symmetry_masks()

    def _forward_logits_single(self, x: np.ndarray) -> np.ndarray:
        h1 = np.tanh(x @ self.w1.T + self.b1)
        h2 = np.tanh(h1 @ self.w2.T + self.b2)
        return (h2 @ self.w3.T + self.b3).astype(np.float32)

    def predict_logits(self, obs_27: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_27, dtype=np.float32).reshape(self.obs_dim)
        l00 = self._forward_logits_single(x)
        l10 = self._forward_logits_single(x * self._m_p)
        l01 = self._forward_logits_single(x * self._m_t)
        l11 = self._forward_logits_single(x * self._m_pt)
        return (0.25 * (l00 + l10 + l01 + l11)).astype(np.float32)

    def predict_fire(self, obs_27: np.ndarray) -> tuple[bool, float]:
        logits = self.predict_logits(obs_27)
        diff = float(np.clip(float(logits[1] - logits[0]), -20.0, 20.0))
        fire_prob = 1.0 / (1.0 + math.exp(-diff))
        return bool(fire_prob >= self.threshold), float(fire_prob)
