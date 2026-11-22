"""
================================================================================
DART CHALLENGE: 2. MODEL - BALISTIK EGIM, HIZ & 2B RUZGAR TELAFISI MOTORU
================================================================================
ToF LiDAR menziline ve hedef kot farkina gore:
1. RL Balistik politikasi (dart_ballistic_policy.npz) ile duz/hizli atis icin
   mutlak egim acisi ve volan hizini hesaplar.
2. 2B Online Geri Besleme: Onceki atisin yatay (ruzgar/sapma) ve dikey sapmasini
   ogrenerek sonraki atislarda otomatik pan/tilt ince duzeltmesi (windage +
   elevation trim) uygular.
================================================================================
"""

import math
from pathlib import Path
from typing import NamedTuple, Optional
import numpy as np

from turret_dart.config import CONFIG


class LaunchParameters(NamedTuple):
    tilt_offset_deg: float
    speed_mps: float


class RLBallistics:
    """2. Model: Dart tahtasi mesafesine ve 2B ruzgar geri beslemesine gore balistik motor."""

    def __init__(self, models_dir: Optional[Path] = None, model_name: str = "dart_ballistic_policy.npz"):
        if models_dir is None:
            models_dir = Path(__file__).resolve().parent / "rl" / "models"
        self.models_dir = Path(models_dir)
        self.model_name = model_name
        self.predict_fn = self._load_model()

        self.tilt_min = CONFIG.rl.tilt_offset_min_deg
        self.tilt_max = CONFIG.rl.tilt_offset_max_deg
        self.speed_min = CONFIG.rl.speed_min_mps
        self.speed_max = CONFIG.rl.speed_max_mps
        self.default_parallax_margin_deg = CONFIG.ballistics.parallax_pitch_margin_deg

        # 2B kapali cevrim atis-arasi kalibrasyon (dikey + yatay ruzgar/sapma telafisi)
        self.feedback_tilt_trim_deg = 0.0
        self.feedback_pan_trim_deg = 0.0

    def _load_model(self):
        """Hizli ve bagimsiz NumPy MLP Balistik Politika yukleyicisi."""
        model_npz = self.models_dir / self.model_name
        model_zip = self.models_dir / "dart_ballistic_policy.zip"

        if model_npz.exists():
            try:
                data = np.load(str(model_npz))
                w1, b1, w2, b2, w3, b3 = (
                    data["w1"],
                    data["b1"],
                    data["w2"],
                    data["b2"],
                    data["w3"],
                    data["b3"],
                )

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
                return lambda obs: sb3_model.predict(obs, deterministic=True)[0]
            except Exception:
                pass

        # Fallback: Nominal duz atis yaklasimi
        return lambda obs: np.array([-0.55, 0.50], dtype=np.float32)

    def reset_feedback(self):
        """2B atis-arasi geri bildirim duzeltmelerini (tilt + yatay ruzgar trim) sifirlar."""
        self.feedback_tilt_trim_deg = 0.0
        self.feedback_pan_trim_deg = 0.0

    def record_shot_feedback(
        self,
        vertical_err_m: float,
        dist_m: float,
        gain: float = 0.60,
        horizontal_err_m: float = 0.0,
        pan_gain: float = 0.75,
    ):
        """
        Onceki atisin 2B sapmasina (vertical_err_m = vurulan_z - hedef_z,
        horizontal_err_m = vurulan_x - hedef_x) gore sonraki atis icin
        dikey aci ve yatay ruzgar (windage) ince duzeltmesi biriktirir.
        """
        safe_dist = max(0.50, float(dist_m))
        err_tilt_deg = math.degrees(math.atan2(float(vertical_err_m), safe_dist))
        self.feedback_tilt_trim_deg = float(
            np.clip(self.feedback_tilt_trim_deg - gain * err_tilt_deg, -6.0, 6.0)
        )
        if abs(float(horizontal_err_m)) > 1e-5:
            err_pan_deg = math.degrees(math.atan2(float(horizontal_err_m), safe_dist))
            self.feedback_pan_trim_deg = float(
                np.clip(self.feedback_pan_trim_deg - pan_gain * err_pan_deg, -12.0, 12.0)
            )

    def compute_launch_parameters(self, dist_m: float, delta_z_m: float = 0.0) -> LaunchParameters:
        """Menzile ve hedef kot farkina gore atis egimini ve volan hizini hesaplar."""
        norm_dist = np.clip((dist_m - 2.05) / 1.05, -1.0, 1.0)
        norm_h = np.clip(delta_z_m / 0.45, -1.0, 1.0)
        obs = np.array([norm_dist, norm_h], dtype=np.float32)
        act = self.predict_fn(obs)

        # Aci: [-5.0 .. +28.0] -> center 11.5, span 16.5
        # Hiz: [4.0 .. 12.0 m/s] -> center 8.0, span 4.0
        raw_tilt = 11.5 + act[0] * 16.5 + self.feedback_tilt_trim_deg
        target_tilt_offset = float(np.clip(raw_tilt, self.tilt_min, self.tilt_max))
        target_speed_mps = float(np.clip(8.0 + act[1] * 4.0, self.speed_min, self.speed_max))
        return LaunchParameters(target_tilt_offset, target_speed_mps)

    def compute_super_elevation(
        self,
        tilt_offset_deg: float,
        parallax_margin_deg: Optional[float] = None,
    ) -> float:
        """Model 2'nin hesapladigi mutlak atis egim acisini mekanik sinirlarla dondurur."""
        margin = self.default_parallax_margin_deg if parallax_margin_deg is None else parallax_margin_deg
        return float(np.clip(tilt_offset_deg + margin, self.tilt_min, self.tilt_max))
