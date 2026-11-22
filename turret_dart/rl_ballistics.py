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
        self.tilt_min = CONFIG.rl.tilt_offset_min_deg
        self.tilt_max = CONFIG.rl.tilt_offset_max_deg
        self.speed_min = CONFIG.rl.speed_min_mps
        self.speed_max = CONFIG.rl.speed_max_mps
        self.default_parallax_margin_deg = CONFIG.ballistics.parallax_pitch_margin_deg
        self.predict_fn = self._load_model()

        # 2B kapali cevrim atis-arasi kalibrasyon: mesafeden bagimsiz etkin yan ruzgar (m/s) + dikey trim
        self.effective_wind_mps = 0.0
        self.feedback_tilt_trim_deg = 0.0
        self.feedback_pan_trim_deg = 0.0

    def _load_model(self):
        """Hizli ve bagimsiz NumPy MLP Balistik Politika yukleyicisi."""
        model_npz = self.models_dir / self.model_name
        model_zip = self.models_dir / "dart_ballistic_policy.zip"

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
                if "tilt_min" in data:
                    self.tilt_min = float(data["tilt_min"])
                if "tilt_max" in data:
                    self.tilt_max = float(data["tilt_max"])
                if "speed_min" in data:
                    self.speed_min = float(data["speed_min"])
                if "speed_max" in data:
                    self.speed_max = float(data["speed_max"])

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
        """2B atis-arasi geri bildirim duzeltmelerini (tilt + etkin yan ruzgar trim) sifirlar."""
        self.effective_wind_mps = 0.0
        self.feedback_tilt_trim_deg = 0.0
        self.feedback_pan_trim_deg = 0.0

    def compute_pan_trim_deg(
        self,
        dist_m: float,
        speed_mps: float = CONFIG.ballistics.default_speed_mps,
        external_wind_mps: float = 0.0,
    ) -> float:
        """Etkin ogrenilen yan ruzgar ve telemetri ruzgarindan mesafeye olcekli pan trim acisi uretir."""
        safe_dist = max(0.50, float(dist_m))
        safe_v = max(1.0, float(speed_mps))
        k_side = 2.0 * max(1e-4, float(CONFIG.ballistics.drag_k))
        total_wind = float(self.effective_wind_mps) + float(external_wind_mps)
        dx_wind = 0.5 * k_side * total_wind * (safe_dist ** 2) / safe_v
        trim_deg = -math.degrees(math.atan2(dx_wind, safe_dist))
        return float(np.clip(trim_deg, -12.0, 12.0))

    def record_shot_feedback(
        self,
        vertical_err_m: float,
        dist_m: float,
        gain: float = 0.60,
        horizontal_err_m: float = 0.0,
        pan_gain: float = 0.75,
        speed_mps: Optional[float] = None,
    ):
        """
        Onceki atisin 2B sapmasina (vertical_err_m = vurulan_z - hedef_z,
        horizontal_err_m = vurulan_x - hedef_x) gore dikey aci trimi ve
        mesafeden bagimsiz etkin yan ruzgar (effective_wind_mps) kestirimini gunceller.
        """
        safe_dist = max(0.50, float(dist_m))
        safe_v = max(1.0, float(CONFIG.ballistics.default_speed_mps if speed_mps is None else speed_mps))
        err_tilt_deg = math.degrees(math.atan2(float(vertical_err_m), safe_dist))
        self.feedback_tilt_trim_deg = float(
            np.clip(self.feedback_tilt_trim_deg - gain * err_tilt_deg, -6.0, 6.0)
        )
        if abs(float(horizontal_err_m)) > 1e-5:
            k_side = 2.0 * max(1e-4, float(CONFIG.ballistics.drag_k))
            drift_per_mps = max(1e-4, 0.5 * k_side * (safe_dist ** 2) / safe_v)
            dv_wind = float(horizontal_err_m) / drift_per_mps
            self.effective_wind_mps = float(np.clip(self.effective_wind_mps + pan_gain * dv_wind, -10.0, 10.0))
            self.feedback_pan_trim_deg = self.compute_pan_trim_deg(safe_dist, safe_v)

    def compute_launch_parameters(self, dist_m: float, delta_z_m: float = 0.0) -> LaunchParameters:
        """Menzile ve hedef kot farkina gore atis egimini ve volan hizini hesaplar."""
        norm_dist = np.clip((dist_m - 2.05) / 1.05, -1.0, 1.0)
        norm_h = np.clip(delta_z_m / 0.45, -1.0, 1.0)
        obs = np.array([norm_dist, norm_h], dtype=np.float32)
        act = self.predict_fn(obs)

        tilt_center = 0.5 * (self.tilt_min + self.tilt_max)
        tilt_span = 0.5 * (self.tilt_max - self.tilt_min)
        speed_center = 0.5 * (self.speed_min + self.speed_max)
        speed_span = 0.5 * (self.speed_max - self.speed_min)

        raw_tilt = tilt_center + float(act[0]) * tilt_span + self.feedback_tilt_trim_deg
        target_tilt_offset = float(np.clip(raw_tilt, self.tilt_min, self.tilt_max))
        target_speed_mps = float(np.clip(speed_center + float(act[1]) * speed_span, self.speed_min, self.speed_max))
        return LaunchParameters(target_tilt_offset, target_speed_mps)

    def compute_super_elevation(
        self,
        tilt_offset_deg: float,
        parallax_margin_deg: Optional[float] = None,
    ) -> float:
        """Model 2'nin hesapladigi mutlak atis egim acisini mekanik sinirlarla dondurur."""
        margin = self.default_parallax_margin_deg if parallax_margin_deg is None else parallax_margin_deg
        return float(np.clip(tilt_offset_deg + margin, self.tilt_min, self.tilt_max))
