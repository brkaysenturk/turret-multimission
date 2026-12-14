"""
================================================================================
DART CHALLENGE: 2. ASAMA - SAF RL BALISTIK CIKARIM MOTORU (ZERO RK4 / ZERO ILC)
================================================================================
Bu modul calisma zamaninda HICBIR RK4 yorunge integrasyonu ve HICBIR analitik
ILC formulu calistirmaz. ToF LiDAR menziline, dikey kot farkina ve onceki atis
geri bildirimlerine (2B darbe hatasi ve son eylem) bakarak:
  - Atis egim acisi (tilt_offset_deg)
  - Volan cikis hizi (speed_mps)
  - Ruzgar/sapma pan trimi (pan_trim_deg)
degerlerini dogrudan egitilmis Saf RL NumPy MLP (dart_ballistic_policy.npz)
uzerinden mikrosaniye mertebesinde uretir.

Ayrica CAD v10 3B namlu geometrisi (compute_dart_3d_geometry) ve 3B CCD
tahta carpisma kontrolu (check_dartboard_ccd_3d) fonksiyonlarini saglar.
================================================================================
"""

import math
from pathlib import Path
from typing import NamedTuple, Optional, Tuple
import numpy as np

from turret_dart.config import CONFIG


class LaunchParameters(NamedTuple):
    tilt_offset_deg: float
    speed_mps: float
    pan_trim_deg: float = 0.0


def compute_dart_3d_geometry(
    dist_m: float,
    cam_tilt_deg: float,
    err_tilt_deg: float = 0.0,
    target_tilt_hint_deg: float = 2.0,
) -> Tuple[float, float]:
    """
    CAD v10 3B sensor fuzyonu ile namlu ucu balistik menzili (d_flight) ve
    namludan tahta hedef noktasina dikey kot farkini (delta_z_m) hesaplar.
    """
    safe_dist = float(dist_m) if math.isfinite(float(dist_m)) else float(CONFIG.board.nominal_distance_m)
    safe_cam_tilt = float(cam_tilt_deg) if math.isfinite(float(cam_tilt_deg)) else 0.0
    safe_err_tilt = float(err_tilt_deg) if math.isfinite(float(err_tilt_deg)) else 0.0
    safe_hint = float(target_tilt_hint_deg) if math.isfinite(float(target_tilt_hint_deg)) else 2.0

    cam_tilt_rad = math.radians(safe_cam_tilt)
    los_tilt_rad = math.radians(safe_cam_tilt + safe_err_tilt)
    y_cam = 0.055 * math.cos(cam_tilt_rad) + 0.0314 * math.sin(cam_tilt_rad)
    z_cam_rel_pivot = 0.055 * math.sin(cam_tilt_rad) - 0.0314 * math.cos(cam_tilt_rad)
    r_from_cam = max(0.30, safe_dist - CONFIG.board.board_surface_offset_m)
    y_board = y_cam + r_from_cam * math.cos(los_tilt_rad)
    z_tgt_rel_pivot = z_cam_rel_pivot + r_from_cam * math.sin(los_tilt_rad)
    th_est = math.radians(safe_hint)
    r_muzzle = 0.075 * math.cos(th_est) - 0.0256 * math.sin(th_est)
    z_muzzle_rel_pivot = 0.075 * math.sin(th_est) + 0.0256 * math.cos(th_est)
    d_flight = max(0.50, y_board - r_muzzle)
    delta_z_m = z_tgt_rel_pivot - z_muzzle_rel_pivot
    return float(d_flight), float(delta_z_m)


def check_dartboard_ccd_3d(
    prev_pos,
    curr_pos,
    board_pos,
    board_rot=None,
    board_face_local_y: float = -0.012,
    dart_half_length_m: float = 0.036,
    capture_margin_m: Optional[float] = None,
    board_radius_m: float = CONFIG.board.board_radius_m,
    velocity_world=None,
    substeps: int = 20,
) -> Tuple[bool, float, float]:
    """
    Tahta yerel ekseninde dart ucunun on yuzeye (board_face_local_y - dart_half_length_m)
    temas duzlemini analitik lineer enterpolasyonla kesen 3B CCD + dar ODE sekme sigortasi.
    """
    _ = (capture_margin_m, substeps)  # Geriye donuk imza uyumlulugu
    board_vec = np.asarray(board_pos, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64) if board_rot is None else np.asarray(board_rot, dtype=np.float64).reshape(3, 3)
    prev_local = rot.T @ (np.asarray(prev_pos, dtype=np.float64) - board_vec)
    curr_local = rot.T @ (np.asarray(curr_pos, dtype=np.float64) - board_vec)
    impact_center_y = float(board_face_local_y) - float(dart_half_length_m)

    # 1. Analitik temas duzlemi gecisi: dart merkezi tam temas noktasini one dogru gectiyse
    if float(prev_local[1]) < impact_center_y <= float(curr_local[1]):
        denom = float(curr_local[1] - prev_local[1])
        alpha = (impact_center_y - float(prev_local[1])) / denom if abs(denom) > 1e-9 else 1.0
        alpha = max(0.0, min(1.0, alpha))
        hit_loc = prev_local + alpha * (curr_local - prev_local)
        r_hit = math.hypot(float(hit_loc[0]), float(hit_loc[2]))
        if r_hit <= float(board_radius_m):
            return True, float(hit_loc[0]), float(hit_loc[2])

    # 2. Dar ODE sekme/durma sigortasi: dart gercek temas bolgesinde durduysa veya sektiyse
    if velocity_world is not None and len(velocity_world) >= 3:
        vel_local = rot.T @ np.asarray(velocity_world[:3], dtype=np.float64)
        r_curr = math.hypot(float(curr_local[0]), float(curr_local[2]))
        if (
            (impact_center_y - 0.018) <= float(curr_local[1]) <= 0.020
            and float(prev_local[1]) <= float(curr_local[1]) + 0.03
            and r_curr <= float(board_radius_m)
            and float(vel_local[1]) <= 0.8
        ):
            return True, float(curr_local[0]), float(curr_local[2])

    return False, float(curr_local[0]), float(curr_local[2])


class RLBallistics:
    """2. Asama: Calisma zamaninda sifir RK4 ve sifir analitik ILC kullanan 8-D Saf RL balistik motoru."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        model_name: str = "dart_ballistic_policy.npz",
        mode: Optional[str] = None,
    ):
        self.mode = mode  # Geriye donuk uyumluluk argumani (no-op)
        base_dir = Path(models_dir) if models_dir is not None else (Path(__file__).resolve().parent / "rl" / "models")
        self.models_dir = base_dir
        self.model_name = str(model_name)
        model_path = base_dir / self.model_name

        if not model_path.exists():
            raise FileNotFoundError(f"Dart balistik politika dosyasi bulunamadi: {model_path}")

        try:
            with np.load(str(model_path), allow_pickle=False) as data:
                required = ("w1", "b1", "w2", "b2", "w3", "b3")
                for key in required:
                    if key not in data:
                        raise ValueError(f"Eksik agirlik anahtari '{key}': {model_path}")

                self._w1 = np.asarray(data["w1"], dtype=np.float32)
                self._b1 = np.asarray(data["b1"], dtype=np.float32)
                self._w2 = np.asarray(data["w2"], dtype=np.float32)
                self._b2 = np.asarray(data["b2"], dtype=np.float32)
                self._w3 = np.asarray(data["w3"], dtype=np.float32)
                self._b3 = np.asarray(data["b3"], dtype=np.float32)

                obs_dim_arr = (
                    np.asarray(data["obs_dim"], dtype=np.int32).reshape(-1)
                    if "obs_dim" in data
                    else np.array([self._w1.shape[1]], dtype=np.int32)
                )
                act_dim_arr = (
                    np.asarray(data["act_dim"], dtype=np.int32).reshape(-1)
                    if "act_dim" in data
                    else np.array([self._w3.shape[0]], dtype=np.int32)
                )
                if int(obs_dim_arr[0]) != 8 or int(act_dim_arr[0]) != 3:
                    raise ValueError(f"Beklenen boyut (8, 3), alinan: ({obs_dim_arr[0]}, {act_dim_arr[0]})")

                if (
                    self._w1.ndim != 2
                    or self._w2.ndim != 2
                    or self._w3.ndim != 2
                    or self._w1.shape[1] != 8
                    or self._w1.shape[0] != self._b1.shape[0]
                    or self._w2.shape[1] != self._w1.shape[0]
                    or self._w2.shape[0] != self._b2.shape[0]
                    or self._w3.shape[1] != self._w2.shape[0]
                    or self._w3.shape[0] != 3
                    or self._b3.shape[0] != 3
                ):
                    raise ValueError(f"Gecersiz MLP katman boyutlari: {model_path}")

                if (
                    not np.all(np.isfinite(self._w1))
                    or not np.all(np.isfinite(self._b1))
                    or not np.all(np.isfinite(self._w2))
                    or not np.all(np.isfinite(self._b2))
                    or not np.all(np.isfinite(self._w3))
                    or not np.all(np.isfinite(self._b3))
                ):
                    raise ValueError(f"Agirlik matrislerinde sonlu olmayan (NaN/Inf) deger: {model_path}")

                self.tilt_min = float(data["tilt_min_deg"]) if "tilt_min_deg" in data else float(CONFIG.rl.tilt_offset_min_deg)
                self.tilt_max = float(data["tilt_max_deg"]) if "tilt_max_deg" in data else float(CONFIG.rl.tilt_offset_max_deg)
                self.speed_min = float(data["speed_min_mps"]) if "speed_min_mps" in data else float(CONFIG.rl.speed_min_mps)
                self.speed_max = float(data["speed_max_mps"]) if "speed_max_mps" in data else float(CONFIG.rl.speed_max_mps)
                pan_max = float(data["pan_trim_max_deg"]) if "pan_trim_max_deg" in data else float(CONFIG.rl.pan_trim_max_deg)
                self.pan_trim_min = -abs(pan_max)
                self.pan_trim_max = abs(pan_max)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Dart balistik .npz dosyasi yuklenemedi: {model_path}") from exc

        self.default_parallax_margin_deg = float(CONFIG.ballistics.parallax_pitch_margin_deg)

        # 4-atislik episodik durum bellegi
        self.shot_idx: int = 0
        self.prev_err_x_m: float = 0.0
        self.prev_err_z_m: float = 0.0
        self.prev_action: np.ndarray = np.zeros(3, dtype=np.float32)

        self._last_action: np.ndarray = np.zeros(3, dtype=np.float32)
        self._last_delta_z_m: float = 0.0
        self._last_tilt_offset_deg: float = 0.0
        self._last_speed_mps: float = float(CONFIG.ballistics.default_speed_mps)
        self._last_pan_trim_deg: float = 0.0
        self._shot0_tilt_offset_deg: Optional[float] = None

    @property
    def feedback_tilt_trim_deg(self) -> float:
        """Atis 0'a gore sinir aginin urettigi dikey egim farki (telemetri/HUD uyumlulugu)."""
        if self.shot_idx == 0 or self._shot0_tilt_offset_deg is None:
            return 0.0
        return float(self._last_tilt_offset_deg - self._shot0_tilt_offset_deg)

    @property
    def feedback_pan_trim_deg(self) -> float:
        """Sinir aginin urettigi guncel pan trim acisi (telemetri/HUD uyumlulugu)."""
        if self.shot_idx == 0:
            return 0.0
        return float(self._last_pan_trim_deg)

    def reset_feedback(self) -> None:
        """4-atislik episodik hata ve eylem gecmisini temizler."""
        self.shot_idx = 0
        self.prev_err_x_m = 0.0
        self.prev_err_z_m = 0.0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self._last_action = np.zeros(3, dtype=np.float32)
        self._last_tilt_offset_deg = 0.0
        self._last_speed_mps = float(CONFIG.ballistics.default_speed_mps)
        self._last_pan_trim_deg = 0.0
        self._shot0_tilt_offset_deg = None

    def reset_wind_feedback(self) -> None:
        """Yatay hata ve onceki pan eylemini sifirlar (dikey gecmisi korur)."""
        self.prev_err_x_m = 0.0
        self.prev_action[2] = 0.0
        self._last_action[2] = 0.0
        self._last_pan_trim_deg = 0.0

    @staticmethod
    def _safe_dist(dist_m: float) -> float:
        try:
            d = float(dist_m)
        except (TypeError, ValueError):
            return float(CONFIG.board.nominal_distance_m)
        if not math.isfinite(d):
            return float(CONFIG.board.nominal_distance_m)
        return max(0.30, d)

    @staticmethod
    def _safe_finite(value: float, default: float = 0.0) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return float(default)
        return v if math.isfinite(v) else float(default)

    def _build_obs(self, dist_m: float, delta_z_m: float) -> np.ndarray:
        safe_dist = self._safe_dist(dist_m)
        safe_dz = self._safe_finite(delta_z_m, 0.0)
        norm_dist = float(np.clip((safe_dist - 2.0) / 1.05, -1.0, 1.0))
        norm_delta_z = float(np.clip(safe_dz / 0.45, -1.0, 1.0))
        norm_shot_idx = float(np.clip((float(self.shot_idx) / 3.0) * 2.0 - 1.0, -1.0, 1.0))
        if self.shot_idx > 0:
            prev_err_x = self._safe_finite(self.prev_err_x_m, 0.0)
            prev_err_z = self._safe_finite(self.prev_err_z_m, 0.0)
            prev_err_x_norm = float(np.clip(prev_err_x / 0.25, -1.0, 1.0))
            prev_err_z_norm = float(np.clip(prev_err_z / 0.25, -1.0, 1.0))
            prev_act_tilt = float(np.clip(self._safe_finite(self.prev_action[0], 0.0), -1.0, 1.0))
            prev_act_speed = float(np.clip(self._safe_finite(self.prev_action[1], 0.0), -1.0, 1.0))
            prev_act_pan = float(np.clip(self._safe_finite(self.prev_action[2], 0.0), -1.0, 1.0))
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

    def _infer(self, dist_m: float, delta_z_m: float) -> Tuple[np.ndarray, float, float, float]:
        obs = self._build_obs(dist_m, delta_z_m)
        h1 = np.tanh(self._w1 @ obs + self._b1)
        h2 = np.tanh(self._w2 @ h1 + self._b2)
        raw_act = self._w3 @ h2 + self._b3
        if not np.all(np.isfinite(raw_act)):
            raw_act = np.where(np.isfinite(raw_act), raw_act, 0.0)
        act = np.clip(raw_act, -1.0, 1.0).astype(np.float32)

        tilt_deg = float(
            np.clip(
                self.tilt_min + 0.5 * (float(act[0]) + 1.0) * (self.tilt_max - self.tilt_min),
                self.tilt_min,
                self.tilt_max,
            )
        )
        speed_mps = float(
            np.clip(
                self.speed_min + 0.5 * (float(act[1]) + 1.0) * (self.speed_max - self.speed_min),
                self.speed_min,
                self.speed_max,
            )
        )
        pan_trim_deg = float(
            np.clip(
                self.pan_trim_min + 0.5 * (float(act[2]) + 1.0) * (self.pan_trim_max - self.pan_trim_min),
                self.pan_trim_min,
                self.pan_trim_max,
            )
        )
        return act, tilt_deg, speed_mps, pan_trim_deg

    def compute_pan_trim_deg(
        self,
        dist_m: float,
        speed_mps: float = CONFIG.ballistics.default_speed_mps,
        external_wind_mps: float = 0.0,
    ) -> float:
        """
        Saf kor 8-D RL politikasinin 2B atis geri bildiriminden ogrendigi pan trim
        acisini dondurur. external_wind_mps yalnizca cagri imzasi uyumlulugu icin
        korunur ve sinir agina verilmez.
        """
        _ = (speed_mps, external_wind_mps)
        safe_dist = self._safe_dist(dist_m)
        safe_dz = self._safe_finite(self._last_delta_z_m, 0.0)
        _, _, _, pan_trim_deg = self._infer(safe_dist, safe_dz)
        self._last_pan_trim_deg = pan_trim_deg
        return float(pan_trim_deg)

    def record_shot_feedback(
        self,
        vertical_err_m: float,
        dist_m: float,
        gain: float = 0.60,
        horizontal_err_m: float = 0.0,
        pan_gain: float = 0.75,
        speed_mps: Optional[float] = None,
        external_wind_mps: float = 0.0,
    ) -> None:
        """
        Onceki atisin 2B darbe hatasini ve uygulanan normalize eylemi episode
        bellegine kaydeder ve atis sayacini ilerletir. Sonlu olmayan (NaN/Inf)
        olcumler bellegi zehirlemeden guvenle yok sayilir.
        """
        _ = (gain, pan_gain, speed_mps, external_wind_mps)
        try:
            v_err = float(vertical_err_m)
            h_err = float(horizontal_err_m)
            d_val = float(dist_m)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(v_err) and math.isfinite(h_err) and math.isfinite(d_val)):
            return
        self.prev_err_x_m = h_err
        self.prev_err_z_m = v_err
        last_act = self._last_action.copy()
        if not np.all(np.isfinite(last_act)):
            last_act = np.where(np.isfinite(last_act), last_act, 0.0).astype(np.float32)
        self.prev_action = last_act
        self.shot_idx = min(3, self.shot_idx + 1)

    def compute_launch_parameters(self, dist_m: float, delta_z_m: float = 0.0) -> LaunchParameters:
        """Menzile, kot farkina ve episode gecmisine gore 8-D NumPy MLP ile atis parametrelerini uretir."""
        safe_dist = self._safe_dist(dist_m)
        safe_dz = self._safe_finite(delta_z_m, 0.0)
        act, tilt_deg, speed_mps, pan_trim_deg = self._infer(safe_dist, safe_dz)

        self._last_delta_z_m = safe_dz
        self._last_action = act
        self._last_tilt_offset_deg = tilt_deg
        self._last_speed_mps = speed_mps
        self._last_pan_trim_deg = pan_trim_deg
        if self.shot_idx == 0 or self._shot0_tilt_offset_deg is None:
            self._shot0_tilt_offset_deg = tilt_deg

        return LaunchParameters(tilt_deg, speed_mps, pan_trim_deg)

    def compute_super_elevation(
        self,
        tilt_offset_deg: float,
        parallax_margin_deg: Optional[float] = None,
    ) -> float:
        """Hesaplanan mutlak atis egim acisini mekanik sinirlarla dondurur."""
        fallback_tilt = float(np.clip(0.0, self.tilt_min, self.tilt_max))
        safe_tilt = self._safe_finite(tilt_offset_deg, fallback_tilt)
        raw_margin = self.default_parallax_margin_deg if parallax_margin_deg is None else parallax_margin_deg
        safe_margin = self._safe_finite(raw_margin, 0.0)
        return float(np.clip(safe_tilt + safe_margin, self.tilt_min, self.tilt_max))
