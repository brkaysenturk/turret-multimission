"""
================================================================================
DART CHALLENGE: 2. ASAMA - DIREKT KARESEL RK4 BALISTIK & 2B RUZGAR TELAFISI
================================================================================
ToF LiDAR menziline ve hedef kot farkina gore:
1. Karesel hava direncli (1.25 g sunger dart) direkt RK4 + 20 adimli ikili arama
   cozucusu ile duz/hizli atis icin kesin egim acisi ve volan hizini hesaplar.
   (Webots 3B namlu ucu dogrulamasi icin kapali form 3B cozucu modu desteklenir.)
2. 2B Online Geri Besleme (ILC): Onceki atisin yatay (ruzgar/sapma) ve dikey
   sapmasini ogrenerek sonraki atislarda otomatik pan/tilt ince duzeltmesi
   (windage + elevation trim) uygular.
================================================================================
"""

import math
from pathlib import Path
from typing import NamedTuple, Optional, Tuple
import numpy as np

from turret_dart.config import CONFIG
from turret_dart.rl.dart_env import solve_rk4_dart_trajectory


class LaunchParameters(NamedTuple):
    tilt_offset_deg: float
    speed_mps: float


def solve_rk4_launch(
    dist_m: float,
    delta_z_m: float,
    tilt_min: float = CONFIG.rl.tilt_offset_min_deg,
    tilt_max: float = CONFIG.rl.tilt_offset_max_deg,
    speed_min: float = CONFIG.rl.speed_min_mps,
    speed_max: float = CONFIG.rl.speed_max_mps,
    nominal_speed_mps: float = 10.0,
    k_drag: Optional[float] = None,
    gravity: Optional[float] = None,
    dt_search: float = 0.002,
) -> Tuple[float, float]:
    """
    Karesel hava direncli RK4 yorunge integrasyonu uzerinde ikili arama (bisection)
    ile hedefi vuran atis acisi ve volan cikis hizini kesin olarak cozer.
    """
    eff_k_drag = float(CONFIG.ballistics.drag_k if k_drag is None else k_drag)
    eff_gravity = float(CONFIG.ballistics.gravity if gravity is None else gravity)
    nominal_v = float(np.clip(nominal_speed_mps, speed_min, speed_max))

    def eval_y(th_deg: float, v0: float) -> float:
        y, *_ = solve_rk4_dart_trajectory(
            dist_m=dist_m,
            v0=v0,
            theta_launch_rad=math.radians(th_deg),
            target_rel_y=delta_z_m,
            g=eff_gravity,
            k_drag=eff_k_drag,
            dt=dt_search,
        )
        return y

    th_low = float(tilt_min) + 0.5
    th_high = float(tilt_max) - 0.5
    if th_low > th_high:
        th_low, th_high = float(tilt_min), float(tilt_max)

    y_low = eval_y(th_low, nominal_v)
    y_high = eval_y(th_high, nominal_v)
    if y_low <= delta_z_m <= y_high:
        for _ in range(20):
            th_mid = 0.5 * (th_low + th_high)
            if eval_y(th_mid, nominal_v) < delta_z_m:
                th_low = th_mid
            else:
                th_high = th_mid
        return float(0.5 * (th_low + th_high)), nominal_v

    if delta_z_m > y_high:
        fixed_th = th_high
        v_low, v_high = nominal_v, float(speed_max)
    else:
        fixed_th = th_low
        v_low, v_high = float(speed_min), nominal_v

    for _ in range(20):
        v_mid = 0.5 * (v_low + v_high)
        if eval_y(fixed_th, v_mid) < delta_z_m:
            v_low = v_mid
        else:
            v_high = v_mid
    return float(fixed_th), float(0.5 * (v_low + v_high))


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
    cam_tilt_rad = math.radians(float(cam_tilt_deg))
    los_tilt_rad = math.radians(float(cam_tilt_deg) + float(err_tilt_deg))
    y_cam = 0.055 * math.cos(cam_tilt_rad) + 0.0314 * math.sin(cam_tilt_rad)
    z_cam_rel_pivot = 0.055 * math.sin(cam_tilt_rad) - 0.0314 * math.cos(cam_tilt_rad)
    r_from_cam = max(0.30, float(dist_m) - CONFIG.board.board_surface_offset_m)
    y_board = y_cam + r_from_cam * math.cos(los_tilt_rad)
    z_tgt_rel_pivot = z_cam_rel_pivot + r_from_cam * math.sin(los_tilt_rad)
    th_est = math.radians(float(target_tilt_hint_deg))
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


def _predict_crosswind_drift_m(wind_mps: float, dist_m: float, speed_mps: float) -> float:
    """
    Karesel yanal hava direnci (a_x = k_side * |w - vx| * (w - vx)) altinda
    beklenen yatay ruzgar sapmasini (metre) analitik olarak hesaplar.
    """
    safe_dist = max(0.30, float(dist_m))
    safe_v = max(1.0, float(speed_mps))
    w = float(wind_mps)
    w_abs = abs(w)
    if w_abs < 1e-6:
        return 0.0
    v_avg = max(1.0, safe_v * math.exp(-0.5 * CONFIG.ballistics.drag_k * safe_dist))
    t_f = safe_dist / v_avg
    k_side = max(1e-4, float(CONFIG.ballistics.wind_side_drag_k))
    dx = w_abs * t_f - math.log1p(k_side * w_abs * t_f) / k_side
    return float(math.copysign(dx, w))


def eval_webots_3d_z(dist_m: float, th_deg: float, v0: float) -> float:
    """Webots 3B namlu ucu (spawn_dart: +0.075m ileri, +0.0256m yukari) karesel RK4 dikey isabet Z hesabi."""
    th = math.radians(th_deg)
    cos_th = math.cos(th)
    sin_th = math.sin(th)
    r_spawn = 0.075 * cos_th - 0.0256 * sin_th
    sz_launch = 1.0131 + 0.075 * sin_th + 0.0256 * cos_th
    d_flight = max(0.30, dist_m - r_spawn)
    rel_y, _, _, _, _, hit_floor = solve_rk4_dart_trajectory(
        dist_m=d_flight,
        v0=v0,
        theta_launch_rad=th,
        target_rel_y=0.0,
        floor_rel_y=-sz_launch,
        g=CONFIG.ballistics.gravity,
        k_drag=CONFIG.ballistics.drag_k,
        dt=0.001,
    )
    if hit_floor:
        return -10.0
    return float(sz_launch + rel_y)


def solve_webots_3d_launch(
    dist_m: float,
    delta_z_m: float,
    tilt_min: float = -4.5,
    tilt_max: float = 27.0,
    speed_min: float = 4.0,
    speed_max: float = 12.0,
    nominal_speed_mps: float = 10.0,
) -> Tuple[float, float]:
    """Webots dijital ikizindeki 3B namlu ucu kinematigi icin kesin atis acisi ve hizini cozer."""
    target_z = 1.0451 + delta_z_m
    nominal_v = float(np.clip(nominal_speed_mps, speed_min, speed_max))

    th_low, th_high = float(tilt_min), float(tilt_max)
    z_low = eval_webots_3d_z(dist_m, th_low, nominal_v)
    z_high = eval_webots_3d_z(dist_m, th_high, nominal_v)
    if z_low <= target_z <= z_high:
        for _ in range(35):
            th_mid = 0.5 * (th_low + th_high)
            if eval_webots_3d_z(dist_m, th_mid, nominal_v) < target_z:
                th_low = th_mid
            else:
                th_high = th_mid
        return float(0.5 * (th_low + th_high)), nominal_v

    if target_z > z_high:
        fixed_th = th_high
        v_low, v_high = nominal_v, float(speed_max)
    else:
        fixed_th = th_low
        v_low, v_high = float(speed_min), nominal_v

    for _ in range(35):
        v_mid = 0.5 * (v_low + v_high)
        if eval_webots_3d_z(dist_m, fixed_th, v_mid) < target_z:
            v_low = v_mid
        else:
            v_high = v_mid
    return float(fixed_th), float(0.5 * (v_low + v_high))


class RLBallistics:
    """2. Asama: Direkt karesel RK4 cozucu ve 2B ruzgar geri beslemeli balistik motoru."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        model_name: str = "hardware_rk4",
        mode: Optional[str] = None,
    ):
        self.models_dir = Path(models_dir) if models_dir is not None else None
        self.model_name = model_name
        if mode is not None:
            resolved_mode = mode.lower().strip()
            self.mode = "webots" if resolved_mode == "webots" else "hardware"
        else:
            self.mode = "webots" if "webots" in str(model_name).lower() else "hardware"

        if self.mode == "webots":
            self.tilt_min = -5.0
            self.tilt_max = 28.0
        else:
            self.tilt_min = float(CONFIG.rl.tilt_offset_min_deg)
            self.tilt_max = float(CONFIG.rl.tilt_offset_max_deg)

        self.speed_min = float(CONFIG.rl.speed_min_mps)
        self.speed_max = float(CONFIG.rl.speed_max_mps)
        self.default_parallax_margin_deg = CONFIG.ballistics.parallax_pitch_margin_deg

        # 2B kapali cevrim atis-arasi kalibrasyon: mesafeden bagimsiz etkin yan ruzgar (m/s) + dikey trim
        self.effective_wind_mps = 0.0
        self.feedback_tilt_trim_deg = 0.0
        self.feedback_pan_trim_deg = 0.0

        # 1 mm kuantalama taban-cozum onbellegi (ILC trimi onbellekten sonra uygulanir)
        self._cache_key: Optional[Tuple[int, int]] = None
        self._cache_base: Optional[Tuple[float, float]] = None

    def reset_feedback(self):
        """2B atis-arasi geri bildirim duzeltmelerini (tilt + etkin yan ruzgar trim) sifirlar."""
        self.effective_wind_mps = 0.0
        self.feedback_tilt_trim_deg = 0.0
        self.feedback_pan_trim_deg = 0.0

    def reset_wind_feedback(self):
        """Dis ruzgar degistiginde ogrenilen yatay ruzgar trimini sifirlar (dikey trimi korur)."""
        self.effective_wind_mps = 0.0
        self.feedback_pan_trim_deg = 0.0

    def compute_pan_trim_deg(
        self,
        dist_m: float,
        speed_mps: float = CONFIG.ballistics.default_speed_mps,
        external_wind_mps: float = 0.0,
    ) -> float:
        """Etkin ogrenilen yan ruzgar ve telemetri ruzgarindan karesel yan-surukleme pan trim acisi uretir."""
        safe_dist = max(0.50, float(dist_m))
        safe_v = max(1.0, float(speed_mps))
        total_wind = float(self.effective_wind_mps) + float(external_wind_mps)
        dx_wind = _predict_crosswind_drift_m(total_wind, safe_dist, safe_v)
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
        external_wind_mps: float = 0.0,
    ):
        """
        Onceki atisin 2B sapmasina (vertical_err_m = vurulan_z - hedef_z,
        horizontal_err_m = vurulan_x - hedef_x) gore dikey aci trimi ve
        karesel yan-surukleme modelini tersleyerek etkin yan ruzgar kestirimini gunceller.
        """
        safe_dist = max(0.50, float(dist_m))
        safe_v = max(1.0, float(CONFIG.ballistics.default_speed_mps if speed_mps is None else speed_mps))
        err_tilt_deg = math.degrees(math.atan2(float(vertical_err_m), safe_dist))
        self.feedback_tilt_trim_deg = float(
            np.clip(self.feedback_tilt_trim_deg - gain * err_tilt_deg, -6.0, 6.0)
        )
        if abs(float(horizontal_err_m)) > 1e-5:
            cur_total = float(self.effective_wind_mps) + float(external_wind_mps)
            target_dx = _predict_crosswind_drift_m(cur_total, safe_dist, safe_v) + float(pan_gain) * float(horizontal_err_m)
            w_lo, w_hi = -10.0, 10.0
            for _ in range(18):
                w_mid = 0.5 * (w_lo + w_hi)
                if _predict_crosswind_drift_m(w_mid, safe_dist, safe_v) < target_dx:
                    w_lo = w_mid
                else:
                    w_hi = w_mid
            new_total = 0.5 * (w_lo + w_hi)
            self.effective_wind_mps = float(np.clip(new_total - float(external_wind_mps), -10.0, 10.0))
            self.feedback_pan_trim_deg = self.compute_pan_trim_deg(
                safe_dist, safe_v, external_wind_mps=external_wind_mps
            )

    def compute_launch_parameters(self, dist_m: float, delta_z_m: float = 0.0) -> LaunchParameters:
        """Menzile ve hedef kot farkina gore atis egimini ve volan hizini kesin fiziksel cozucuyle hesaplar."""
        safe_dist = max(0.30, float(dist_m))
        safe_dz = float(delta_z_m)
        cache_key = (round(safe_dist * 1000.0), round(safe_dz * 1000.0))

        if cache_key == self._cache_key and self._cache_base is not None:
            base_tilt, base_speed = self._cache_base
        else:
            if self.mode == "webots":
                base_tilt, base_speed = solve_webots_3d_launch(
                    dist_m=safe_dist,
                    delta_z_m=safe_dz,
                    tilt_min=-4.5,
                    tilt_max=27.0,
                    speed_min=self.speed_min,
                    speed_max=self.speed_max,
                )
            else:
                base_tilt, base_speed = solve_rk4_launch(
                    dist_m=safe_dist,
                    delta_z_m=safe_dz,
                    tilt_min=self.tilt_min,
                    tilt_max=self.tilt_max,
                    speed_min=self.speed_min,
                    speed_max=self.speed_max,
                )
            self._cache_key = cache_key
            self._cache_base = (base_tilt, base_speed)

        target_tilt_offset = float(np.clip(base_tilt + self.feedback_tilt_trim_deg, self.tilt_min, self.tilt_max))
        target_speed_mps = float(np.clip(base_speed, self.speed_min, self.speed_max))
        return LaunchParameters(target_tilt_offset, target_speed_mps)

    def compute_super_elevation(
        self,
        tilt_offset_deg: float,
        parallax_margin_deg: Optional[float] = None,
    ) -> float:
        """Hesaplanan mutlak atis egim acisini mekanik sinirlarla dondurur."""
        margin = self.default_parallax_margin_deg if parallax_margin_deg is None else parallax_margin_deg
        return float(np.clip(tilt_offset_deg + margin, self.tilt_min, self.tilt_max))


RK4Ballistics = RLBallistics
