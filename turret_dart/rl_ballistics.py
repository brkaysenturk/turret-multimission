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


def eval_webots_3d_z(dist_m: float, th_deg: float, v0: float) -> float:
    """Webots 3B namlu ucu (spawn_dart: +0.075m ileri, +0.0256m yukari) dikey isabet Z hesabi."""
    b = 0.05
    g = 9.81
    th = math.radians(th_deg)
    cos_th = math.cos(th)
    sin_th = math.sin(th)
    r_spawn = 0.075 * cos_th - 0.0256 * sin_th
    sz_launch = 1.0131 + 0.075 * sin_th + 0.0256 * cos_th
    d_flight = max(0.50, dist_m - r_spawn)
    vx0 = v0 * cos_th
    vz0 = v0 * sin_th
    arg = 1.0 - b * d_flight / max(1e-3, vx0)
    if arg <= 0.0:
        return -10.0
    t = -(1.0 / b) * math.log(arg)
    return sz_launch + ((vz0 + g / b) / b) * (1.0 - math.exp(-b * t)) - (g / b) * t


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
