"""
================================================================================
DART CHALLENGE: PROJE KONFIGURASYONU (CONFIG)
================================================================================
Bu modul, dart tahtasi (dartboard) uzerinde merkezi (bullseye) vurma ve
otomatik puan okuma gorevi icin tum donanim, kamera, hedef, balistik ve RL
parametrelerini icerir.
================================================================================
"""

from dataclasses import dataclass, field
from typing import List, Optional

from turret_core.paths import resolve_runtime_root

# Proje / calisma zamani koku
PROJECT_ROOT = resolve_runtime_root()


@dataclass(frozen=True)
class CameraConfig:
    """Kamera ve optik kalibrasyon parametreleri."""
    device_id: Optional[int] = None   # None ise C270 otomatik tespit edilir
    camera_name_substr: str = "C270"
    width: int = 1280
    height: int = 720
    fps: int = 30
    h_fov_deg: float = 48.8    # Logitech C270 yatay gorunur alan
    v_fov_deg: float = 28.6    # Logitech C270 16:9 dikey gorunur alan (kare piksel uyumu)

    def compute_fx(self, width: int) -> float:
        import math
        return float((width / 2.0) / math.tan(math.radians(self.h_fov_deg / 2.0)))

    def compute_fy(self, height: int) -> float:
        import math
        return float((height / 2.0) / math.tan(math.radians(self.v_fov_deg / 2.0)))

    @property
    def fx(self) -> float:
        return self.compute_fx(self.width)

    @property
    def fy(self) -> float:
        return self.compute_fy(self.height)


@dataclass(frozen=True)
class HardwareConfig:
    """STM32 ve servo mekanik parametreleri."""
    baudrate: int = 115200
    manual_port: Optional[str] = None

    # Donanimsal Aci Limitleri (Mekanik 0 - 180 derece)
    pan_min_deg: float = 15.0
    pan_max_deg: float = 165.0
    pan_center_deg: float = 90.0

    tilt_min_deg: float = 65.0
    tilt_max_deg: float = 135.0
    tilt_center_deg: float = 90.0

    # Adim limitleri (kare basina max servo hareketi)
    max_step_deg: float = 1.50   # 30 FPS'te 45 derece/saniye
    backlash_deg: float = 1.61   # MG996R disli boslugu (SSOT)

    # Yon Inversiyonu (turret_fcs / turret_basket ile %100 uyumlu)
    pan_invert: bool = True
    tilt_invert: bool = False


@dataclass(frozen=True)
class DartboardTargetConfig:
    """Dart tahtasi fiziksel boyutlari, halka yaricaplari ve tespit parametreleri."""
    yolo_model_path: str = str(PROJECT_ROOT / "weights" / "yolov8n.pt")
    target_classes: List[int] = field(default_factory=lambda: [32, 74])  # 32: sports ball, 74: clock (0=person yasakli)
    confidence_threshold: float = 0.25
    ema_alpha: float = 0.80      # Sabit tahta kutu titresimini onleyen EMA
    aim_center_ratio: float = 0.50  # Bullseye tahtanin tam dikey ortasindadir

    # Dart Tahtasi Fiziksel Boyutlari (metre - 38 cm Hsport cirt cirtli dart tahtasi)
    board_diameter_m: float = 0.380
    bullseye_radius_m: float = 0.015     # 50 puan ic bullseye (3.0 cm cap)
    outer_bull_radius_m: float = 0.032   # 25 puan dis bull (6.4 cm cap)
    triple_ring_radius_m: float = 0.090  # 20 puan ic/triple bolge
    double_ring_radius_m: float = 0.140  # 10 puan dis/double bolge
    board_radius_m: float = 0.190        # 5 puan dis tahta kenari (38 cm cap)
    target_distance_min_m: float = 1.0
    target_distance_max_m: float = 3.0

    # Lidar menzil kapilama ve kilit parametreleri
    lidar_range_min_m: float = 0.50
    lidar_range_max_m: float = 3.50
    board_surface_offset_m: float = 0.055  # TF-Luna sensorunun taret ekseninden on cikintisi
    nominal_distance_m: float = 1.65
    lock_threshold_frames: int = 15
    lock_tolerance_pan_deg: float = 1.10
    lock_tolerance_tilt_deg: float = 1.10


@dataclass(frozen=True)
class BallisticsConfig:
    """Cirt uclu sunger dart firlatma ve dinamik volan hizi parametreleri."""
    default_speed_mps: float = 8.5       # Duz ve kararli dart atisi icin nominal cikis hizi
    min_speed_mps: float = 4.0           # Dusuk PWM devri
    max_speed_mps: float = 12.0          # Tam devir (guclu firlatma: 12.0 m/s)
    projectile_mass_kg: float = 0.00125  # 1.25 gram cirt uclu sunger dart
    drag_coefficient: float = 0.60
    cross_area_m2: float = 1.131e-4      # 12 mm cap (pi * 0.006^2, 3 gorev SSOT)
    air_density: float = 1.225           # kg/m^3
    gravity: float = 9.80665
    wind_side_drag_k: float = 0.53       # 72x13mm sunger dart yanal yan-ruzgar karesel surukleme sabiti (1/m, SSOT)
    camera_to_muzzle_z_m: float = 0.0570 # CAD v10: Namlu ekseni kameranin 57 mm yukarisindadir
    firing_pulse_s: float = 0.080        # 80 ms solenoid itme darbesi
    spinup_time_s: float = 0.50          # 500 ms devirlenme ve atis acisina cikis
    settle_time_s: float = 0.25          # 250 ms mekanik oturma ve stabilizasyon
    recovery_time_s: float = 0.50        # 500 ms geri toplama
    parallax_pitch_margin_deg: float = 0.00  # Model 2 dogrudan mutlak atis acisini cozer

    @property
    def drag_k(self) -> float:
        """Karesel aerodinamik surukleme katsayisi k = (0.5 * rho * Cd * A) / m (1/m)."""
        m = max(1e-6, self.projectile_mass_kg)
        return float((0.5 * self.air_density * self.drag_coefficient * self.cross_area_m2) / m)


@dataclass(frozen=True)
class RLConfig:
    """2. Model: Dart Tahtasi Balistik Aci, Volan Hizi ve Pan Trim Ajan Sabitleri."""
    obs_dim: int = 8        # [norm_dist, norm_delta_z, norm_shot_idx, prev_err_x, prev_err_z, prev_act_tilt, prev_act_speed, prev_act_pan]
    act_dim: int = 3        # [tilt_offset_deg, flywheel_speed_mps, pan_trim_deg]

    # Atis Karar Limitleri: [1.05m .. 3.00m] mesafe ve [-0.42m .. +0.42m] kot farki
    tilt_offset_min_deg: float = -20.0   # Min atis acisi (donanim -25 deg alt siniriyla uyumlu)
    tilt_offset_max_deg: float = 28.0    # Max atis acisi
    speed_min_mps: float = 4.0           # Min dart hizi
    speed_max_mps: float = 12.0          # Max dart hizi
    pan_trim_min_deg: float = -12.0      # Min pan trim (sol)
    pan_trim_max_deg: float = 12.0       # Max pan trim (sag)

    bullseye_reward: float = 100.0
    speed_penalty_weight: float = 0.02


@dataclass(frozen=True)
class DartAppConfig:
    """Ana konfigurasyon paketi."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    board: DartboardTargetConfig = field(default_factory=DartboardTargetConfig)
    ballistics: BallisticsConfig = field(default_factory=BallisticsConfig)
    rl: RLConfig = field(default_factory=RLConfig)


CONFIG = DartAppConfig()
