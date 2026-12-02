"""
================================================================================
MODUL: TURRET BASKET TELEMETRI KAYIT MOTORU (BASKET TELEMETRY)
================================================================================
`turret_core.telemetry.BufferedTelemetryBase` tabanini `BasketTelemetryRow`
semasina ve `logs/turret_basket/YYYY-MM-DD/` dizin kuralina baglar.
================================================================================
"""

from dataclasses import dataclass, fields

from turret_core.telemetry import BufferedTelemetryBase


@dataclass
class BasketTelemetryRow:
    """Turret Basket telemetri satiri veri yapisi."""

    frame_id: int = 0
    time_sec: float = 0.0
    dt: float = 0.0
    fps: float = 0.0
    cup_detected: int = 0
    confidence: float = 0.0
    distance_m: float = 0.0
    err_pan_deg: float = 0.0
    err_tilt_deg: float = 0.0
    is_locked: int = 0
    lock_ratio: float = 0.0
    firing: int = 0
    is_estop: int = 0
    speed_mps: float = 0.0
    tilt_offset_deg: float = 0.0
    lidar_valid: int = 0
    lidar_strength: int = 0

    def to_list(self):
        return [getattr(self, f.name) for f in fields(self)]


class BasketTelemetryLogger(BufferedTelemetryBase):
    """Tamponlu CSV + olay gunlugu kaydedici (logs/turret_basket/YYYY-MM-DD/)."""

    _MISSION_SUBDIR = "turret_basket"
    _ROW_CLASS = BasketTelemetryRow
    _DEFAULT_PREFIX = "basket_telemetry"

    def _build_row(self, fid: int, time_sec: float, status, dt: float, fps: float) -> BasketTelemetryRow:
        return BasketTelemetryRow(
            frame_id=fid,
            time_sec=time_sec,
            dt=round(float(dt), 4),
            fps=round(float(fps), 2),
            cup_detected=1 if status.cup_detected else 0,
            confidence=round(float(status.confidence), 4),
            distance_m=round(float(status.distance_m), 4),
            err_pan_deg=round(float(status.err_pan_deg), 3),
            err_tilt_deg=round(float(status.err_tilt_deg), 3),
            is_locked=1 if status.is_locked else 0,
            lock_ratio=round(float(status.lock_ratio), 3),
            firing=1 if status.firing else 0,
            is_estop=1 if status.is_estop else 0,
            speed_mps=round(float(status.speed_mps), 3),
            tilt_offset_deg=round(float(status.tilt_offset_deg), 3),
            lidar_valid=1 if status.lidar_valid else 0,
            lidar_strength=int(status.lidar_strength),
        )
