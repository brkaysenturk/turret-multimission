"""
================================================================================
MODUL: YAPISAL ARAYUZ SOZLESMELERI (STRUCTURAL PROTOCOLS)
================================================================================
Kamera, nesne tespit, RL/balistik takipci ve STM32 haberlesme suruculeri icin
calisma zamaninda denetlenebilir (`@runtime_checkable`) `typing.Protocol`
arayuzlerini tanimlar.
================================================================================
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


@runtime_checkable
class CameraProtocol(Protocol):
    """Sifir-gecikmeli kamera thread arayuzu."""

    cam_name: str

    def isOpened(self) -> bool: ...

    def read(
        self,
        timeout: float = 0.35,
        wait_for_new: bool = False,
        return_id: bool = False,
    ) -> Any: ...

    def release(self) -> None: ...

    def stop(self) -> None: ...


@runtime_checkable
class DetectorProtocol(Protocol):
    """Goreve ozel goruntu tespit arayuzu (CupDetector / DartDetector)."""

    def detect(self, frame: np.ndarray, tilt_deg: float = 0.0) -> Any: ...

    def reset(self) -> None: ...


@runtime_checkable
class TrackerProtocol(Protocol):
    """Statik takipci arayuzu (turret_basket / turret_dart RLTracker)."""

    def compute(
        self,
        cx: float,
        cy: float,
        center_x: float,
        center_y: float,
        screen_w: int,
        screen_h: int,
        distance_m: Optional[float] = None,
        dt: float = 0.033,
    ) -> tuple[float, float, bool]: ...

    def reset(self) -> None: ...

    def on_target_lost(self) -> None: ...


@runtime_checkable
class CommProtocol(Protocol):
    """Birlesik STM32 ikili seri haberlesme arayuzu."""

    port: Optional[str]

    @property
    def is_port_open(self) -> bool: ...

    @property
    def is_luna_online(self) -> bool: ...

    def get_luna_data(self) -> tuple[int, int]: ...

    def get_servo_angles(self) -> tuple[Optional[float], Optional[float]]: ...

    def send_command(
        self,
        delta_pan_deg: float,
        delta_tilt_deg: float,
        speed_pwm: float = 0.0,
        state: int = 0,
    ) -> bool: ...

    def send(
        self,
        pan_angle: float,
        tilt_angle: float,
        fcs_state: int,
        speed_pwm: int = 0,
    ) -> None: ...

    def close(self) -> None: ...


__all__ = [
    "CameraProtocol",
    "DetectorProtocol",
    "TrackerProtocol",
    "CommProtocol",
]
