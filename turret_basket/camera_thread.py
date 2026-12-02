"""
================================================================================
BASKET CHALLENGE: SIFIR GECIKMELI KAMERA SURUCUSU (CAMERA THREAD)
================================================================================
turret_fcs.camera_thread.CameraThread sinifini turret_basket.config.CONFIG
ayarlarina baglayarak MJPG FourCC, wait_for_new senkronizasyonu, MSMF/DirectShow
cift-backend C270 algilama ve monotonic zaman damgasi saglar.
================================================================================
"""

from turret_core.camera_thread import CameraThread as _BaseCameraThread

from .config import CONFIG


class CameraThread(_BaseCameraThread):
    """turret_basket config varsayilanlariyla sifir-gecikmeli kamera thread'i."""

    def __init__(self, src=None, width=None, height=None, fps=None):
        super().__init__(
            src=CONFIG.camera.device_id if src is None else src,
            width=CONFIG.camera.width if width is None else width,
            height=CONFIG.camera.height if height is None else height,
            fps=CONFIG.camera.fps if fps is None else fps,
        )

