"""
================================================================================
MODUL: SIFIR-GECIKMELI KAMERA IS PARCACIGI (TURRET FCS SARICISI)
================================================================================
`turret_core.camera_thread.CameraThread` sinifini `turret_fcs.config.CONFIG`
optik varsayilanlarina (genislik, yukseklik, FPS) baglar.
================================================================================
"""

from turret_core.camera_thread import CameraThread as _BaseCameraThread

from .config import CONFIG


class CameraThread(_BaseCameraThread):
    """turret_fcs config varsayilanlariyla sifir-gecikmeli kamera thread'i."""

    def __init__(
        self,
        src=None,
        width=CONFIG.optics.default_width,
        height=CONFIG.optics.default_height,
        fps=CONFIG.optics.default_fps,
    ):
        super().__init__(src=src, width=width, height=height, fps=fps)
