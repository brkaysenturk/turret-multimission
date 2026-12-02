"""
================================================================================
MODUL: TURRET CORE - ORTAK ALTYAPI VE ARAYUZ SOZLESMESI PAKETI
================================================================================
Uc gorev paketi (turret_fcs, turret_basket, turret_dart) arasinda paylasilan
protokol sabitleri, seri haberlesme, kamera is parcacigi, agirlik/varlik yonetimi,
Webots ortam cozumleme, HUD ilkelleri, telemetri ve RL takip taban siniflarini
tek kaynakta (Single Source of Truth) toplar.
================================================================================
"""

from __future__ import annotations

import importlib

__version__ = "4.3"

_LAZY_IMPORTS = {
    "find_project_root": ".paths",
    "resolve_runtime_root": ".paths",
    "DEFAULT_TRACKER_POLICY_PATH": ".models",
    "CameraProtocol": ".protocols",
    "DetectorProtocol": ".protocols",
    "TrackerProtocol": ".protocols",
    "CommProtocol": ".protocols",
    "TurretCommunicator": ".comm",
    "ChallengeCommunicator": ".comm",
    "SharedCommHandle": ".comm",
    "CameraThread": ".camera_thread",
    "StaticRLTrackerBase": ".rl_tracker",
    "EngagementStep": ".engagement",
    "BallisticEngagementFSM": ".engagement",
    "BufferedTelemetryBase": ".telemetry",
    "resolve_log_root": ".telemetry",
    "BaseHUD": ".hud",
    "ensure_weight_file": ".weights",
}

__all__ = [
    "__version__",
    *_LAZY_IMPORTS.keys(),
]


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module = importlib.import_module(_LAZY_IMPORTS[name], __package__)
        return getattr(module, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__():
    return sorted(__all__)
