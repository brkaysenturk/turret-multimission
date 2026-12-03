"""
================================================================================
MODUL: PAYLASILAN RL POLITIKA MODEL YOLLARI (TURRET CORE MODELS)
================================================================================
Uc gorevin (turret_fcs, turret_basket, turret_dart) kullandigi kanonik
21-D Equivariant FiLM CAPSPPO (0-wrapper) NumPy politika dosyasini tek merkezde tanimlar.
================================================================================
"""

from __future__ import annotations

from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_TRACKER_POLICY_PATH = MODELS_DIR / "tracker_policy_v2-1.npz"

__all__ = [
    "MODELS_DIR",
    "DEFAULT_TRACKER_POLICY_PATH",
]
