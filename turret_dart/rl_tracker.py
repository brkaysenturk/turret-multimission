"""
================================================================================
DART CHALLENGE: 1. MODEL - BULLSEYE KILITLENME VE TAKIP MOTORU (RL TRACKER)
================================================================================
`turret_core.rl_tracker.StaticRLTrackerBase` sinifini dart tahtasi Optuna
parametrelerine ve `turret_dart.config.CONFIG` optik modeline baglar.
================================================================================
"""

from pathlib import Path

from turret_core.rl_tracker import StaticRLTrackerBase
from turret_dart.config import CONFIG


class RLTracker(StaticRLTrackerBase):
    """1. Model: Dart tahtasi merkezine gorsel servo ile kilitlenen RL takip kontrolcusu."""

    # Fallback varsayilanlari: Webots Dart Tracker 8D Optuna TPE Trial #142
    _FALLBACK_PARAMS = {
        "deadband_pan_deg": 0.0445,
        "deadband_tilt_deg": 0.0564,
        "taper_pan_deg": 1.4628,
        "taper_tilt_deg": 2.5273,
        "in_flight_damping": 1.5880,
        "reversal_damping": 0.9481,
        "cmd_accel_pan_deg_s2": 198.2590,
        "cmd_accel_tilt_deg_s2": 106.2857,
        "d_err_ema_alpha": 0.7309,
    }
    _DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent / "rl" / "models" / "dart_tracker_params.json"
    _DEFAULT_DISTANCE_M = 1.65
    _LOCK_REF_DIST_M = 1.50
    _LOCK_X_RATIO = 0.040
    _LOCK_Y_RATIO = 0.055

    def __init__(self, model_path=None, params_path=None, params=None):
        super().__init__(
            model_path=model_path,
            params_path=params_path,
            params=params,
            compute_fx=CONFIG.camera.compute_fx,
            compute_fy=CONFIG.camera.compute_fy,
        )
