"""
================================================================================
BASKET CHALLENGE: 1. MODEL - KUPA KILITLENME VE TAKIP MOTORU (RL TRACKER)
================================================================================
`turret_core.rl_tracker.StaticRLTrackerBase` sinifini kupa hedefi icin
egitilen 21-D 0-wrapper Equivariant FiLM PPO politikasina (`cup_tracker_policy.npz`)
ve `turret_basket.config.CONFIG` optik modeline baglar.
================================================================================
"""

from pathlib import Path

from turret_basket.config import CONFIG
from turret_core.models import DEFAULT_TRACKER_POLICY_PATH
from turret_core.rl_tracker import StaticRLTrackerBase

DEFAULT_CUP_TRACKER_POLICY_PATH = (
    Path(__file__).resolve().parent / "rl" / "models" / "cup_tracker_policy.npz"
)


class RLTracker(StaticRLTrackerBase):
    """1. Model: Kupaya gorsel servo ile kilitlenen RL takip kontrolcusu."""

    # Fallback varsayilanlari: Webots Cup Tracker Optuna TPE Trial #158 (legacy wrapper modu)
    _FALLBACK_PARAMS = {
        "deadband_pan_deg": 0.0404,
        "deadband_tilt_deg": 0.0623,
        "taper_pan_deg": 0.8817,
        "taper_tilt_deg": 1.9432,
        "in_flight_damping": 1.1244,
        "reversal_damping": 0.9305,
        "cmd_accel_pan_deg_s2": 370.2934,
        "cmd_accel_tilt_deg_s2": 233.9378,
        "d_err_ema_alpha": 0.7309,
    }
    _DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent / "rl" / "models" / "cup_tracker_params.json"
    _DEFAULT_DISTANCE_M = 1.45
    _LOCK_REF_DIST_M = 1.45
    _LOCK_X_RATIO = 0.045
    _LOCK_Y_RATIO = 0.065

    def __init__(self, model_path=None, params_path=None, params=None, zero_wrapper=None):
        if zero_wrapper is None:
            zero_wrapper = params is None and params_path is None
        resolved_model = model_path
        if resolved_model is None:
            resolved_model = (
                str(DEFAULT_CUP_TRACKER_POLICY_PATH)
                if zero_wrapper
                else str(DEFAULT_TRACKER_POLICY_PATH)
            )
        super().__init__(
            model_path=resolved_model,
            params_path=params_path,
            params=params,
            zero_wrapper=bool(zero_wrapper),
            compute_fx=CONFIG.camera.compute_fx,
            compute_fy=CONFIG.camera.compute_fy,
        )
