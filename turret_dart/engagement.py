"""
================================================================================
MODUL: DART ATIS VE ANGAJMAN YONETICISI (ENGAGEMENT MANAGER)
================================================================================
`turret_core.engagement.BallisticEngagementFSM` durum makinesini
`turret_dart.config.CONFIG` zamanlama ve adim sinirlarina baglar.
================================================================================
"""

from turret_core.engagement import BallisticEngagementFSM, EngagementStep
from turret_dart.config import CONFIG


class DartEngagement(BallisticEngagementFSM):
    """Dart Tahtasi 4-Asamali Balistik Firlatma Durum Makinesi."""

    _INITIAL_FIRE_SPEED = CONFIG.ballistics.default_speed_mps
    _INITIAL_FIRE_TILT = 2.0
    _INITIAL_SUPER_ELEVATION = 2.0
    _MAX_STEP_DEG = CONFIG.hardware.max_step_deg
    _BUSY_MESSAGE = "SHOT ALREADY IN PROGRESS"

    def __init__(
        self,
        spinup_time_s: float = CONFIG.ballistics.spinup_time_s,
        settle_time_s: float = getattr(CONFIG.ballistics, "settle_time_s", 0.25),
        firing_pulse_s: float = CONFIG.ballistics.firing_pulse_s,
        recovery_time_s: float = CONFIG.ballistics.recovery_time_s,
    ):
        super().__init__(
            spinup_time_s=spinup_time_s,
            settle_time_s=settle_time_s,
            firing_pulse_s=firing_pulse_s,
            recovery_time_s=recovery_time_s,
        )

    def _format_trigger_message(self) -> str:
        return f"SHOT INITIATED: {self.applied_super_elevation:+.1f} DEG @ {self.active_fire_speed:.1f} M/S"


__all__ = ["EngagementStep", "DartEngagement"]
