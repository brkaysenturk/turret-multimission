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
    """Dart Tahtasi Otomatik On-Konumlandirmali Balistik Durum Makinesi."""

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
        relock_cooldown_s: float = 0.75,
        max_arm_wait_s: float = 5.0,
    ):
        super().__init__(
            spinup_time_s=spinup_time_s,
            settle_time_s=settle_time_s,
            firing_pulse_s=firing_pulse_s,
            recovery_time_s=recovery_time_s,
            relock_cooldown_s=relock_cooldown_s,
            max_arm_wait_s=max_arm_wait_s,
        )

    def _format_trigger_message(self) -> str:
        return f"SHOT ARMED: {self.applied_super_elevation:+.1f} DEG @ {self.active_fire_speed:.1f} M/S"


__all__ = ["EngagementStep", "DartEngagement"]
