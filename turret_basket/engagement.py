"""
================================================================================
MODUL: BASKET ATIS VE ANGAJMAN YONETICISI (ENGAGEMENT MANAGER)
================================================================================
`turret_core.engagement.BallisticEngagementFSM` durum makinesini
`turret_basket.config.CONFIG` zamanlama ve adim sinirlarina baglar.
================================================================================
"""

from turret_basket.config import CONFIG
from turret_core.engagement import BallisticEngagementFSM, EngagementStep


class BasketEngagement(BallisticEngagementFSM):
    """Kulplu Kupa 2-Asamali Balistik Firlatma Durum Makinesi."""

    _INITIAL_FIRE_SPEED = 4.4
    _INITIAL_FIRE_TILT = 21.8
    _INITIAL_SUPER_ELEVATION = 22.6
    _MAX_STEP_DEG = CONFIG.hardware.max_step_deg
    _BUSY_MESSAGE = "THROW ALREADY IN PROGRESS"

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
        return f"THROW INITIATED: +{self.applied_super_elevation:.1f} DEG & SPIN-UP"


__all__ = ["EngagementStep", "BasketEngagement"]
