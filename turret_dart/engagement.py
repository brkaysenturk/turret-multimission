"""
================================================================================
MODUL: DART ATIS VE ANGAJMAN YONETICISI (ENGAGEMENT MANAGER)
================================================================================
Bu modul, dart tahtasina atis sekansini yoneten 4 asamali durum makinesidir:
SPINUP_ELEVATE -> SETTLE -> FIRING -> RECOVER
================================================================================
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from turret_dart.config import CONFIG
from turret_dart.protocol import STATE_TRACKING, STATE_LOCKED, STATE_FIRING


@dataclass
class EngagementStep:
    """Anlik angajman adimi durumu."""
    is_active: bool
    phase: Optional[str]               # "SPINUP_ELEVATE", "SETTLE", "FIRING", "RECOVER", None
    step_tilt: float
    cmd_state: int                     # STATE_TRACKING, STATE_LOCKED, STATE_FIRING
    just_fired: bool                   # Solenoid pulse ilk tetiklendiginde True
    is_finished: bool                  # Sekans bittiginde True
    active_fire_speed: float
    active_fire_tilt: float
    applied_super_elevation: float


class DartEngagement:
    """Dart Tahtasi 4-Asamali Balistik Firlatma Durum Makinesi."""

    def __init__(
        self,
        spinup_time_s: float = CONFIG.ballistics.spinup_time_s,
        settle_time_s: float = getattr(CONFIG.ballistics, "settle_time_s", 0.25),
        firing_pulse_s: float = CONFIG.ballistics.firing_pulse_s,
        recovery_time_s: float = CONFIG.ballistics.recovery_time_s,
    ):
        self.spinup_time_s = float(spinup_time_s)
        self.settle_time_s = float(settle_time_s)
        self.firing_pulse_s = float(firing_pulse_s)
        self.recovery_time_s = float(recovery_time_s)
        self.total_seq_time_s = self.spinup_time_s + self.settle_time_s + self.firing_pulse_s + self.recovery_time_s

        self.is_active = False
        self.start_time = 0.0
        self.dart_fired = False

        self.tilt_at_lock = 0.0
        self.active_fire_speed = CONFIG.ballistics.default_speed_mps
        self.active_fire_tilt = 2.0
        self.applied_super_elevation = 2.0

    def trigger(
        self,
        now: float,
        tilt_at_lock: float,
        fire_speed: float,
        fire_tilt: float,
        super_elevation: float,
    ) -> Tuple[bool, str]:
        """Atis sekansini baslatir."""
        if self.is_active:
            return False, "SHOT ALREADY IN PROGRESS"

        self.is_active = True
        self.start_time = float(now)
        self.dart_fired = False
        self.tilt_at_lock = float(tilt_at_lock)
        self.active_fire_speed = float(fire_speed)
        self.active_fire_tilt = float(fire_tilt)
        self.applied_super_elevation = float(super_elevation)
        return True, f"SHOT INITIATED: {self.applied_super_elevation:+.1f} deg @ {self.active_fire_speed:.1f} m/s"

    def abort(self):
        """Atis sekansini derhal sonlandirir."""
        self.is_active = False
        self.start_time = 0.0
        self.dart_fired = False

    def update(self, now: float, current_tilt: float) -> EngagementStep:
        """Anlik zamana ve tilt acisina gore atis FSM durumunu ilerletir."""
        if not self.is_active or self.start_time <= 0:
            return EngagementStep(
                is_active=False,
                phase=None,
                step_tilt=0.0,
                cmd_state=STATE_TRACKING,
                just_fired=False,
                is_finished=False,
                active_fire_speed=self.active_fire_speed,
                active_fire_tilt=self.active_fire_tilt,
                applied_super_elevation=self.applied_super_elevation,
            )

        elapsed = now - self.start_time
        t_spinup = self.spinup_time_s
        t_settle_end = t_spinup + self.settle_time_s
        t_fire_end = t_settle_end + self.firing_pulse_s
        t_total = self.total_seq_time_s

        # 1. Asama: Atis egim acisina cik ve volani devirlendir
        if elapsed < t_spinup:
            tilt_error = self.active_fire_tilt - current_tilt
            step_tilt = float(np.clip(tilt_error * 0.40, -1.50, 1.50))
            return EngagementStep(
                is_active=True,
                phase="SPINUP_ELEVATE",
                step_tilt=step_tilt,
                cmd_state=STATE_LOCKED,
                just_fired=False,
                is_finished=False,
                active_fire_speed=self.active_fire_speed,
                active_fire_tilt=self.active_fire_tilt,
                applied_super_elevation=self.applied_super_elevation,
            )

        # 2. Asama: Mekanik oturma ve stabilizasyon
        elif elapsed < t_settle_end:
            tilt_error = self.active_fire_tilt - current_tilt
            step_tilt = float(np.clip(tilt_error * 0.40, -1.50, 1.50))
            return EngagementStep(
                is_active=True,
                phase="SETTLE",
                step_tilt=step_tilt,
                cmd_state=STATE_LOCKED,
                just_fired=False,
                is_finished=False,
                active_fire_speed=self.active_fire_speed,
                active_fire_tilt=self.active_fire_tilt,
                applied_super_elevation=self.applied_super_elevation,
            )

        # 3. Asama: Solenoid darbesi ile dart firlat
        elif elapsed < t_fire_end:
            just_fired = False
            if not self.dart_fired:
                self.dart_fired = True
                just_fired = True

            return EngagementStep(
                is_active=True,
                phase="FIRING",
                step_tilt=0.0,
                cmd_state=STATE_FIRING,
                just_fired=just_fired,
                is_finished=False,
                active_fire_speed=self.active_fire_speed,
                active_fire_tilt=self.active_fire_tilt,
                applied_super_elevation=self.applied_super_elevation,
            )

        # 4. Asama: Geri toplama ve kilit acisina yumusak donus
        elif elapsed < t_total:
            rec_progress = (elapsed - t_fire_end) / max(1e-4, t_total - t_fire_end)
            target_tilt = self.active_fire_tilt + (self.tilt_at_lock - self.active_fire_tilt) * rec_progress
            tilt_error = target_tilt - current_tilt
            step_tilt = float(np.clip(tilt_error * 0.40, -1.50, 1.50))
            return EngagementStep(
                is_active=True,
                phase="RECOVER",
                step_tilt=step_tilt,
                cmd_state=STATE_TRACKING,
                just_fired=False,
                is_finished=False,
                active_fire_speed=self.active_fire_speed,
                active_fire_tilt=self.active_fire_tilt,
                applied_super_elevation=self.applied_super_elevation,
            )

        # 5. Asama: Toparlama tamamlandi
        else:
            self.is_active = False
            self.dart_fired = False
            return EngagementStep(
                is_active=False,
                phase=None,
                step_tilt=0.0,
                cmd_state=STATE_TRACKING,
                just_fired=False,
                is_finished=True,
                active_fire_speed=self.active_fire_speed,
                active_fire_tilt=self.active_fire_tilt,
                applied_super_elevation=self.applied_super_elevation,
            )
