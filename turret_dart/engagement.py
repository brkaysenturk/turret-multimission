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
        self.start_time: Optional[float] = None
        self.phase: Optional[str] = None
        self.phase_start_time = 0.0
        self._elevate_delayed = False
        self._open_loop_tilt = 0.0
        self.dart_fired = False
        self.max_elevate_timeout_s = max(self.spinup_time_s * 3.0, 1.5)
        self.max_recover_timeout_s = max(self.recovery_time_s * 3.0, 1.5)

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
        self.phase = "SPINUP_ELEVATE"
        self.phase_start_time = float(now)
        self._elevate_delayed = False
        self.dart_fired = False
        self.tilt_at_lock = float(tilt_at_lock)
        self._open_loop_tilt = float(tilt_at_lock)
        self.active_fire_speed = float(fire_speed)
        self.active_fire_tilt = float(fire_tilt)
        self.applied_super_elevation = float(super_elevation)
        return True, f"SHOT INITIATED: {self.applied_super_elevation:+.1f} DEG @ {self.active_fire_speed:.1f} M/S"

    def abort(self):
        """Atis sekansini derhal sonlandirir."""
        self.is_active = False
        self.start_time = None
        self.phase = None
        self.phase_start_time = 0.0
        self._elevate_delayed = False
        self._open_loop_tilt = 0.0
        self.dart_fired = False

    def _make_step(
        self,
        is_active: bool,
        phase: Optional[str],
        step_tilt: float,
        cmd_state: int,
        just_fired: bool,
        is_finished: bool,
    ) -> EngagementStep:
        return EngagementStep(
            is_active=is_active,
            phase=phase,
            step_tilt=step_tilt,
            cmd_state=cmd_state,
            just_fired=just_fired,
            is_finished=is_finished,
            active_fire_speed=self.active_fire_speed,
            active_fire_tilt=self.active_fire_tilt,
            applied_super_elevation=self.applied_super_elevation,
        )

    def update(
        self,
        now: float,
        current_tilt: float,
        dt: float = 0.033,
        has_tilt_feedback: bool = True,
    ) -> EngagementStep:
        """Anlik zamana, dt'ye ve kapali-cevrim tilt geri bildirimine gore atis FSM'ini ilerletir."""
        if not self.is_active or self.start_time is None or self.phase is None:
            return self._make_step(False, None, 0.0, STATE_TRACKING, False, False)

        dt_safe = float(np.clip(dt, 0.005, 0.10))
        max_step = min(
            CONFIG.hardware.max_step_deg,
            CONFIG.hardware.max_step_deg * (dt_safe / (1.0 / 30.0)),
        )
        target_elev = self.applied_super_elevation

        # Acik-cevrim zamanlayici modu (donanim tilt geri bildirimi yokken ic pozu entegre eder)
        if not has_tilt_feedback:
            elapsed = now - self.start_time
            t_spinup = self.spinup_time_s
            t_settle_end = t_spinup + self.settle_time_s
            t_fire_end = t_settle_end + self.firing_pulse_s
            if elapsed < t_spinup:
                step_tilt = float(np.clip((target_elev - self._open_loop_tilt) * 0.40, -max_step, max_step))
                self._open_loop_tilt += step_tilt
                return self._make_step(True, "SPINUP_ELEVATE", step_tilt, STATE_LOCKED, False, False)
            if elapsed < t_settle_end:
                step_tilt = float(np.clip((target_elev - self._open_loop_tilt) * 0.40, -max_step, max_step))
                self._open_loop_tilt += step_tilt
                return self._make_step(True, "SETTLE", step_tilt, STATE_LOCKED, False, False)
            if elapsed < t_fire_end:
                just_fired = not self.dart_fired
                self.dart_fired = True
                return self._make_step(True, "FIRING", 0.0, STATE_FIRING, just_fired, False)
            if elapsed < self.total_seq_time_s:
                rec_progress = (elapsed - t_fire_end) / max(1e-4, self.total_seq_time_s - t_fire_end)
                target_tilt = target_elev + (self.tilt_at_lock - target_elev) * rec_progress
                step_tilt = float(np.clip((target_tilt - self._open_loop_tilt) * 0.40, -max_step, max_step))
                self._open_loop_tilt += step_tilt
                return self._make_step(True, "RECOVER", step_tilt, STATE_TRACKING, False, False)
            self.abort()
            return self._make_step(False, None, 0.0, STATE_TRACKING, False, True)

        # Kapali-cevrim durum makinesi (target_tilt <= 0.5 deg veya timeout korumali)
        if self.phase == "SPINUP_ELEVATE":
            phase_elapsed = now - self.phase_start_time
            arrived = abs(target_elev - current_tilt) <= 0.5
            timed_out = phase_elapsed >= self.max_elevate_timeout_s
            if phase_elapsed < self.spinup_time_s or (not arrived and not timed_out):
                if phase_elapsed >= self.spinup_time_s and not arrived:
                    self._elevate_delayed = True
                step_tilt = float(np.clip((target_elev - current_tilt) * 0.40, -max_step, max_step))
                return self._make_step(True, "SPINUP_ELEVATE", step_tilt, STATE_LOCKED, False, False)
            self.phase = "SETTLE"
            self.phase_start_time = now if self._elevate_delayed else (self.start_time + self.spinup_time_s)

        if self.phase == "SETTLE":
            phase_elapsed = now - self.phase_start_time
            if phase_elapsed < self.settle_time_s:
                step_tilt = float(np.clip((target_elev - current_tilt) * 0.40, -max_step, max_step))
                return self._make_step(True, "SETTLE", step_tilt, STATE_LOCKED, False, False)
            self.phase = "FIRING"
            self.phase_start_time = self.phase_start_time + self.settle_time_s

        if self.phase == "FIRING":
            phase_elapsed = now - self.phase_start_time
            if phase_elapsed < self.firing_pulse_s:
                just_fired = not self.dart_fired
                self.dart_fired = True
                return self._make_step(True, "FIRING", 0.0, STATE_FIRING, just_fired, False)
            self.phase = "RECOVER"
            self.phase_start_time = self.phase_start_time + self.firing_pulse_s

        if self.phase == "RECOVER":
            phase_elapsed = now - self.phase_start_time
            arrived = abs(self.tilt_at_lock - current_tilt) <= 0.5
            timed_out = phase_elapsed >= self.max_recover_timeout_s
            if phase_elapsed < self.recovery_time_s or (not arrived and not timed_out):
                rec_progress = min(1.0, max(0.0, phase_elapsed / max(1e-4, self.recovery_time_s)))
                target_tilt = target_elev + (self.tilt_at_lock - target_elev) * rec_progress
                step_tilt = float(np.clip((target_tilt - current_tilt) * 0.40, -max_step, max_step))
                return self._make_step(True, "RECOVER", step_tilt, STATE_TRACKING, False, False)

        self.abort()
        return self._make_step(False, None, 0.0, STATE_TRACKING, False, True)
