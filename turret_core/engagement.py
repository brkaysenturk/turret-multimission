"""
================================================================================
MODUL: ORTAK BALISTIK ANGAJMAN DURUM MAKINESI (ENGAGEMENT FSM)
================================================================================
Basket ve Dart gorevlerinin paylastigi otomatik on-konumlandirmali
(`IDLE -> PRE_AIM -> READY -> ARMED -> FIRING -> RECOVER -> IDLE`)
balistik firlatma durum makinesini saglar.

Donanim guvenlik sozlesmesi (STM32):
- `PRE_AIM`, `READY` ve `RECOVER` fazlarinda `cmd_state = STATE_TRACKING`
  gonderilir (volan kesinlikle kapali/guvenli).
- `STATE_LOCKED` (volan acik) yalnizca operator `[Y]` ile `ARMED` fazina
  gecildikten sonra gonderilir.
================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from turret_core.protocol import STATE_FIRING, STATE_LOCKED, STATE_TRACKING


@dataclass
class EngagementStep:
    """Anlik angajman adimi durumu."""

    is_active: bool
    phase: Optional[str]               # "PRE_AIM", "READY", "ARMED", "FIRING", "RECOVER", None
    step_tilt: float
    cmd_state: int                     # STATE_TRACKING, STATE_LOCKED, STATE_FIRING
    just_fired: bool                   # Solenoid pulse ilk tetiklendiginde True
    is_finished: bool                  # Sekans bittiginde True
    active_fire_speed: float
    active_fire_tilt: float
    applied_super_elevation: float
    step_pan: float = 0.0
    is_ready: bool = False
    is_armed: bool = False
    was_cancelled: bool = False


class BallisticEngagementFSM:
    """Otomatik on-konumlandirmali ve yetkili ateslemeli Balistik Durum Makinesi."""

    _INITIAL_FIRE_SPEED: float = 4.4
    _INITIAL_FIRE_TILT: float = 21.8
    _INITIAL_SUPER_ELEVATION: float = 22.6
    _MAX_STEP_DEG: float = 1.50
    _BUSY_MESSAGE: str = "THROW ALREADY IN PROGRESS"

    def __init__(
        self,
        spinup_time_s: float = 0.50,
        settle_time_s: float = 0.25,
        firing_pulse_s: float = 0.080,
        recovery_time_s: float = 0.50,
        relock_cooldown_s: float = 0.75,
        max_arm_wait_s: float = 5.0,
    ):
        self.spinup_time_s = float(spinup_time_s)
        self.settle_time_s = float(settle_time_s)
        self.firing_pulse_s = float(firing_pulse_s)
        self.recovery_time_s = float(recovery_time_s)
        self.relock_cooldown_s = float(relock_cooldown_s)
        self.max_arm_wait_s = float(max_arm_wait_s)
        self.total_seq_time_s = (
            self.spinup_time_s + self.settle_time_s + self.firing_pulse_s + self.recovery_time_s
        )

        self.is_active = False
        self.start_time: Optional[float] = None
        self.phase: Optional[str] = None
        self.phase_start_time = 0.0
        self._cmd_tilt = 0.0
        self._open_loop_tilt = 0.0
        self._pre_aim_cmd_arrived_at: Optional[float] = None
        self.dart_fired = False
        self.max_elevate_timeout_s = max(self.spinup_time_s * 3.0, 1.5)
        self.max_recover_timeout_s = max(self.recovery_time_s * 3.0, 1.5)

        self.tilt_at_lock = 0.0
        self.pan_at_lock = 0.0
        self.active_fire_speed = self._INITIAL_FIRE_SPEED
        self.active_fire_tilt = self._INITIAL_FIRE_TILT
        self.applied_super_elevation = self._INITIAL_SUPER_ELEVATION
        self.target_pan_trim_deg = 0.0
        self.remaining_pan_trim_deg = 0.0
        self._applied_pan_trim_deg = 0.0

        self.moving_mode = False
        self._pre_aim_arrived = False
        self._armed_moved = False
        self._armed_settled_at: Optional[float] = None
        self.is_cancelling = False
        self.relock_cooldown_until = 0.0

    def is_in_cooldown(self, now: float) -> bool:
        """Iptal sonrasi yeniden kilitlenme bekleme suresinin dolup dolmadigini doner."""
        return float(now) < self.relock_cooldown_until

    def clear_cooldown(self) -> None:
        """Yeniden kilitlenme bekleme suresini temizler."""
        self.relock_cooldown_until = 0.0

    def _format_pre_aim_message(self) -> str:
        return f"PRE-AIMING: {self.applied_super_elevation:+.1f} DEG (FLYWHEEL OFF)"

    def _format_trigger_message(self) -> str:
        return f"THROW INITIATED: +{self.applied_super_elevation:.1f} DEG & SPIN-UP"

    def begin_pre_aim(
        self,
        now: float,
        tilt_at_lock: float,
        fire_speed: float,
        fire_tilt: float,
        super_elevation: float,
        pan_at_lock: float = 0.0,
        pan_trim_deg: float = 0.0,
        moving_mode: bool = False,
        bypass_cooldown: bool = False,
    ) -> Tuple[bool, str]:
        """Hedef kilitlendiginde volan kapali olarak otomatik on-konumlandirmayi baslatir."""
        if self.is_active:
            return False, self._BUSY_MESSAGE
        if not bypass_cooldown and self.is_in_cooldown(now):
            return False, "RELOCK COOLDOWN"

        self.is_active = True
        self.start_time = float(now)
        self.phase = "PRE_AIM"
        self.phase_start_time = float(now)
        self.dart_fired = False
        self.tilt_at_lock = float(tilt_at_lock)
        self.pan_at_lock = float(pan_at_lock)
        self._cmd_tilt = float(tilt_at_lock)
        self._open_loop_tilt = float(tilt_at_lock)
        self._pre_aim_cmd_arrived_at = None
        self.active_fire_speed = float(fire_speed)
        self.active_fire_tilt = float(fire_tilt)
        self.applied_super_elevation = float(super_elevation)
        self.target_pan_trim_deg = float(pan_trim_deg)
        self.remaining_pan_trim_deg = float(pan_trim_deg)
        self._applied_pan_trim_deg = 0.0
        self.moving_mode = bool(moving_mode)
        self._pre_aim_arrived = False
        self._armed_moved = False
        self._armed_settled_at = None
        self.is_cancelling = False
        return True, self._format_pre_aim_message()

    def arm(self, now: float) -> Tuple[bool, str]:
        """Operator [Y] yetkisi ile PRE_AIM veya READY fazindan ARMED fazina gecer."""
        if not self.is_active or self.phase is None:
            return False, "NOT PRE-AIMED"
        if self.phase not in ("PRE_AIM", "READY"):
            return False, self._BUSY_MESSAGE
        if self.is_cancelling:
            return False, self._BUSY_MESSAGE

        self.phase = "ARMED"
        self.phase_start_time = float(now)
        self._armed_moved = False
        self._armed_settled_at = None
        return True, self._format_trigger_message()

    def trigger(
        self,
        now: float,
        tilt_at_lock: float,
        fire_speed: float,
        fire_tilt: float,
        super_elevation: float,
        pan_at_lock: float = 0.0,
        pan_trim_deg: float = 0.0,
        moving_mode: bool = False,
    ) -> Tuple[bool, str]:
        """Tek adimda PRE_AIM + ARMED baslatma yardimcisi (manuel tetik uyumlulugu)."""
        ok, msg = self.begin_pre_aim(
            now=now,
            tilt_at_lock=tilt_at_lock,
            fire_speed=fire_speed,
            fire_tilt=fire_tilt,
            super_elevation=super_elevation,
            pan_at_lock=pan_at_lock,
            pan_trim_deg=pan_trim_deg,
            moving_mode=moving_mode,
            bypass_cooldown=True,
        )
        if not ok:
            return False, msg
        return self.arm(now=now)

    def cancel(self, now: Optional[float] = None) -> Tuple[bool, str]:
        """[N] Iptal: Volani aninda keser, bekleme suresi kurar ve kilit acisina geri sarar."""
        if not self.is_active or self.phase is None:
            if now is not None:
                self.relock_cooldown_until = float(now) + self.relock_cooldown_s
            return False, "NOT ACTIVE"
        if now is not None:
            self.relock_cooldown_until = float(now) + self.relock_cooldown_s
        if self.phase == "RECOVER" and self.is_cancelling:
            return True, "ALREADY CANCELLING"

        self.is_cancelling = True
        self.phase = "RECOVER"
        self.phase_start_time = float(now) if now is not None else self.phase_start_time
        self._pre_aim_cmd_arrived_at = None
        self.remaining_pan_trim_deg = 0.0
        self.dart_fired = False
        return True, "ENGAGEMENT CANCELLED - UNWINDING"

    def abort(self, clear_cooldown: bool = True) -> None:
        """Atis sekansini derhal sonlandirir (E-Stop / sifirlama)."""
        self.is_active = False
        self.start_time = None
        self.phase = None
        self.phase_start_time = 0.0
        self._cmd_tilt = 0.0
        self._open_loop_tilt = 0.0
        self._pre_aim_cmd_arrived_at = None
        self.dart_fired = False
        self.remaining_pan_trim_deg = 0.0
        self._applied_pan_trim_deg = 0.0
        self._pre_aim_arrived = False
        self._armed_moved = False
        self._armed_settled_at = None
        self.is_cancelling = False
        if clear_cooldown:
            self.relock_cooldown_until = 0.0

    def _make_step(
        self,
        is_active: bool,
        phase: Optional[str],
        step_tilt: float,
        cmd_state: int,
        just_fired: bool,
        is_finished: bool,
        step_pan: float = 0.0,
        is_ready: bool = False,
        is_armed: bool = False,
        was_cancelled: bool = False,
    ) -> EngagementStep:
        return EngagementStep(
            is_active=is_active,
            phase=phase,
            step_tilt=float(step_tilt),
            cmd_state=cmd_state,
            just_fired=just_fired,
            is_finished=is_finished,
            active_fire_speed=self.active_fire_speed,
            active_fire_tilt=self.active_fire_tilt,
            applied_super_elevation=self.applied_super_elevation,
            step_pan=float(step_pan),
            is_ready=bool(is_ready),
            is_armed=bool(is_armed),
            was_cancelled=bool(was_cancelled),
        )

    def _slew_towards_pre_aim(
        self,
        max_step: float,
        tilt_arrived: bool,
        pan_arrived: bool,
    ) -> Tuple[float, float]:
        if tilt_arrived or abs(self.applied_super_elevation - self._cmd_tilt) <= 0.05:
            step_tilt = 0.0
        else:
            # Gecikme-dayanikli monotonik rampa: geri besleme gecikmesinde asim/backlash bozulmasini onler
            step_tilt = float(np.clip(self.applied_super_elevation - self._cmd_tilt, -max_step, max_step))
            self._cmd_tilt += step_tilt
            self._open_loop_tilt = self._cmd_tilt

        if pan_arrived:
            step_pan = 0.0
        else:
            step_pan = float(np.clip(self.remaining_pan_trim_deg, -max_step, max_step))
            self.remaining_pan_trim_deg -= step_pan
            self._applied_pan_trim_deg += step_pan
        return step_pan, step_tilt

    def _check_pre_aim_arrival(
        self,
        now: float,
        target_elev: float,
        current_tilt: float,
        has_tilt_feedback: bool,
    ) -> bool:
        fb_arrived = has_tilt_feedback and abs(target_elev - float(current_tilt)) <= 0.15
        if fb_arrived:
            self._cmd_tilt = float(current_tilt)
            self._open_loop_tilt = self._cmd_tilt
            return True
        if abs(target_elev - self._cmd_tilt) <= 0.05:
            if self._pre_aim_cmd_arrived_at is None:
                self._pre_aim_cmd_arrived_at = float(now)
            if not has_tilt_feedback:
                return True
            if abs(target_elev - float(current_tilt)) <= 0.25:
                return True
            return (float(now) - self._pre_aim_cmd_arrived_at) >= 0.20
        self._pre_aim_cmd_arrived_at = None
        return False

    def update(
        self,
        now: float,
        current_tilt: float,
        dt: float = 0.033,
        has_tilt_feedback: bool = True,
        rl_fire: Optional[bool] = None,
        track_step_pan: float = 0.0,
        track_step_tilt: float = 0.0,
    ) -> EngagementStep:
        """Anlik zamana, dt'ye ve geri bildirime gore angajman durum makinesini ilerletir."""
        if not self.is_active or self.start_time is None or self.phase is None:
            return self._make_step(False, None, 0.0, STATE_TRACKING, False, False)

        dt_safe = float(np.clip(dt, 0.005, 0.10))
        max_step_base = float(self._MAX_STEP_DEG)
        max_step = min(max_step_base, max_step_base * (dt_safe / (1.0 / 30.0)))
        target_elev = self.applied_super_elevation

        pan_tol = 0.1 if has_tilt_feedback else 0.05

        # 1. PRE_AIM: Otomatik balistik aciya cikis (VOLAN KAPALI: STATE_TRACKING)
        if self.phase == "PRE_AIM":
            phase_elapsed = float(now) - self.phase_start_time
            tilt_arrived = self._check_pre_aim_arrival(now, target_elev, current_tilt, has_tilt_feedback)
            pan_arrived = abs(self.remaining_pan_trim_deg) <= pan_tol
            timed_out = phase_elapsed >= self.max_elevate_timeout_s

            if (tilt_arrived and pan_arrived) or timed_out:
                self._pre_aim_arrived = True
                self._pre_aim_cmd_arrived_at = None
                self.phase = "READY"
                self.phase_start_time = float(now)
            else:
                step_pan, step_tilt = self._slew_towards_pre_aim(
                    max_step=max_step,
                    tilt_arrived=tilt_arrived,
                    pan_arrived=pan_arrived,
                )
                return self._make_step(
                    True,
                    "PRE_AIM",
                    step_tilt,
                    STATE_TRACKING,
                    False,
                    False,
                    step_pan=step_pan,
                    is_ready=False,
                    is_armed=False,
                )

        # 2. READY: Balistik on-konumda [Y] beklentisi (VOLAN KAPALI: STATE_TRACKING)
        if self.phase == "READY":
            if self.moving_mode:
                step_pan = float(np.clip(track_step_pan, -max_step, max_step))
                step_tilt = float(np.clip(track_step_tilt, -max_step, max_step))
                self._cmd_tilt += step_tilt
                self._open_loop_tilt = self._cmd_tilt
            else:
                step_pan = 0.0
                step_tilt = 0.0
            return self._make_step(
                True,
                "READY",
                step_tilt,
                STATE_TRACKING,
                False,
                False,
                step_pan=step_pan,
                is_ready=True,
                is_armed=False,
            )

        # 3. ARMED: [Y] sonrasi volan devirlenme + kalan aci tamamlama / hareketli RL FIRE bekleme
        if self.phase == "ARMED":
            phase_elapsed = float(now) - self.phase_start_time
            tilt_arrived = self._check_pre_aim_arrival(now, target_elev, current_tilt, has_tilt_feedback)
            pan_arrived = abs(self.remaining_pan_trim_deg) <= pan_tol
            elev_timed_out = phase_elapsed >= self.max_elevate_timeout_s

            need_initial_slew = (not self._pre_aim_arrived) if self.moving_mode else True
            if need_initial_slew and not (tilt_arrived and pan_arrived) and not elev_timed_out:
                self._armed_moved = True
                self._armed_settled_at = None
                step_pan, step_tilt = self._slew_towards_pre_aim(
                    max_step=max_step,
                    tilt_arrived=tilt_arrived,
                    pan_arrived=pan_arrived,
                )
                return self._make_step(
                    True,
                    "ARMED",
                    step_tilt,
                    STATE_LOCKED,
                    False,
                    False,
                    step_pan=step_pan,
                    is_ready=False,
                    is_armed=True,
                )

            if self.moving_mode:
                self._pre_aim_arrived = True

            if self._armed_settled_at is None:
                self._armed_settled_at = float(now)

            spinup_done = phase_elapsed >= self.spinup_time_s
            settle_done = (
                True
                if not self._armed_moved
                else (float(now) - self._armed_settled_at >= self.settle_time_s)
            )

            if self.moving_mode:
                if spinup_done and bool(rl_fire):
                    self.phase = "FIRING"
                    self.phase_start_time = float(now)
                elif phase_elapsed >= self.max_arm_wait_s:
                    # Guvenlik: RL FIRE gelmezse kor atesleme yapmak yerine guvenli iptal (RECOVER)
                    self.cancel(now=now)
                else:
                    step_pan = float(np.clip(track_step_pan, -max_step, max_step))
                    step_tilt = float(np.clip(track_step_tilt, -max_step, max_step))
                    self._cmd_tilt += step_tilt
                    self._open_loop_tilt = self._cmd_tilt
                    return self._make_step(
                        True,
                        "ARMED",
                        step_tilt,
                        STATE_LOCKED,
                        False,
                        False,
                        step_pan=step_pan,
                        is_ready=False,
                        is_armed=True,
                    )
            else:
                if not (spinup_done and settle_done):
                    return self._make_step(
                        True,
                        "ARMED",
                        0.0,
                        STATE_LOCKED,
                        False,
                        False,
                        step_pan=0.0,
                        is_ready=False,
                        is_armed=True,
                    )
                self.phase = "FIRING"
                self.phase_start_time = float(now)

        # 4. FIRING: 80 ms solenoid darbesi (STATE_FIRING)
        if self.phase == "FIRING":
            phase_elapsed = float(now) - self.phase_start_time
            if phase_elapsed < self.firing_pulse_s:
                just_fired = not self.dart_fired
                self.dart_fired = True
                return self._make_step(
                    True,
                    "FIRING",
                    0.0,
                    STATE_FIRING,
                    just_fired,
                    False,
                    step_pan=0.0,
                    is_ready=False,
                    is_armed=False,
                )
            self.phase = "RECOVER"
            self.phase_start_time = min(float(now), self.phase_start_time + self.firing_pulse_s)

        # 5. RECOVER: Kilit acisina yumusak donus (VOLAN KAPALI: STATE_TRACKING)
        if self.phase == "RECOVER":
            phase_elapsed = float(now) - self.phase_start_time
            fb_rec_arrived = has_tilt_feedback and abs(self.tilt_at_lock - float(current_tilt)) <= 0.15
            if fb_rec_arrived:
                self._cmd_tilt = float(current_tilt)
                self._open_loop_tilt = self._cmd_tilt
            cmd_rec_arrived = abs(self.tilt_at_lock - self._cmd_tilt) <= 0.05
            tilt_arrived = cmd_rec_arrived and (
                (not has_tilt_feedback)
                or (abs(self.tilt_at_lock - float(current_tilt)) <= 0.5)
                or (phase_elapsed >= self.recovery_time_s + 0.20)
            )
            pan_arrived = abs(self._applied_pan_trim_deg) <= pan_tol
            timed_out = phase_elapsed >= self.max_recover_timeout_s

            need_wait = (
                not (tilt_arrived and pan_arrived)
                if self.is_cancelling
                else (phase_elapsed < self.recovery_time_s or not (tilt_arrived and pan_arrived))
            )
            if need_wait and not timed_out:
                if self.is_cancelling:
                    target_tilt = self.tilt_at_lock
                else:
                    rec_progress = min(1.0, max(0.0, phase_elapsed / max(1e-4, self.recovery_time_s)))
                    target_tilt = target_elev + (self.tilt_at_lock - target_elev) * rec_progress
                if cmd_rec_arrived:
                    step_tilt = 0.0
                else:
                    step_tilt = float(np.clip(target_tilt - self._cmd_tilt, -max_step, max_step))
                    self._cmd_tilt += step_tilt
                    self._open_loop_tilt = self._cmd_tilt

                if pan_arrived:
                    step_pan = 0.0
                else:
                    step_pan = -float(np.clip(self._applied_pan_trim_deg, -max_step, max_step))
                    self._applied_pan_trim_deg += step_pan

                return self._make_step(
                    True,
                    "RECOVER",
                    step_tilt,
                    STATE_TRACKING,
                    False,
                    False,
                    step_pan=step_pan,
                    is_ready=False,
                    is_armed=False,
                    was_cancelled=self.is_cancelling,
                )

        was_cancelled = self.is_cancelling
        self.abort(clear_cooldown=not was_cancelled)
        if was_cancelled:
            self.relock_cooldown_until = float(now) + self.relock_cooldown_s
        return self._make_step(
            False,
            None,
            0.0,
            STATE_TRACKING,
            False,
            True,
            step_pan=0.0,
            was_cancelled=was_cancelled,
        )


__all__ = ["EngagementStep", "BallisticEngagementFSM"]
