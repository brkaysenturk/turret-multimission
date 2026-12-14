"""
================================================================================
MODUL: BASKET CHALLENGE SISTEM ORKESTRATORU (BASKET MANAGER)
================================================================================
Hedef Tespiti (YOLOv8), LiDAR Menzil Kapilama, Kilit Kararliligi,
Saf RL Balistik Cikarimi (RLBallistics) ve Otomatik On-Konumlandirmali
Angajman Durum Makinesini (`IDLE -> PRE_AIM -> READY -> ARMED -> FIRING -> RECOVER`)
tek bir merkezde koordine eder.
================================================================================
"""

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, Callable
import numpy as np

from turret_core.geometry import apply_centered_backlash
from turret_basket.config import CONFIG
from turret_basket.protocol import STATE_TRACKING, STATE_LOCKED, STATE_FIRING, STATE_ESTOP
from turret_basket.yolo.cup_detector import CupDetector, CupDetection
from turret_basket.rl_tracker import RLTracker
from turret_basket.rl_ballistics import RLBallistics, compute_basket_3d_geometry
from turret_basket.engagement import BasketEngagement, EngagementStep
from turret_basket.basket_comm import FCSCommunicator


@dataclass
class BasketStatus:
    """HUD ve istemciler icin anlik sistem durumu."""
    cup_detected: bool
    bbox: Optional[Tuple[int, int, int, int]]
    confidence: float
    distance_m: float
    err_pan_deg: float
    err_tilt_deg: float
    is_locked: bool
    firing: bool
    is_estop: bool
    lock_ratio: float
    speed_mps: float
    tilt_offset_deg: float
    center_px: Optional[Tuple[int, int]] = None
    lidar_valid: bool = False
    lidar_strength: int = 0
    eng_phase: str = "IDLE"
    is_ready: bool = False
    is_armed: bool = False


class BasketManager:
    """Kupa basket gorevinin tum karar ve kontrol dongusunu yoneten orkestrator."""

    def __init__(
        self,
        comm: Optional[FCSCommunicator] = None,
        detector: Optional[CupDetector] = None,
        tracker: Optional[RLTracker] = None,
        ballistics: Optional[RLBallistics] = None,
        engagement: Optional[BasketEngagement] = None,
    ):
        self.comm = comm or FCSCommunicator(
            port=CONFIG.hardware.manual_port,
            baudrate=CONFIG.hardware.baudrate
        )
        self.detector = detector or CupDetector()
        self.tracker = tracker or RLTracker()
        self.ballistics = ballistics or RLBallistics()
        self.engagement = engagement or BasketEngagement()

        # Sistem durum degiskenleri
        self.is_estop = False
        self.lock_counter = 0
        self.MAX_LOCK_FRAMES = CONFIG.cup.lock_threshold_frames
        self.is_locked = False
        self.lock_ratio = 0.0

        self.last_valid_dist_m = CONFIG.cup.nominal_distance_m
        self.dist_m = CONFIG.cup.nominal_distance_m
        self.lidar_valid = False
        self.lidar_strength = 0
        self._lidar_window: deque = deque(maxlen=3)
        self.locked_dist_m: Optional[float] = None
        self.target_speed_mps = 4.4
        self.target_tilt_offset = 21.8
        self.target_lost_counter = 0
        self.last_err_pan_deg = 0.0
        self._pan_dir_sign = 0.0
        self._tilt_dir_sign = 0.0
        self.pending_pan_trim_deg = 0.0
        self._applied_pan_trim_deg = 0.0
        self._last_synced_rem_pan = 0.0
        self.pan_at_lock = 0.0
        self.tilt_at_lock = 0.0
        self._est_pan_cmd = 0.0
        self._est_tilt_cmd = 0.0
        self._est_pan_out = 0.0
        self._est_tilt_out = 0.0
        self._has_hw_feedback = False

    def _sync_backlash_observer(self, current_pan: float, current_tilt: float) -> None:
        """Gozlemlenen komut acilarindan nedensel backlash ciktisini gunceller."""
        bl_deg = float(getattr(CONFIG.hardware, "backlash_deg", 0.0))
        self._est_pan_cmd = float(current_pan)
        self._est_tilt_cmd = float(current_tilt)
        self._est_pan_out = apply_centered_backlash(self._est_pan_cmd, self._est_pan_out, bl_deg)
        self._est_tilt_out = apply_centered_backlash(self._est_tilt_cmd, self._est_tilt_out, bl_deg)

    def _update_gear_dir(self, step_pan: float, step_tilt: float) -> None:
        """Gozlemlenebilir komut adimlarindan MG996R disli temas yonunu ve backlash durumunu gunceller."""
        if abs(step_pan) > 0.05:
            self._pan_dir_sign = 1.0 if step_pan > 0.0 else -1.0
        if abs(step_tilt) > 0.05:
            self._tilt_dir_sign = 1.0 if step_tilt > 0.0 else -1.0
        if not self._has_hw_feedback:
            self._sync_backlash_observer(
                self._est_pan_cmd + float(step_pan),
                self._est_tilt_cmd + float(step_tilt),
            )

    def _update_tilt_gear_dir(self, step_tilt: float) -> None:
        self._update_gear_dir(0.0, step_tilt)

    def compute_flywheel_pwm(self, speed_mps: float) -> float:
        """FF-180 + TB6612FNG firlatma hizi (m/s) -> 20 kHz PWM duty (80 - 255) eslemesi."""
        b = CONFIG.ballistics
        clipped_spd = float(np.clip(speed_mps, b.min_speed_mps, b.max_speed_mps))
        return float(np.interp(clipped_spd, [b.min_speed_mps, b.max_speed_mps], [80.0, 255.0]))

    def _read_servo_angles(self) -> Tuple[float, float, bool]:
        has_tilt_feedback = False
        current_pan = 0.0
        current_tilt = 0.0
        if self.comm:
            if hasattr(self.comm, "get_servo_angles"):
                hw_pan, hw_tilt = self.comm.get_servo_angles()
                if hw_pan is not None:
                    current_pan = -hw_pan if CONFIG.hardware.pan_invert else hw_pan
                if hw_tilt is not None:
                    current_tilt = -hw_tilt if CONFIG.hardware.tilt_invert else hw_tilt
                    has_tilt_feedback = True
            else:
                raw_p = float(getattr(self.comm, "pan_angle", 0.0))
                raw_t = float(getattr(self.comm, "tilt_angle", 0.0))
                current_pan = -raw_p if CONFIG.hardware.pan_invert else raw_p
                current_tilt = -raw_t if CONFIG.hardware.tilt_invert else raw_t
        return float(current_pan), float(current_tilt), has_tilt_feedback

    def _prepare_ballistic_targets(self, current_pan: float, current_tilt: float) -> Tuple[float, float]:
        """PRE_AIM oncesi ince yatay pan trimi ve super-elevasyon acisini mandallar."""
        backlash_deg = float(getattr(CONFIG.hardware, "backlash_deg", 0.0))
        half_bl = 0.5 * backlash_deg
        if abs(self.last_err_pan_deg) < 2.0:
            pan_trim = float(np.clip(0.85 * self.last_err_pan_deg, -12.0, 12.0))
        else:
            pan_trim = 0.0
        if backlash_deg > 0.0 and abs(pan_trim) > 0.05:
            desired_pan_out = self._est_pan_out + pan_trim
            needed_pan_cmd = desired_pan_out + math.copysign(half_bl, pan_trim)
            pan_trim = float(np.clip(needed_pan_cmd - self._est_pan_cmd, -12.0, 12.0))
        self.pending_pan_trim_deg = pan_trim
        self._last_synced_rem_pan = pan_trim
        self._applied_pan_trim_deg = 0.0
        self.pan_at_lock = float(current_pan)
        self.tilt_at_lock = float(current_tilt)

        super_elev = self.ballistics.compute_super_elevation(self.target_tilt_offset)
        hw_tilt_max_off = float(CONFIG.hardware.tilt_max_deg - CONFIG.hardware.tilt_center_deg)
        hw_tilt_min_off = float(CONFIG.hardware.tilt_min_deg - CONFIG.hardware.tilt_center_deg)
        if half_bl > 0.0:
            tilt_dir = super_elev - self._est_tilt_out
            if abs(tilt_dir) > 0.05:
                super_elev = float(
                    np.clip(
                        super_elev + math.copysign(half_bl, tilt_dir),
                        hw_tilt_min_off,
                        hw_tilt_max_off,
                    )
                )
        return pan_trim, super_elev

    def trigger_throw(
        self,
        now: float,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    ) -> bool:
        """Operator [Y] yetkisi: PRE_AIM/READY fazinda ARMED'e gecer; bostaysa kilitliyse baslatir."""
        if self.is_estop:
            if log_cb:
                log_cb("[WARN] CANNOT FIRE - E-STOP ACTIVE", (0, 60, 255))
            return False

        if self.engagement.is_active:
            if self.engagement.phase in ("PRE_AIM", "READY") and not self.engagement.is_cancelling:
                if not self.lidar_valid:
                    if log_cb:
                        log_cb("[WARN] CANNOT FIRE - LIDAR RANGE INVALID", (0, 60, 255))
                    return False
                ok, reason = self.engagement.arm(now=now)
                if ok and log_cb:
                    log_cb(f"[AUTH] {reason}", (0, 191, 255))
                return ok
            if log_cb:
                log_cb(f"[WARN] {self.engagement._BUSY_MESSAGE}", (0, 60, 255))
            return False

        if not self.is_locked:
            if log_cb:
                log_cb("[WARN] CANNOT FIRE - CUP NOT LOCKED", (0, 60, 255))
            return False

        if not self.lidar_valid:
            if log_cb:
                log_cb("[WARN] CANNOT FIRE - LIDAR RANGE INVALID", (0, 60, 255))
            return False

        current_pan, current_tilt, _ = self._read_servo_angles()
        pan_trim, super_elev = self._prepare_ballistic_targets(current_pan, current_tilt)
        ok, reason = self.engagement.trigger(
            now=now,
            tilt_at_lock=current_tilt,
            fire_speed=self.target_speed_mps,
            fire_tilt=self.target_tilt_offset,
            super_elevation=super_elev,
            pan_at_lock=current_pan,
            pan_trim_deg=pan_trim,
            moving_mode=False,
        )
        if ok and log_cb:
            log_cb(f"[AUTH] {reason}", (0, 191, 255))
        return ok

    def abort_throw(
        self,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
        now: Optional[float] = None,
    ):
        """[N] Iptal: Volani aninda keser, kilit acisina geri sarar ve yeniden kilit beklemesi kurar."""
        t_now = time.monotonic() if now is None else float(now)
        was_active = self.engagement.is_active
        self.engagement.cancel(now=t_now)
        if self.comm:
            self.comm.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_TRACKING)

        self.lock_counter = 0
        self.is_locked = False
        self.lock_ratio = 0.0
        self.locked_dist_m = None
        self.pending_pan_trim_deg = 0.0
        self._last_synced_rem_pan = 0.0
        if was_active and log_cb:
            log_cb("[ABORT] THROW CANCELLED - FLYWHEEL OFF", (0, 60, 255))

    def toggle_estop(
        self,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    ) -> bool:
        """E-Stop mandalini degistirir ve guvenlik komutunu iletir."""
        self.is_estop = not self.is_estop
        if self.is_estop:
            self.engagement.abort(clear_cooldown=True)
            self.lock_counter = 0
            self.is_locked = False
            self.lock_ratio = 0.0
            self.locked_dist_m = None
            self.pending_pan_trim_deg = 0.0
            self._applied_pan_trim_deg = 0.0
            self._last_synced_rem_pan = 0.0
            self.tracker.reset()
            self.detector.reset()
            self._pan_dir_sign = 0.0
            self._tilt_dir_sign = 0.0
            self._est_pan_cmd = 0.0
            self._est_tilt_cmd = 0.0
            self._est_pan_out = 0.0
            self._est_tilt_out = 0.0
            if self.comm:
                self.comm.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_ESTOP)
                if getattr(self.comm, "is_port_open", False):
                    time.sleep(0.003)
                self.comm.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_ESTOP)
            if log_cb:
                log_cb("[E-STOP] MOTORS HALTED & ZEROED", (0, 60, 255))
        else:
            if self.comm:
                self.comm.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_TRACKING)
            if log_cb:
                log_cb("[E-STOP] DISENGAGED - RESUMING ALIGNMENT", (0, 255, 128))
        return self.is_estop

    def reset(
        self,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    ):
        """Takipci, dedektor EMA kutusu ve kilit sayacini sifirlar."""
        self.tracker.reset()
        self.detector.reset()
        self.engagement.abort(clear_cooldown=True)
        self.lock_counter = 0
        self.is_locked = False
        self.lock_ratio = 0.0
        self.locked_dist_m = None
        self.lidar_valid = False
        self.lidar_strength = 0
        self._lidar_window.clear()
        self.target_lost_counter = 0
        self.last_err_pan_deg = 0.0
        self._pan_dir_sign = 0.0
        self._tilt_dir_sign = 0.0
        self._est_pan_cmd = 0.0
        self._est_tilt_cmd = 0.0
        self._est_pan_out = 0.0
        self._est_tilt_out = 0.0
        self.pending_pan_trim_deg = 0.0
        self._applied_pan_trim_deg = 0.0
        self._last_synced_rem_pan = 0.0
        if log_cb:
            log_cb("[RESET] SYSTEM FILTERS FLUSHED", (255, 215, 0))

    def step(
        self,
        frame: np.ndarray,
        dt: float,
        now: float,
        on_event_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
        on_shot_cb: Optional[Callable[[bool], None]] = None,
    ) -> BasketStatus:
        """Tek bir cevrim adimini calistirir."""
        h, w = frame.shape[:2]
        cx_screen, cy_screen = w // 2, h // 2

        # 1. Telemetri Oku ve Egim Bilgisi (kilitli + tazelik kontrollu)
        current_pan, current_tilt, has_tilt_feedback = self._read_servo_angles()
        self._has_hw_feedback = bool(has_tilt_feedback)
        if has_tilt_feedback:
            self._sync_backlash_observer(current_pan, current_tilt)

        # 2. Kupa Tespiti (YOLOv8, anlik egime gore dinamik agiz perspektif standardizasyonu)
        det: CupDetection = self.detector.detect(frame, tilt_deg=current_tilt)
        det_fresh = det.detected and not getattr(det, "is_coasting", False)

        # 3. Lidar Menzil Kapilama (Pan <= 1.15 deg + 3-kare medyan filtresi)
        cup_offset = CONFIG.cup.cup_center_offset_m
        if self.comm:
            if hasattr(self.comm, "get_luna_data"):
                dist_cm, strength = self.comm.get_luna_data()
            else:
                dist_cm = getattr(self.comm, "distance", 0)
                strength = getattr(self.comm, "strength", 0)
            self.lidar_strength = int(strength)
            raw_dist_m = (dist_cm / 100.0) if dist_cm > 0 else 0.0
            compensated_dist = raw_dist_m + cup_offset if raw_dist_m > 0 else 0.0
            beam_on_cup = (
                det_fresh
                and abs(det.err_pan_deg) < 1.15
                and abs(det.err_tilt_deg) < 1.35
            )
            if beam_on_cup and (CONFIG.cup.lidar_range_min_m <= compensated_dist <= CONFIG.cup.lidar_range_max_m):
                self._lidar_window.append(compensated_dist)
                self.dist_m = float(np.median(self._lidar_window))
                self.last_valid_dist_m = self.dist_m
                self.lidar_valid = True
            else:
                self.dist_m = self.last_valid_dist_m
                if dist_cm <= 0 and not self.is_locked and not self.engagement.is_active:
                    self.lidar_valid = False
        else:
            if not self.engagement.is_active:
                self.lidar_valid = False
            self.lidar_strength = 0

        # 3b. Kilit Kararliligi Kontrolu (Mesafe olcekli acisal tolerans)
        dist_scale = min(1.0, max(0.55, 1.45 / max(1.20, float(self.dist_m))))
        eff_lock_pan_deg = CONFIG.cup.lock_tolerance_pan_deg * dist_scale
        eff_lock_tilt_deg = CONFIG.cup.lock_tolerance_tilt_deg * dist_scale
        if not self.engagement.is_active:
            if self.engagement.is_in_cooldown(now):
                self.lock_counter = 0
                self.is_locked = False
                self.lock_ratio = 0.0
            elif det_fresh:
                self.last_err_pan_deg = float(det.err_pan_deg)
                is_close = (
                    abs(det.err_pan_deg) < eff_lock_pan_deg
                    and abs(det.err_tilt_deg) < eff_lock_tilt_deg
                )
                if is_close:
                    self.lock_counter = min(self.MAX_LOCK_FRAMES, self.lock_counter + 1)
                else:
                    self.lock_counter = max(0, self.lock_counter - 1)
                self.is_locked = (self.lock_counter >= self.MAX_LOCK_FRAMES)
                self.lock_ratio = float(self.lock_counter) / float(self.MAX_LOCK_FRAMES)
            else:
                self.lock_counter = max(0, self.lock_counter - 2)
                self.is_locked = (self.lock_counter >= self.MAX_LOCK_FRAMES)
                self.lock_ratio = float(self.lock_counter) / float(self.MAX_LOCK_FRAMES)

        # Kilit anindaki mesafeyi dondur (Menzil Kilit Mandal / Range Latch)
        if self.is_locked or self.engagement.is_active:
            if self.locked_dist_m is None:
                self.locked_dist_m = self.dist_m
            self.dist_m = self.locked_dist_m
        else:
            self.locked_dist_m = None

        # 4. Model 2 (RLBallistics) Balistik Cikarim (CAD v10 3B namlu ucu kinematigi)
        if not self.engagement.is_active:
            err_t_now = float(det.err_tilt_deg) if det.detected else 0.0
            est_cam_tilt = float(self._est_tilt_out) if has_tilt_feedback else float(current_tilt)
            d_flight, delta_z_m = compute_basket_3d_geometry(
                self.dist_m,
                est_cam_tilt,
                err_tilt_deg=err_t_now,
                target_tilt_hint_deg=self.target_tilt_offset,
            )
            launch_params = self.ballistics.compute_launch_parameters(d_flight, delta_z_m=delta_z_m)
            d_flight_ref, delta_z_ref = compute_basket_3d_geometry(
                self.dist_m,
                est_cam_tilt,
                err_tilt_deg=err_t_now,
                target_tilt_hint_deg=launch_params.tilt_offset_deg,
            )
            if abs(d_flight_ref - d_flight) > 1e-4 or abs(delta_z_ref - delta_z_m) > 1e-4:
                launch_params = self.ballistics.compute_launch_parameters(d_flight_ref, delta_z_m=delta_z_ref)
            self.target_tilt_offset = launch_params.tilt_offset_deg
            self.target_speed_mps = launch_params.speed_mps

        # Otomatik IDLE -> PRE_AIM gecisi (kilit + gecerli LiDAR + engel yok)
        if (
            not self.is_estop
            and not self.engagement.is_active
            and self.is_locked
            and self.lidar_valid
            and not self.engagement.is_in_cooldown(now)
        ):
            pan_trim, super_elev = self._prepare_ballistic_targets(current_pan, current_tilt)
            ok, msg = self.engagement.begin_pre_aim(
                now=now,
                tilt_at_lock=current_tilt,
                fire_speed=self.target_speed_mps,
                fire_tilt=self.target_tilt_offset,
                super_elevation=super_elev,
                pan_at_lock=current_pan,
                pan_trim_deg=pan_trim,
                moving_mode=False,
            )
            if ok and on_event_cb:
                on_event_cb(f"[PRE-AIM] {msg}", (0, 215, 255))

        # 5. Hareket ve Atis Yonetimi
        if self.is_estop:
            if self.comm:
                self.comm.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_ESTOP)

        elif self.engagement.is_active:
            if abs(self.pending_pan_trim_deg - self._last_synced_rem_pan) > 1e-6:
                self.engagement.remaining_pan_trim_deg = float(self.pending_pan_trim_deg)

            prev_phase = self.engagement.phase
            step: EngagementStep = self.engagement.update(
                now=now,
                current_tilt=current_tilt,
                dt=dt,
                has_tilt_feedback=has_tilt_feedback,
            )
            self.pending_pan_trim_deg = self.engagement.remaining_pan_trim_deg
            self._last_synced_rem_pan = self.pending_pan_trim_deg
            self._applied_pan_trim_deg = self.engagement._applied_pan_trim_deg

            if prev_phase == "PRE_AIM" and step.phase == "READY" and on_event_cb:
                on_event_cb("[READY] BALLISTIC POSE REACHED - [Y] FIRE / [N] CANCEL (FLYWHEEL OFF)", (0, 255, 128))

            if step.just_fired:
                if on_event_cb:
                    on_event_cb(
                        f"[THROW] DART FIRED ({step.active_fire_speed:.1f} M/S @ +{step.applied_super_elevation:.1f} DEG)",
                        (0, 255, 128)
                    )
                if on_shot_cb:
                    on_shot_cb(True)

            if step.is_finished:
                self.tracker.reset()
                self.locked_dist_m = None
                self.lock_counter = 0
                self.is_locked = False
                self.lock_ratio = 0.0
                self.pending_pan_trim_deg = 0.0
                self._last_synced_rem_pan = 0.0
                self._applied_pan_trim_deg = 0.0
                if on_event_cb:
                    msg_done = (
                        "[SYS] CANCELLED & UNWOUND - RESUMING TRACKING"
                        if step.was_cancelled
                        else "[SYS] RECOVERED - READY FOR NEXT THROW"
                    )
                    on_event_cb(msg_done, (255, 215, 0))

            self._update_gear_dir(step.step_pan, step.step_tilt)
            if self.comm:
                active_spd = step.active_fire_speed
                spd_pwm = self.compute_flywheel_pwm(active_spd) if step.cmd_state in (STATE_LOCKED, STATE_FIRING) else 0.0
                eff_step_pan = -step.step_pan if CONFIG.hardware.pan_invert else step.step_pan
                eff_step_tilt = -step.step_tilt if CONFIG.hardware.tilt_invert else step.step_tilt
                self.comm.send_command(eff_step_pan, eff_step_tilt, speed_pwm=spd_pwm, state=step.cmd_state)

        else:
            # Normal Takip Modu
            if det.detected:
                self.target_lost_counter = 0
                cx, cy = det.center_px
                d_pan, d_tilt, _ = self.tracker.compute(
                    cx=float(cx),
                    cy=float(cy),
                    center_x=float(cx_screen),
                    center_y=float(cy_screen),
                    screen_w=float(w),
                    screen_h=float(h),
                    distance_m=float(self.dist_m),
                    dt=float(dt)
                )
                self._update_gear_dir(d_pan, d_tilt)
                eff_pan = -d_pan if CONFIG.hardware.pan_invert else d_pan
                eff_tilt = -d_tilt if CONFIG.hardware.tilt_invert else d_tilt
                if self.comm:
                    self.comm.send_command(eff_pan, eff_tilt, speed_pwm=0.0, state=STATE_TRACKING)
            else:
                self.target_lost_counter += 1
                if self.target_lost_counter >= 10:
                    self.tracker.on_target_lost()
                if self.comm:
                    self.comm.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_TRACKING)

        disp_speed = self.engagement.active_fire_speed if self.engagement.is_active else self.target_speed_mps
        disp_tilt = (
            self.engagement.applied_super_elevation
            if self.engagement.is_active
            else self.ballistics.compute_super_elevation(self.target_tilt_offset)
        )
        eng_phase = self.engagement.phase if (self.engagement.is_active and self.engagement.phase) else "IDLE"
        is_ready = bool(self.engagement.is_active and self.engagement.phase == "READY")
        is_armed = bool(self.engagement.is_active and self.engagement.phase == "ARMED")
        is_firing_status = bool(
            self.engagement.is_active
            and self.engagement.phase in ("ARMED", "FIRING", "RECOVER")
            and not self.engagement.is_cancelling
        )

        return BasketStatus(
            cup_detected=det.detected,
            bbox=det.bbox if det.detected else None,
            confidence=det.confidence if det.detected else 0.0,
            distance_m=self.dist_m,
            err_pan_deg=det.err_pan_deg if det.detected else 0.0,
            err_tilt_deg=det.err_tilt_deg if det.detected else 0.0,
            is_locked=self.is_locked,
            firing=is_firing_status,
            is_estop=self.is_estop,
            lock_ratio=self.lock_ratio,
            speed_mps=disp_speed,
            tilt_offset_deg=disp_tilt,
            center_px=det.center_px if det.detected else None,
            lidar_valid=self.lidar_valid,
            lidar_strength=self.lidar_strength,
            eng_phase=eng_phase,
            is_ready=is_ready,
            is_armed=is_armed,
        )
