"""
================================================================================
MODUL: BASKET CHALLENGE SISTEM ORKESTRATORU (BASKET MANAGER)
================================================================================
turret_fcs projesindeki FCSManager mimarisini birebir ornek alan bu yonetici sinif,
Hedef Tespiti (YOLOv8), LiDAR Menzil Kapilama, Kilit Kararliligi, Balistik AI Cikarimi
ve Atis Angajman Durum Makinesini tek bir merkezde koordine eder.
================================================================================
"""

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, Callable
import numpy as np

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
        self.pending_pan_trim_deg = 0.0

    def compute_flywheel_pwm(self, speed_mps: float) -> float:
        """FF-180 + TB6612FNG firlatma hizi (m/s) -> 20 kHz PWM duty (80 - 255) eslemesi."""
        b = CONFIG.ballistics
        clipped_spd = float(np.clip(speed_mps, b.min_speed_mps, b.max_speed_mps))
        return float(np.interp(clipped_spd, [b.min_speed_mps, b.max_speed_mps], [80.0, 255.0]))

    def trigger_throw(
        self,
        now: float,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    ) -> bool:
        """Kilitli durumdaysa atis sekansini baslatir."""
        if self.is_estop:
            if log_cb:
                log_cb("[WARN] CANNOT FIRE - E-STOP ACTIVE", (0, 60, 255))
            return False

        if not self.is_locked:
            if log_cb:
                log_cb("[WARN] CANNOT FIRE - CUP NOT LOCKED", (0, 60, 255))
            return False

        if not self.lidar_valid:
            if log_cb:
                log_cb("[WARN] CANNOT FIRE - LIDAR RANGE INVALID", (0, 60, 255))
            return False

        # Tetik aninda kameradaki kalan ince yatay (pan) hatasini spin-up suresinde sifirlamak uzere mandalla (sensor gerektirmez)
        if abs(self.last_err_pan_deg) < 2.0:
            self.pending_pan_trim_deg = float(
                np.clip(0.85 * self.last_err_pan_deg, -CONFIG.hardware.max_step_deg, CONFIG.hardware.max_step_deg)
            )
        else:
            self.pending_pan_trim_deg = 0.0

        current_tilt = 0.0
        if self.comm:
            if hasattr(self.comm, "get_servo_angles"):
                _, hw_tilt = self.comm.get_servo_angles()
                if hw_tilt is not None:
                    current_tilt = -hw_tilt if CONFIG.hardware.tilt_invert else hw_tilt
            else:
                raw_t = float(getattr(self.comm, "tilt_angle", 0.0))
                current_tilt = -raw_t if CONFIG.hardware.tilt_invert else raw_t
        super_elev = self.ballistics.compute_super_elevation(self.target_tilt_offset)
        half_bl = 0.5 * float(getattr(CONFIG.hardware, "backlash_deg", 0.0))
        if half_bl > 0.0:
            if super_elev > current_tilt + 0.5:
                super_elev = min(40.0, super_elev + half_bl)
            elif super_elev < current_tilt - 0.5:
                super_elev = max(CONFIG.rl.tilt_offset_min_deg, super_elev - half_bl)

        ok, reason = self.engagement.trigger(
            now=now,
            tilt_at_lock=current_tilt,
            fire_speed=self.target_speed_mps,
            fire_tilt=self.target_tilt_offset,
            super_elevation=super_elev,
        )
        if ok and log_cb:
            log_cb(f"[AUTH] {reason}", (0, 191, 255))
        return ok

    def abort_throw(
        self,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    ):
        """Atisi derhal iptal eder."""
        if self.engagement.is_active:
            self.engagement.abort()
            if log_cb:
                log_cb("[ABORT] THROW CANCELLED", (0, 60, 255))

    def toggle_estop(
        self,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    ) -> bool:
        """E-Stop mandalini degistirir ve guvenlik komutunu iletir."""
        self.is_estop = not self.is_estop
        if self.is_estop:
            self.abort_throw()
            if self.comm:
                self.comm.send_command(0.0, 0.0, state=STATE_ESTOP)
                if getattr(self.comm, "is_port_open", False):
                    time.sleep(0.003)
                self.comm.send_command(0.0, 0.0, state=STATE_ESTOP)
            if log_cb:
                log_cb("[E-STOP] MOTORS HALTED & ZEROED", (0, 60, 255))
        else:
            if self.comm:
                self.comm.send_command(0.0, 0.0, state=STATE_TRACKING)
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
        self.lock_counter = 0
        self.is_locked = False
        self.lock_ratio = 0.0
        self.locked_dist_m = None
        self.lidar_valid = False
        self.lidar_strength = 0
        self._lidar_window.clear()
        self.target_lost_counter = 0
        self.last_err_pan_deg = 0.0
        self.pending_pan_trim_deg = 0.0
        self.abort_throw()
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
        has_tilt_feedback = False
        current_tilt = 0.0
        if self.comm:
            if hasattr(self.comm, "get_servo_angles"):
                _, hw_tilt = self.comm.get_servo_angles()
                if hw_tilt is not None:
                    current_tilt = -hw_tilt if CONFIG.hardware.tilt_invert else hw_tilt
                    has_tilt_feedback = True
            else:
                raw_t = float(getattr(self.comm, "tilt_angle", 0.0))
                current_tilt = -raw_t if CONFIG.hardware.tilt_invert else raw_t

        # 2. Kupa Tespiti (YOLOv8, anlik egime gore dinamik agiz perspektif standardizasyonu)
        det: CupDetection = self.detector.detect(frame, tilt_deg=current_tilt)
        det_fresh = det.detected and not getattr(det, "is_coasting", False)

        # 3. Lidar Menzil Kapilama (Pan <= 3.0 deg + 3-kare medyan filtresi)
        # LiDAR taret merkezinden 5.5cm onde, kupa on yuzu ise merkezinden 4.5cm ondedir.
        # Kupa merkez mesafesi = raw_dist_m + 0.10m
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
                if dist_cm <= 0 and not self.is_locked:
                    self.lidar_valid = False
        else:
            self.lidar_valid = False
            self.lidar_strength = 0

        # 3. Kilit Kararliligi Kontrolu (Mesafe olcekli acisal tolerans; harici sensor gerektirmez)
        dist_scale = min(1.0, max(0.55, 1.45 / max(1.20, float(self.dist_m))))
        eff_lock_pan_deg = CONFIG.cup.lock_tolerance_pan_deg * dist_scale
        eff_lock_tilt_deg = CONFIG.cup.lock_tolerance_tilt_deg * dist_scale
        if det_fresh:
            self.last_err_pan_deg = float(det.err_pan_deg)
            is_close = (
                abs(det.err_pan_deg) < eff_lock_pan_deg
                and abs(det.err_tilt_deg) < eff_lock_tilt_deg
            )
            if is_close:
                self.lock_counter = min(self.MAX_LOCK_FRAMES, self.lock_counter + 1)
            else:
                self.lock_counter = max(0, self.lock_counter - 1)
        else:
            self.lock_counter = max(0, self.lock_counter - 2)

        self.is_locked = (self.lock_counter >= self.MAX_LOCK_FRAMES)
        self.lock_ratio = float(self.lock_counter) / float(self.MAX_LOCK_FRAMES)

        # Kilit anindaki mesafeyi dondur (Menzil Kilit Mandal / Range Latch)
        if self.is_locked:
            if self.locked_dist_m is None:
                self.locked_dist_m = self.dist_m
            self.dist_m = self.locked_dist_m
        elif not self.engagement.is_active:
            self.locked_dist_m = None

        # 4. Model 2 (RLBallistics) Balistik Cikarim (CAD v10 3B namlu ucu kinematigi)
        if not self.engagement.is_active:
            err_t_now = float(det.err_tilt_deg) if det.detected else 0.0
            d_flight, delta_z_m = compute_basket_3d_geometry(
                self.dist_m,
                current_tilt,
                err_tilt_deg=err_t_now,
                target_tilt_hint_deg=self.target_tilt_offset,
            )
            launch_params = self.ballistics.compute_launch_parameters(d_flight, delta_z_m=delta_z_m)
            d_flight_ref, delta_z_ref = compute_basket_3d_geometry(
                self.dist_m,
                current_tilt,
                err_tilt_deg=err_t_now,
                target_tilt_hint_deg=launch_params.tilt_offset_deg,
            )
            if abs(d_flight_ref - d_flight) > 1e-4 or abs(delta_z_ref - delta_z_m) > 1e-4:
                launch_params = self.ballistics.compute_launch_parameters(d_flight_ref, delta_z_m=delta_z_ref)
            self.target_tilt_offset = launch_params.tilt_offset_deg
            self.target_speed_mps = launch_params.speed_mps

        # 5. Hareket ve Atis Yonetimi
        if self.is_estop:
            if self.comm:
                self.comm.send_command(0.0, 0.0, state=STATE_ESTOP)

        elif self.engagement.is_active:
            step: EngagementStep = self.engagement.update(
                now=now,
                current_tilt=current_tilt,
                dt=dt,
                has_tilt_feedback=has_tilt_feedback,
            )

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
                if on_event_cb:
                    on_event_cb("[SYS] RECOVERED - READY FOR NEXT THROW", (255, 215, 0))

            pan_trim = self.pending_pan_trim_deg
            self.pending_pan_trim_deg = 0.0
            if self.comm:
                active_spd = step.active_fire_speed
                spd_pwm = self.compute_flywheel_pwm(active_spd) if step.cmd_state in (STATE_LOCKED, STATE_FIRING) else 0.0
                eff_step_pan = -pan_trim if CONFIG.hardware.pan_invert else pan_trim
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

        return BasketStatus(
            cup_detected=det.detected,
            bbox=det.bbox if det.detected else None,
            confidence=det.confidence if det.detected else 0.0,
            distance_m=self.dist_m,
            err_pan_deg=det.err_pan_deg if det.detected else 0.0,
            err_tilt_deg=det.err_tilt_deg if det.detected else 0.0,
            is_locked=self.is_locked,
            firing=self.engagement.is_active,
            is_estop=self.is_estop,
            lock_ratio=self.lock_ratio,
            speed_mps=disp_speed,
            tilt_offset_deg=disp_tilt,
            center_px=det.center_px if det.detected else None,
            lidar_valid=self.lidar_valid,
            lidar_strength=self.lidar_strength,
        )

