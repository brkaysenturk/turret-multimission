"""
================================================================================
MODUL: DART CHALLENGE SISTEM ORKESTRATORU (DART MANAGER)
================================================================================
Hedef Tespiti (DartDetector), LiDAR Menzil Kapilama, Kilit Kararliligi,
Saf RL Balistik Cozucu (RLBallistics), Otomatik On-Konumlandirmali
Angajman Durum Makinesi (IDLE -> PRE_AIM -> READY -> ARMED -> FIRING -> RECOVER),
sanal nisangah (virtual-reticle) ofset donusumu ve atis sonrasi darbe okumasini
tek merkezde koordine eder.
================================================================================
"""

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import numpy as np

from turret_core.geometry import apply_centered_backlash
from turret_dart.config import CONFIG
from turret_dart.dartboard_targets import (
    DartTargetSpec,
    PRESET_TARGETS,
    parse_target_spec,
    score_board_impact_2d,
    target_offset_to_pixel,
    target_spec_radius_m,
)
from turret_dart.protocol import STATE_TRACKING, STATE_LOCKED, STATE_FIRING, STATE_ESTOP
from turret_dart.yolo.dart_detector import DartDetector, DartDetection
from turret_dart.rl_fire import compute_shot_uncertainty
from turret_dart.rl_tracker import RLTracker
from turret_dart.rl_ballistics import RLBallistics, compute_dart_3d_geometry
from turret_dart.engagement import DartEngagement, EngagementStep
from turret_dart.dart_comm import FCSCommunicator


@dataclass
class DartStatus:
    """HUD ve istemciler icin anlik sistem durumu."""
    board_detected: bool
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
    last_score: int = 0
    total_score: int = 0
    last_ring: str = "STANDBY"
    target_label: str = "BULL"
    wind_mps: float = 0.0
    pan_trim_deg: float = 0.0
    tilt_trim_deg: float = 0.0
    lidar_valid: bool = False
    lidar_strength: int = 0
    eng_phase: str = "IDLE"
    is_ready: bool = False
    is_armed: bool = False


class DartManager:
    """Dart tahtasi gorevinin tum karar ve kontrol dongusunu yoneten orkestrator."""

    def __init__(
        self,
        comm: Optional[FCSCommunicator] = None,
        detector: Optional[DartDetector] = None,
        tracker: Optional[RLTracker] = None,
        ballistics: Optional[RLBallistics] = None,
        engagement: Optional[DartEngagement] = None,
        moving_target_mode: Optional[bool] = None,
    ):
        self.comm = comm or FCSCommunicator(
            port=CONFIG.hardware.manual_port,
            baudrate=CONFIG.hardware.baudrate,
        )
        self.detector = detector or DartDetector()
        self.tracker = tracker or RLTracker()
        self.ballistics = ballistics or RLBallistics()
        self.engagement = engagement or DartEngagement()
        self._moving_override: Optional[bool] = (
            None if moving_target_mode is None else bool(moving_target_mode)
        )
        self.moving_target_mode = bool(moving_target_mode) if moving_target_mode is not None else False

        # Sistem durum degiskenleri
        self.is_estop = False
        self.lock_counter = 0
        self.MAX_LOCK_FRAMES = CONFIG.board.lock_threshold_frames
        self.is_locked = False
        self.lock_ratio = 0.0

        self.last_valid_dist_m = CONFIG.board.nominal_distance_m
        self.dist_m = CONFIG.board.nominal_distance_m
        self.lidar_valid = False
        self.lidar_strength = 0
        self._lidar_window: deque = deque(maxlen=3)
        self.locked_dist_m: Optional[float] = None
        self.target_speed_mps = CONFIG.ballistics.default_speed_mps
        self.target_tilt_offset = 2.0
        self.target_lost_counter = 0
        self.last_err_pan_deg = 0.0
        self.pending_pan_trim_deg = 0.0
        self._applied_pan_trim_deg = 0.0
        self._last_synced_rem_pan = 0.0
        self._pan_dir_sign = 0.0
        self._tilt_dir_sign = 0.0
        self.pan_at_lock = 0.0
        self.tilt_at_lock = 0.0
        self.los_tilt_at_lock = 0.0
        self._est_pan_cmd = 0.0
        self._est_tilt_cmd = 0.0
        self._est_pan_out = 0.0
        self._est_tilt_out = 0.0
        self._has_hw_feedback = False

        # Hedef dilim ve ruzgar telemetrisi
        self.target_spec: DartTargetSpec = PRESET_TARGETS[1]  # Varsayilan: BULL (50)
        self.wind_mps: float = 0.0

        # Skor & atis sonrasi geri bildirim durumu
        self.last_score = 0
        self.total_score = 0
        self.last_ring = "STANDBY"
        self._last_locked_frame: Optional[np.ndarray] = None
        self._last_locked_bbox: Optional[Tuple[int, int, int, int]] = None
        self._last_locked_center: Optional[Tuple[int, int]] = None
        self.pre_shot_frame: Optional[np.ndarray] = None
        self.pre_shot_bbox: Optional[Tuple[int, int, int, int]] = None
        self.pre_shot_center: Optional[Tuple[int, int]] = None
        self.shot_dist_m = CONFIG.board.nominal_distance_m
        self._last_horiz_dist_m = CONFIG.board.nominal_distance_m
        self._post_impact_ready_time: Optional[float] = None
        self._post_impact_event_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None
        self._post_impact_shot_cb: Optional[Callable[[int, str], None]] = None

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

    def set_moving_target_mode(self, enabled: Optional[bool]) -> None:
        """Hareketli/donen hedef takip modunu acar/kapatir (None -> otomatik algilama)."""
        if enabled is None:
            self._moving_override = None
            auto_rot = bool(getattr(self.tracker, "is_rotating_mode", False))
            self.moving_target_mode = auto_rot
        else:
            self._moving_override = bool(enabled)
            self.moving_target_mode = bool(enabled)
        if self.engagement.is_active and self.engagement.phase in ("PRE_AIM", "READY", "ARMED"):
            self.engagement.moving_mode = self.moving_target_mode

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

    def _prepare_ballistic_targets(
        self,
        current_pan: float,
        current_tilt: float,
        err_tilt_deg: float = 0.0,
        frame: Optional[np.ndarray] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        center_px: Optional[Tuple[int, int]] = None,
    ) -> Tuple[float, float]:
        """PRE_AIM oncesi kilit karesi, pan trimi ve super-elevasyon hedeflerini mandallar."""
        wind_pan_trim = self.ballistics.compute_pan_trim_deg(
            dist_m=self._last_horiz_dist_m,
            speed_mps=self.target_speed_mps,
            external_wind_mps=self.wind_mps,
        )
        backlash_deg = float(getattr(CONFIG.hardware, "backlash_deg", 0.0))
        half_bl = 0.5 * backlash_deg
        if self.moving_target_mode:
            pan_trim = float(np.clip(wind_pan_trim, -12.0, 12.0))
        elif abs(self.last_err_pan_deg) < 2.0:
            pan_trim = float(np.clip(0.85 * self.last_err_pan_deg + wind_pan_trim, -12.0, 12.0))
        else:
            pan_trim = float(np.clip(wind_pan_trim, -12.0, 12.0))

        if (not self.moving_target_mode) and backlash_deg > 0.0 and abs(pan_trim) > 0.05:
            desired_pan_out = self._est_pan_out + pan_trim
            needed_pan_cmd = desired_pan_out + math.copysign(half_bl, pan_trim)
            pan_trim = float(np.clip(needed_pan_cmd - self._est_pan_cmd, -12.0, 12.0))

        self.pending_pan_trim_deg = pan_trim
        self._last_synced_rem_pan = pan_trim
        self._applied_pan_trim_deg = 0.0
        self.pan_at_lock = float(current_pan)
        self.tilt_at_lock = float(current_tilt)
        self.los_tilt_at_lock = float(current_tilt) + float(err_tilt_deg)

        if self._last_locked_frame is not None:
            self.pre_shot_frame = self._last_locked_frame
        elif frame is not None:
            self.pre_shot_frame = frame.copy()
        self.pre_shot_bbox = self._last_locked_bbox if self._last_locked_bbox is not None else bbox
        self.pre_shot_center = self._last_locked_center if self._last_locked_center is not None else center_px
        self.shot_dist_m = self._last_horiz_dist_m
        self._post_impact_ready_time = None

        super_elev = self.ballistics.compute_super_elevation(self.target_tilt_offset)
        half_bl = 0.5 * float(getattr(CONFIG.hardware, "backlash_deg", 0.0))
        if half_bl > 0.0:
            tilt_dir = super_elev - self._est_tilt_out
            if abs(tilt_dir) > 0.05:
                super_elev = float(
                    np.clip(
                        super_elev + math.copysign(half_bl, tilt_dir),
                        CONFIG.rl.tilt_offset_min_deg,
                        CONFIG.rl.tilt_offset_max_deg,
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
                log_cb("[WARN] CANNOT FIRE - BOARD NOT LOCKED", (0, 60, 255))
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
            moving_mode=self.moving_target_mode,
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

        self.pre_shot_frame = None
        self.pre_shot_bbox = None
        self.pre_shot_center = None
        self._post_impact_ready_time = None
        self._post_impact_event_cb = None
        self._post_impact_shot_cb = None
        self.lock_counter = 0
        self.is_locked = False
        self.lock_ratio = 0.0
        self.locked_dist_m = None
        self.pending_pan_trim_deg = 0.0
        self._last_synced_rem_pan = 0.0
        if was_active and log_cb:
            log_cb("[ABORT] SHOT CANCELLED - FLYWHEEL OFF", (0, 60, 255))

    def toggle_estop(
        self,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    ) -> bool:
        """E-Stop mandalini degistirir ve guvenlik komutunu iletir."""
        self.is_estop = not self.is_estop
        if self.is_estop:
            self.engagement.abort(clear_cooldown=True)
            self.pre_shot_frame = None
            self.pre_shot_bbox = None
            self.pre_shot_center = None
            self._post_impact_ready_time = None
            self._post_impact_event_cb = None
            self._post_impact_shot_cb = None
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

    def set_target_spec(
        self,
        spec: str,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Klavyeden girilen hedef puan/dilimi (BULL, T20, D16, 60 vb.) aktif hedef yapar."""
        if self.engagement.is_active and self.engagement.phase == "FIRING":
            if log_cb:
                log_cb("[WARN] CANNOT SWITCH TARGET WHILE FIRING", (0, 60, 255))
            return False
        parsed = parse_target_spec(spec)
        if parsed is None:
            if log_cb:
                log_cb(f"[WARN] INVALID TARGET SPEC: {spec}", (0, 60, 255))
            return False
        self.target_spec = parsed
        self.ballistics.reset_feedback()
        if hasattr(self.tracker, "reset_motion_detector"):
            self.tracker.reset_motion_detector()
        if self.engagement.is_active:
            t_now = time.monotonic() if now is None else float(now)
            self.engagement.cancel(now=t_now)
            if self.comm:
                self.comm.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_TRACKING)
        self.pending_pan_trim_deg = 0.0
        self._last_synced_rem_pan = 0.0
        self.lock_counter = 0
        self.is_locked = False
        self.lock_ratio = 0.0
        self.locked_dist_m = None
        if log_cb:
            log_cb(
                f"[TARGET] {parsed.label} ({parsed.expected_points} PTS | dx={parsed.dx_m*100:+.1f}cm dz={parsed.dz_m*100:+.1f}cm)",
                (255, 215, 0),
            )
        return True

    def set_wind(
        self,
        wind_mps: float,
        now: Optional[float] = None,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    ) -> bool:
        """Yanal ruzgar hizini gunceller; aktif PRE_AIM/READY plani varsa guvenli geri sarar."""
        if self.engagement.is_active and self.engagement.phase == "FIRING":
            if log_cb:
                log_cb("[WARN] CANNOT CHANGE WIND WHILE FIRING", (0, 60, 255))
            return False
        self.wind_mps = float(np.clip(round(float(wind_mps), 2), -3.0, 3.0))
        if hasattr(self.ballistics, "reset_wind_feedback"):
            self.ballistics.reset_wind_feedback()
        if self.engagement.is_active and self.engagement.phase in ("PRE_AIM", "READY", "ARMED") and not self.engagement.is_cancelling:
            t_now = time.monotonic() if now is None else float(now)
            self.engagement.cancel(now=t_now)
            if self.comm:
                self.comm.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_TRACKING)
            self.pending_pan_trim_deg = 0.0
            self._last_synced_rem_pan = 0.0
            self.lock_counter = 0
            self.is_locked = False
            self.lock_ratio = 0.0
        if log_cb:
            if abs(self.wind_mps) < 1e-6:
                log_cb("[WIND] CROSSWIND: 0.0 m/s (CALM)", (180, 180, 180))
            else:
                log_cb(f"[WIND] CROSSWIND: {self.wind_mps:+.1f} m/s", (0, 191, 255))
        return True

    def reset(
        self,
        log_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    ):
        """Takipci, dedektor EMA kutusu, geri bildirim ve kilit sayacini sifirlar."""
        self.tracker.reset()
        self.detector.reset()
        self.ballistics.reset_feedback()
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
        self.pending_pan_trim_deg = 0.0
        self._applied_pan_trim_deg = 0.0
        self._last_synced_rem_pan = 0.0
        self._pan_dir_sign = 0.0
        self._tilt_dir_sign = 0.0
        self._est_pan_cmd = 0.0
        self._est_tilt_cmd = 0.0
        self._est_pan_out = 0.0
        self._est_tilt_out = 0.0
        self.pre_shot_frame = None
        self.pre_shot_bbox = None
        self.pre_shot_center = None
        self._post_impact_ready_time = None
        self._post_impact_event_cb = None
        self._post_impact_shot_cb = None
        if log_cb:
            log_cb("[RESET] SYSTEM FILTERS & FEEDBACK FLUSHED", (255, 215, 0))

    def step(
        self,
        frame: np.ndarray,
        dt: float,
        now: float,
        on_event_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
        on_shot_cb: Optional[Callable[[int, str], None]] = None,
    ) -> DartStatus:
        """Tek bir cevrim adimini calistirir."""
        h, w = frame.shape[:2]
        cx_screen, cy_screen = w // 2, h // 2

        current_pan, current_tilt, has_tilt_feedback = self._read_servo_angles()
        self._has_hw_feedback = bool(has_tilt_feedback)
        if has_tilt_feedback:
            self._sync_backlash_observer(current_pan, current_tilt)

        det: DartDetection = self.detector.detect(frame, tilt_deg=current_tilt)
        det_fresh = det.detected and not getattr(det, "is_coasting", False)

        # Secilen hedef dilimin (BULL, T20, D16 vb.) piksel ve acisal hata hesabi (dinamik focal + yukari pozitif)
        aim_px = det.center_px
        err_pan_deg = float(det.err_pan_deg)
        err_tilt_deg = float(det.err_tilt_deg)
        if det.detected and det.bbox is not None and (abs(self.target_spec.dx_m) > 1e-5 or abs(self.target_spec.dz_m) > 1e-5):
            aim_px = target_offset_to_pixel(det.bbox, det.center_px, self.target_spec.dx_m, self.target_spec.dz_m)
            fx = CONFIG.camera.compute_fx(w)
            fy = CONFIG.camera.compute_fy(h)
            err_pan_deg = math.degrees(math.atan((aim_px[0] - cx_screen) / max(1.0, fx)))
            err_tilt_deg = math.degrees(math.atan(-(aim_px[1] - cy_screen) / max(1.0, fy)))

        if det.detected and hasattr(self.tracker, "update_target_motion"):
            board_r_px = float(getattr(det, "board_radius_px", 0.0) or 0.0)
            if board_r_px <= 1.0 and det.bbox is not None:
                board_r_px = 0.5 * max(1.0, float(det.bbox[2] - det.bbox[0]), float(det.bbox[3] - det.bbox[1]))
            rot_detected = bool(
                self.tracker.update_target_motion(
                    aim_px=aim_px,
                    board_center_px=det.center_px,
                    board_radius_px=board_r_px,
                    dt=dt,
                )
            )
            if self._moving_override is None:
                self.moving_target_mode = rot_detected
                if self.engagement.is_active and self.engagement.phase in ("PRE_AIM", "READY", "ARMED"):
                    self.engagement.moving_mode = self.moving_target_mode

        # Lidar Menzil Kapilama (Pan <= 2.5 deg + 3-kare medyan filtresi)
        board_offset = CONFIG.board.board_surface_offset_m
        if self.comm:
            if hasattr(self.comm, "get_luna_data"):
                dist_cm, strength = self.comm.get_luna_data()
            else:
                dist_cm = getattr(self.comm, "distance", 0)
                strength = getattr(self.comm, "strength", 0)
            self.lidar_strength = int(strength)
            raw_dist_m = (dist_cm / 100.0) if dist_cm > 0 else 0.0
            compensated_dist = raw_dist_m + board_offset if raw_dist_m > 0 else 0.0
            beam_on_board = (
                det_fresh
                and abs(err_pan_deg) < 2.5
                and abs(err_tilt_deg) < 2.5
            )
            if beam_on_board and (CONFIG.board.lidar_range_min_m <= compensated_dist <= CONFIG.board.lidar_range_max_m):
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

        # RECOVER donusu sonrasi ~150 ms mekanik oturma beklemesi bitince darbe/puan okumasini gerceklestir
        if (
            not self.engagement.is_active
            and self._post_impact_ready_time is not None
            and now >= self._post_impact_ready_time
        ):
            if self.pre_shot_frame is not None and self.pre_shot_bbox is not None:
                impact = self.detector.detect_impact(
                    self.pre_shot_frame,
                    frame,
                    self.pre_shot_bbox,
                    bullseye_px=self.pre_shot_center,
                    post_bullseye_px=(det.center_px if det.detected else None),
                )
                if impact.hit_detected:
                    hit_score, hit_ring = score_board_impact_2d(impact.dx_m, impact.dy_m)
                    self.last_score = hit_score
                    self.total_score += hit_score
                    self.last_ring = hit_ring
                    self.ballistics.record_shot_feedback(
                        impact.dy_m - self.target_spec.dz_m,
                        self.shot_dist_m,
                        horizontal_err_m=(impact.dx_m - self.target_spec.dx_m),
                        speed_mps=self.engagement.active_fire_speed,
                        external_wind_mps=self.wind_mps,
                    )
                    target_err_m = math.hypot(
                        impact.dx_m - self.target_spec.dx_m,
                        impact.dy_m - self.target_spec.dz_m,
                    )
                    cb_shot = on_shot_cb or self._post_impact_shot_cb
                    cb_evt = on_event_cb or self._post_impact_event_cb
                    if cb_shot:
                        cb_shot(hit_score, hit_ring)
                    if cb_evt:
                        cb_evt(
                            f"[SCORE] {hit_ring}: +{hit_score} PTS (tgt {self.target_spec.label} | err {target_err_m*100:.1f} cm)",
                            (0, 255, 128) if hit_score >= 25 else (255, 215, 0),
                        )
            self.pre_shot_frame = None
            self.pre_shot_bbox = None
            self.pre_shot_center = None
            self._post_impact_ready_time = None
            self._post_impact_event_cb = None
            self._post_impact_shot_cb = None

        # Kilit Kararliligi Kontrolu (angajman veya darbe-okuma beklemesi sirasinda sifirlanir/korunur)
        dist_scale = min(1.0, max(0.55, 1.50 / max(1.20, float(self.dist_m))))
        eff_lock_pan_deg = CONFIG.board.lock_tolerance_pan_deg * dist_scale
        eff_lock_tilt_deg = CONFIG.board.lock_tolerance_tilt_deg * dist_scale
        if not self.engagement.is_active:
            if (self._post_impact_ready_time is not None) or self.engagement.is_in_cooldown(now):
                self.lock_counter = 0
                self.is_locked = False
                self.lock_ratio = 0.0
            elif det_fresh:
                self.last_err_pan_deg = err_pan_deg
                is_close = (
                    abs(err_pan_deg) < eff_lock_pan_deg
                    and abs(err_tilt_deg) < eff_lock_tilt_deg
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

        if self.is_locked or self.engagement.is_active:
            if self.locked_dist_m is None:
                self.locked_dist_m = self.dist_m
            self.dist_m = self.locked_dist_m
            if det_fresh and not self.engagement.is_active:
                self._last_locked_frame = frame.copy()
                self._last_locked_bbox = det.bbox
                self._last_locked_center = det.center_px
        else:
            self.locked_dist_m = None

        # 2. Asama (Saf RL Balistik Cozucu + CAD v10 3B namlu ucu kinematigi)
        if not self.engagement.is_active:
            err_t_now = float(err_tilt_deg) if det.detected else 0.0
            est_cam_tilt = float(self._est_tilt_out) if has_tilt_feedback else float(current_tilt)
            d_flight, delta_z_m = compute_dart_3d_geometry(
                self.dist_m,
                est_cam_tilt,
                err_tilt_deg=err_t_now,
                target_tilt_hint_deg=self.target_tilt_offset,
            )
            launch_params = self.ballistics.compute_launch_parameters(d_flight, delta_z_m=delta_z_m)
            d_flight_ref, delta_z_ref = compute_dart_3d_geometry(
                self.dist_m,
                est_cam_tilt,
                err_tilt_deg=err_t_now,
                target_tilt_hint_deg=launch_params.tilt_offset_deg,
            )
            if abs(d_flight_ref - d_flight) > 1e-4 or abs(delta_z_ref - delta_z_m) > 1e-4:
                launch_params = self.ballistics.compute_launch_parameters(d_flight_ref, delta_z_m=delta_z_ref)
                d_flight = d_flight_ref
            self._last_horiz_dist_m = d_flight
            self.target_tilt_offset = launch_params.tilt_offset_deg
            self.target_speed_mps = launch_params.speed_mps

        # Otomatik IDLE -> PRE_AIM gecisi (kilit + gecerli LiDAR + engel yok)
        if (
            not self.is_estop
            and not self.engagement.is_active
            and self.is_locked
            and self.lidar_valid
            and self._post_impact_ready_time is None
            and not self.engagement.is_in_cooldown(now)
        ):
            pan_trim, super_elev = self._prepare_ballistic_targets(
                current_pan,
                current_tilt,
                err_tilt_deg=(float(err_tilt_deg) if det.detected else 0.0),
                frame=frame,
                bbox=det.bbox if det.detected else None,
                center_px=det.center_px if det.detected else None,
            )
            ok, msg = self.engagement.begin_pre_aim(
                now=now,
                tilt_at_lock=current_tilt,
                fire_speed=self.target_speed_mps,
                fire_tilt=self.target_tilt_offset,
                super_elevation=super_elev,
                pan_at_lock=current_pan,
                pan_trim_deg=pan_trim,
                moving_mode=self.moving_target_mode,
            )
            if ok and on_event_cb:
                on_event_cb(f"[PRE-AIM] {msg}", (0, 215, 255))

        # Hareket ve Atis Yonetimi
        if self.is_estop:
            if self.comm:
                self.comm.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_ESTOP)

        elif self.engagement.is_active:
            if det.detected:
                self.target_lost_counter = 0
            else:
                self.target_lost_counter += 1
            if (
                self.engagement.phase in ("PRE_AIM", "READY")
                and not self.engagement.is_cancelling
                and self.target_lost_counter >= 10
                and (
                    self.engagement.moving_mode
                    or abs(self.engagement.applied_super_elevation - self.los_tilt_at_lock) < 8.0
                )
            ):
                self.engagement.cancel(now=now)
                self.pending_pan_trim_deg = 0.0
                self._last_synced_rem_pan = 0.0
                self.lock_counter = 0
                self.is_locked = False
                self.lock_ratio = 0.0
                self.locked_dist_m = None
                if on_event_cb:
                    on_event_cb("[ABORT] TARGET LOST - PRE-AIM CANCELLED", (0, 60, 255))

            if abs(self.pending_pan_trim_deg - self._last_synced_rem_pan) > 1e-6:
                self.engagement.remaining_pan_trim_deg = float(self.pending_pan_trim_deg)

            rl_fire: Optional[bool] = None
            track_step_pan = 0.0
            track_step_tilt = 0.0
            if (
                self.engagement.moving_mode
                and not self.engagement.is_cancelling
                and self.engagement.phase in ("READY", "ARMED")
                and det.detected
            ):
                # Sanal Nisangah Ofset Donusumu (Policy 1'in Policy 2 ile savasmasini onler; fiziksel namlu+kamera acisi active_fire_tilt'tir)
                ballistic_pan_off = float(self.engagement._applied_pan_trim_deg)
                ballistic_tilt_off = float(
                    self.engagement.active_fire_tilt - self.los_tilt_at_lock
                )
                err_pan_eff = err_pan_deg + ballistic_pan_off
                err_tilt_eff = err_tilt_deg + ballistic_tilt_off
                fx = CONFIG.camera.compute_fx(w)
                fy = CONFIG.camera.compute_fy(h)
                cx_eff = float(cx_screen) + fx * math.tan(math.radians(err_pan_eff))
                cy_eff = float(cy_screen) - fy * math.tan(math.radians(err_tilt_eff))
                track_step_pan, track_step_tilt, _ = self.tracker.compute(
                    cx=cx_eff,
                    cy=cy_eff,
                    center_x=float(cx_screen),
                    center_y=float(cy_screen),
                    screen_w=float(w),
                    screen_h=float(h),
                    distance_m=float(self.dist_m),
                    dt=float(dt),
                )
                if hasattr(self.tracker, "set_fire_context"):
                    self.tracker.set_fire_context(
                        target_radius_m=target_spec_radius_m(self.target_spec),
                        dist_m=float(self.dist_m),
                        speed_mps=float(self.engagement.active_fire_speed),
                        det_conf=float(det.confidence),
                        shot_unc=compute_shot_uncertainty(
                            self.ballistics.shot_idx,
                            self.ballistics.prev_err_x_m,
                            self.ballistics.prev_err_z_m,
                        ),
                    )
                rl_fire, _ = self.tracker.predict_fire()

            prev_phase = self.engagement.phase
            step: EngagementStep = self.engagement.update(
                now=now,
                current_tilt=current_tilt,
                dt=dt,
                has_tilt_feedback=has_tilt_feedback,
                rl_fire=rl_fire,
                track_step_pan=track_step_pan,
                track_step_tilt=track_step_tilt,
            )
            self.pending_pan_trim_deg = self.engagement.remaining_pan_trim_deg
            self._last_synced_rem_pan = self.pending_pan_trim_deg
            self._applied_pan_trim_deg = self.engagement._applied_pan_trim_deg

            if prev_phase == "PRE_AIM" and step.phase == "READY" and on_event_cb:
                on_event_cb("[READY] BALLISTIC POSE REACHED - [Y] FIRE / [N] CANCEL (FLYWHEEL OFF)", (0, 255, 128))

            if step.just_fired:
                if on_event_cb:
                    on_event_cb(
                        f"[FIRE] DART FIRED ({step.active_fire_speed:.1f} M/S @ {step.applied_super_elevation:+.1f} DEG)",
                        (0, 255, 128),
                    )

            if step.is_finished:
                if (
                    not step.was_cancelled
                    and self.pre_shot_frame is not None
                    and self.pre_shot_bbox is not None
                ):
                    self._post_impact_ready_time = now + 0.15
                    self._post_impact_event_cb = on_event_cb
                    self._post_impact_shot_cb = on_shot_cb
                elif step.was_cancelled:
                    self.pre_shot_frame = None
                    self.pre_shot_bbox = None
                    self.pre_shot_center = None
                    self._post_impact_ready_time = None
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
                        else "[SYS] RECOVERED - READY FOR NEXT SHOT"
                    )
                    on_event_cb(msg_done, (255, 215, 0))

            self._update_gear_dir(step.step_pan, step.step_tilt)
            if self.comm:
                active_spd = step.active_fire_speed
                spd_pwm = (
                    self.compute_flywheel_pwm(active_spd)
                    if step.cmd_state in (STATE_LOCKED, STATE_FIRING)
                    else 0.0
                )
                eff_step_pan = -step.step_pan if CONFIG.hardware.pan_invert else step.step_pan
                eff_step_tilt = -step.step_tilt if CONFIG.hardware.tilt_invert else step.step_tilt
                self.comm.send_command(eff_step_pan, eff_step_tilt, speed_pwm=spd_pwm, state=step.cmd_state)

        else:
            if det.detected:
                self.target_lost_counter = 0
                cx, cy = aim_px
                d_pan, d_tilt, _ = self.tracker.compute(
                    cx=float(cx),
                    cy=float(cy),
                    center_x=float(cx_screen),
                    center_y=float(cy_screen),
                    screen_w=float(w),
                    screen_h=float(h),
                    distance_m=float(self.dist_m),
                    dt=float(dt),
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

        return DartStatus(
            board_detected=det.detected,
            bbox=det.bbox if det.detected else None,
            confidence=det.confidence if det.detected else 0.0,
            distance_m=self.dist_m,
            err_pan_deg=err_pan_deg if det.detected else 0.0,
            err_tilt_deg=err_tilt_deg if det.detected else 0.0,
            is_locked=self.is_locked,
            firing=is_firing_status,
            is_estop=self.is_estop,
            lock_ratio=self.lock_ratio,
            speed_mps=disp_speed,
            tilt_offset_deg=disp_tilt,
            center_px=aim_px if det.detected else None,
            last_score=self.last_score,
            total_score=self.total_score,
            last_ring=self.last_ring,
            target_label=self.target_spec.label,
            wind_mps=self.wind_mps,
            pan_trim_deg=self.ballistics.compute_pan_trim_deg(
                self._last_horiz_dist_m, self.target_speed_mps, external_wind_mps=self.wind_mps
            ),
            tilt_trim_deg=self.ballistics.feedback_tilt_trim_deg,
            lidar_valid=self.lidar_valid,
            lidar_strength=self.lidar_strength,
            eng_phase=eng_phase,
            is_ready=is_ready,
            is_armed=is_armed,
        )
