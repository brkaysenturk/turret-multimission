"""
================================================================================
MODUL: BIRLESIK COKLU GOREV BASLATICISI (UNIFIED LIVE MISSION LAUNCHER)
================================================================================
Tek kamera (CameraThread) ve tek STM32 seri port (FCSCommunicator) uzerinden
uc otonom gorev arasinda uygulama kapatmadan anlik gecis saglar:
  - [F1] FCS    : Hava Savunma Atis Kontrol Sistemi (turret_fcs)
  - [F2] BASKET : Kupa Bardagi Basket Gorevi (turret_basket)
  - [F3] DART   : Dart Tahtasi 20-Dilim & Bullseye Gorevi (turret_dart)

Her gorevin bagimsiz .bat / module baslaticisi (`python -m turret_fcs.main` vb.)
aynen korunur; bu dosya ayni uretim siniflarini tek canli pencerede koordine eder.
================================================================================
"""

import argparse
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

from turret_core.paths import resolve_runtime_root
from turret_fcs.camera_thread import CameraThread
from turret_fcs.config import CONFIG as FCS_CONFIG, FCSState
from turret_fcs.engagement import EngagementManager
from turret_fcs.fcs_comm import FCSCommunicator
from turret_fcs.fcs_hud import TurretHUD
from turret_fcs.fcs_manager import FCSManager
from turret_fcs.keymap import process_key_event as fcs_process_key_event
from turret_fcs.presenter import HUDPresenter
from turret_fcs.protocol import FLAG_SMOOTH, STATE_FIRING, STATE_TRACKING
from turret_fcs.target_selector import resolve_target_classes
from turret_fcs.telemetry import TelemetryLogger
from turret_fcs.weights import ensure_weight_file


MISSION_ORDER = ("FCS", "BASKET", "DART")

_F1_CODES = frozenset({0x700000, 0xFFBE, 63236})
_F2_CODES = frozenset({0x710000, 0xFFBF, 63237})
_F3_CODES = frozenset({0x720000, 0xFFC0, 63238})


def detect_mission_switch_key(raw_key: int) -> Optional[str]:
    """OpenCV `waitKeyEx` kodundan F1/F2/F3 gorev gecis tusunu ayristirir."""
    if raw_key in _F1_CODES:
        return "FCS"
    if raw_key in _F2_CODES:
        return "BASKET"
    if raw_key in _F3_CODES:
        return "DART"
    return None


def extract_ascii_key(raw_key: int) -> int:
    """F-tuslari ve genisletilmis kodlari eleyip guvenli 8-bit tus kodu dondurur."""
    if raw_key < 0 or detect_mission_switch_key(raw_key) is not None:
        return -1
    if raw_key >= 0x10000:
        return -1
    return raw_key & 0xFF


def draw_mission_bar(frame: np.ndarray, active_mission: str) -> None:
    """Sag alt kosede kompakt canli gorev secici seridini cizer."""
    if frame is None:
        return
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    thickness = 1
    items = [
        ("F1:FCS", "FCS"),
        ("F2:BASKET", "BASKET"),
        ("F3:DART", "DART"),
    ]

    pad_x = 8
    gap = 10
    widths = [cv2.getTextSize(label, font, scale, thickness)[0][0] for label, _ in items]
    total_w = sum(widths) + gap * (len(items) - 1) + pad_x * 2
    box_h = 26
    x2 = max(total_w + 10, w - 14)
    x1 = x2 - total_w
    y2 = h - 12
    y1 = y2 - box_h

    if x1 < 0 or y1 < 0:
        return

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (16, 20, 24), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 90, 105), 1, cv2.LINE_AA)

    cur_x = x1 + pad_x
    text_y = y1 + 18
    for (label, mission_id), text_w in zip(items, widths, strict=True):
        is_active = mission_id == active_mission
        color = (0, 255, 140) if is_active else (145, 155, 165)
        cv2.putText(frame, label, (cur_x, text_y), font, scale, color, thickness, cv2.LINE_AA)
        cur_x += text_w + gap


def make_standby_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    """Kamera bagli olmadiginda HUD onizleme ve mod gecisi icin koyu bekleme karesi uretir."""
    frame = np.full((height, width, 3), (22, 26, 30), dtype=np.uint8)
    label = "NO CAMERA SIGNAL // STANDBY MODE"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    (tw, _), _ = cv2.getTextSize(label, font, scale, 1)
    cv2.putText(
        frame,
        label,
        ((width - tw) // 2, int(height * 0.68)),
        font,
        scale,
        (95, 115, 130),
        1,
        cv2.LINE_AA,
    )
    return frame


class SharedCommAdapter:
    """
    Tek `FCSCommunicator` baglantisini Basket ve Dart yoneticilerinin bekledigi
    `send_command` / `is_port_open` arayuzune uyarlar; `close()` etkisizdir.
    """

    def __init__(self, stm: FCSCommunicator):
        self._stm = stm

    @property
    def port(self) -> Optional[str]:
        return self._stm.port

    @property
    def is_port_open(self) -> bool:
        return bool(self._stm.is_connected)

    def is_connected(self) -> bool:
        return bool(self._stm.is_connected)

    @property
    def is_luna_online(self) -> bool:
        return bool(self._stm.is_luna_online)

    @property
    def pan_angle(self) -> float:
        p, _ = self._stm.get_servo_angles()
        return 0.0 if p is None else float(p)

    @property
    def tilt_angle(self) -> float:
        _, t = self._stm.get_servo_angles()
        return 0.0 if t is None else float(t)

    def get_luna_data(self):
        return self._stm.get_luna_data()

    def get_servo_angles(self):
        return self._stm.get_servo_angles()

    def send_command(
        self,
        delta_pan_deg: float,
        delta_tilt_deg: float,
        speed_pwm: float = 0.0,
        state: int = STATE_TRACKING,
    ) -> bool:
        if not self._stm.is_connected:
            return False
        spd = int(max(0, min(255, round(float(speed_pwm)))))
        self._stm.send(delta_pan_deg, delta_tilt_deg, int(state), speed_pwm=spd)
        return bool(self._stm.is_connected)

    def trigger_fire(self) -> bool:
        return self.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_FIRING)

    def close(self) -> None:
        """Paylasilan port yalnizca UnifiedMissionLauncher cikisinda kapatilir."""
        return None


@dataclass
class _FCSBundle:
    model: Any
    allowed_class_ids: Any
    fcs: FCSManager
    hud: TurretHUD
    presenter: HUDPresenter
    engagement: EngagementManager
    telemetry: Optional[TelemetryLogger]
    is_estop: bool = False


@dataclass
class _ChallengeBundle:
    manager: Any
    hud: Any
    presenter: Any
    process_key_fn: Any
    telemetry: Optional[Any] = None


def _load_yolo_quiet(model_path: Path):
    from ultralytics import YOLO

    engine_path = model_path.with_suffix(".engine")
    if engine_path.exists() and engine_path.stat().st_size > 1000:
        model_path = engine_path

    prev_disable = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        null_fd = os.open(os.devnull, os.O_WRONLY)
        save_stdout = os.dup(1)
        save_stderr = os.dup(2)
        os.dup2(null_fd, 1)
        os.dup2(null_fd, 2)
        try:
            model = YOLO(str(model_path), task="detect")
            model(np.zeros((480, 640, 3), dtype=np.uint8), verbose=False)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(save_stdout, 1)
            os.dup2(save_stderr, 2)
            os.close(save_stdout)
            os.close(save_stderr)
            os.close(null_fd)
    except Exception:
        model = YOLO(str(model_path), task="detect")
    finally:
        logging.disable(prev_disable)
    return model


class UnifiedMissionLauncher:
    """Tek kamera ve tek STM32 uzerinde F1/F2/F3 gorev gecisli ana calistirici."""

    WINDOW_NAME = "Turret Multi-Mission Platform"

    def __init__(
        self,
        initial_mission: str = "FCS",
        port: Optional[str] = None,
        enable_telemetry: bool = True,
    ):
        mission_up = initial_mission.strip().upper()
        self.active_mission = mission_up if mission_up in MISSION_ORDER else "FCS"
        self.project_root = resolve_runtime_root(Path(__file__).resolve())
        self.enable_telemetry = bool(enable_telemetry) and FCS_CONFIG.telemetry_enabled

        self.stm = FCSCommunicator(port=port)
        self.comm_adapter = self.stm.non_closing_view()
        self.cap = CameraThread()
        self.bundles: Dict[str, Any] = {}

    def _build_fcs_bundle(self) -> _FCSBundle:
        model_path = self.project_root / FCS_CONFIG.paths.yolo_model
        if not model_path.exists():
            model_path = ensure_weight_file(model_path, required=True)
        model = _load_yolo_quiet(model_path)
        allowed_class_ids = (
            resolve_target_classes(model.names) if getattr(model, "names", None) else None
        )
        hud = TurretHUD()
        fcs = FCSManager(control_mode="P")
        telemetry = TelemetryLogger() if self.enable_telemetry else None
        engagement = EngagementManager()
        presenter = HUDPresenter(hud)

        hud.log_event("[SYS] TURRET FCS READY (F1:FCS F2:BASKET F3:DART)", color=(0, 255, 128))
        if telemetry is not None:
            hud.log_event(f"[TLM] RECORDING ACTIVE ({telemetry.csv_path.name})", color=(0, 255, 128))
        return _FCSBundle(
            model=model,
            allowed_class_ids=allowed_class_ids,
            fcs=fcs,
            hud=hud,
            presenter=presenter,
            engagement=engagement,
            telemetry=telemetry,
        )

    def _build_basket_bundle(self) -> _ChallengeBundle:
        from turret_basket.basket_hud import BasketHUD
        from turret_basket.basket_manager import BasketManager
        from turret_basket.engagement import BasketEngagement
        from turret_basket.keymap import process_key_event as basket_key_event
        from turret_basket.presenter import BasketPresenter
        from turret_basket.rl_ballistics import RLBallistics
        from turret_basket.rl_tracker import RLTracker
        from turret_basket.telemetry import BasketTelemetryLogger
        from turret_basket.yolo.cup_detector import CupDetector

        models_dir = Path(__file__).resolve().parent / "turret_basket" / "rl" / "models"
        detector = CupDetector()
        tracker = RLTracker()
        ballistics = RLBallistics(models_dir)
        engagement = BasketEngagement()
        manager = BasketManager(
            comm=self.comm_adapter,
            detector=detector,
            tracker=tracker,
            ballistics=ballistics,
            engagement=engagement,
        )
        hud = BasketHUD()
        presenter = BasketPresenter(hud)
        telemetry = BasketTelemetryLogger() if self.enable_telemetry else None
        hud.log_event("[SYS] TURRET BASKET READY (F1:FCS F2:BASKET F3:DART)", hud.C_GREEN)
        if telemetry is not None:
            hud.log_event(f"[TLM] RECORDING ACTIVE ({telemetry.csv_path.name})", hud.C_GREEN)
        return _ChallengeBundle(
            manager=manager,
            hud=hud,
            presenter=presenter,
            process_key_fn=basket_key_event,
            telemetry=telemetry,
        )

    def _build_dart_bundle(self) -> _ChallengeBundle:
        from turret_dart.dart_hud import DartHUD
        from turret_dart.dart_manager import DartManager
        from turret_dart.engagement import DartEngagement
        from turret_dart.keymap import process_key_event as dart_key_event
        from turret_dart.presenter import DartPresenter
        from turret_dart.rl_ballistics import RLBallistics
        from turret_dart.rl_tracker import RLTracker
        from turret_dart.telemetry import DartTelemetryLogger
        from turret_dart.yolo.dart_detector import DartDetector

        detector = DartDetector()
        tracker = RLTracker()
        ballistics = RLBallistics()
        engagement = DartEngagement()
        manager = DartManager(
            comm=self.comm_adapter,
            detector=detector,
            tracker=tracker,
            ballistics=ballistics,
            engagement=engagement,
        )
        hud = DartHUD()
        presenter = DartPresenter(hud)
        telemetry = DartTelemetryLogger() if self.enable_telemetry else None
        hud.log_event("[SYS] TURRET DART READY (F1:FCS F2:BASKET F3:DART)", hud.C_GREEN)
        if telemetry is not None:
            hud.log_event(f"[TLM] RECORDING ACTIVE ({telemetry.csv_path.name})", hud.C_GREEN)
        return _ChallengeBundle(
            manager=manager,
            hud=hud,
            presenter=presenter,
            process_key_fn=dart_key_event,
            telemetry=telemetry,
        )

    def _ensure_mission(self, mission: str):
        if mission in self.bundles:
            return self.bundles[mission]
        if mission == "FCS":
            bundle = self._build_fcs_bundle()
        elif mission == "BASKET":
            bundle = self._build_basket_bundle()
        elif mission == "DART":
            bundle = self._build_dart_bundle()
        else:
            raise ValueError(f"Unknown mission: {mission}")
        self.bundles[mission] = bundle
        return bundle

    def _cleanup_outgoing(self, mission: str) -> None:
        bundle = self.bundles.get(mission)
        if bundle is None:
            return
        if mission == "FCS":
            bundle.engagement.abort()
            bundle.fcs.patrol_enabled = False
            bundle.fcs.patrol.reset()
            bundle.fcs.patrol_status = "STANDBY"
            bundle.fcs.reset()
            bundle.is_estop = False
        else:
            bundle.manager.abort_throw()
            bundle.manager.is_estop = False
            bundle.manager.reset()
            if hasattr(bundle.hud, "target_input_active"):
                bundle.hud.target_input_active = False
                bundle.hud.target_input_buffer = ""

    def switch_mission(self, target_mission: str) -> bool:
        """Gorevler arasi guvenli ve canli gecis yapar."""
        if target_mission not in MISSION_ORDER or target_mission == self.active_mission:
            return False

        old_mission = self.active_mission
        cur_bundle = self.bundles.get(old_mission)
        cur_estop = False
        if cur_bundle is not None:
            cur_estop = bool(
                cur_bundle.is_estop if old_mission == "FCS" else getattr(cur_bundle.manager, "is_estop", False)
            )
        if cur_estop:
            if cur_bundle is not None:
                cur_bundle.hud.log_event("[WARN] RELEASE E-STOP BEFORE SWITCHING MISSION", (0, 0, 255))
            return False

        # Gecis oncesi (YOLO senkron yuklenmeden evvel) aktif angajmani, volanlari ve hareketi hemen kes
        self._cleanup_outgoing(old_mission)
        self.stm.send(0.0, 0.0, FCSState.TRACKING, speed_pwm=0)

        try:
            next_bundle = self._ensure_mission(target_mission)
        except Exception as exc:
            if cur_bundle is not None:
                cur_bundle.hud.log_event(f"[MISSION ERR] {target_mission}: {exc}", (0, 0, 255))
            return False

        if target_mission == "FCS":
            hw_pan, hw_tilt = self.stm.get_servo_angles()
            if hw_pan is not None and hw_tilt is not None:
                eff_pan = -hw_pan if FCS_CONFIG.mount.pan_invert else hw_pan
                eff_tilt = -hw_tilt if FCS_CONFIG.mount.tilt_invert else hw_tilt
                next_bundle.fcs.sync_turret_pose(eff_pan, eff_tilt, force=True)

        self.active_mission = target_mission
        next_bundle.hud.log_event(
            f"[MISSION] ACTIVE: {target_mission} (F1:FCS F2:BASKET F3:DART)",
            (0, 255, 128),
        )
        return True

    def _step_fcs(
        self,
        bundle: _FCSBundle,
        frame: np.ndarray,
        frame_id: int,
        dt: float,
        fps: float,
        now_mono: float,
    ) -> np.ndarray:
        loop_started = time.perf_counter()
        fcs = bundle.fcs
        engagement = bundle.engagement
        telemetry = bundle.telemetry
        pan_invert = FCS_CONFIG.mount.pan_invert
        tilt_invert = FCS_CONFIG.mount.tilt_invert

        h, w, _ = frame.shape
        center_x, center_y = w // 2, h // 2
        fx = FCS_CONFIG.optics.compute_fx(w)
        fy = FCS_CONFIG.optics.compute_fy(h)
        dist_cm, strength = self.stm.get_luna_data()
        hw_pan, hw_tilt = self.stm.get_servo_angles()
        eff_hw_pan = (-hw_pan if pan_invert else hw_pan) if hw_pan is not None else None
        eff_hw_tilt = (-hw_tilt if tilt_invert else hw_tilt) if hw_tilt is not None else None
        if eff_hw_pan is not None and eff_hw_tilt is not None:
            fcs.sync_turret_pose(eff_hw_pan, eff_hw_tilt)

        if bundle.is_estop:
            best_box = None
            pan_cmd, tilt_cmd = 0.0, 0.0
            target_detected = False
            eng_state = engagement.update(now_mono, is_locked=False, target_present=False)
        else:
            results = bundle.model.track(
                frame,
                imgsz=FCS_CONFIG.selector.yolo_imgsz,
                conf=fcs.selector.min_conf,
                persist=True,
                tracker=FCS_CONFIG.selector.tracker_config,
                verbose=False,
            )
            boxes = results[0].boxes if len(results) > 0 else []
            best_box = fcs.select_best_target(
                boxes, center_x, center_y, dt=dt, allowed_class_ids=bundle.allowed_class_ids
            )
            target_present = (best_box is not None) or (fcs.frames_since_lost < 2)
            eng_state = engagement.update(now_mono, is_locked=fcs.is_locked, target_present=target_present)
            if engagement.last_abort_reason:
                bundle.hud.log_event(f"[WARN] {engagement.last_abort_reason}", color=(0, 0, 255))
                if telemetry is not None:
                    telemetry.log_event("SYS", f"[WARN] {engagement.last_abort_reason}")
                engagement.last_abort_reason = None
            pan_cmd, tilt_cmd = fcs.update(
                best_box,
                center_x,
                center_y,
                fx,
                fy,
                dt,
                is_firing=eng_state.is_physical_firing,
                dist_cm=dist_cm,
                slew_factor=eng_state.slew_factor,
                fire_phase=eng_state.phase,
            )
            target_detected = best_box is not None

        flywheel_speed = FCS_CONFIG.flywheel.duty_pct
        if bundle.is_estop:
            fcs_state = FCSState.ESTOP
            self.stm.send(0.0, 0.0, FCSState.ESTOP, speed_pwm=0)
            if eff_hw_pan is not None and eff_hw_tilt is not None:
                fcs.sync_turret_pose(eff_hw_pan, eff_hw_tilt, force=True)
        elif target_detected or fcs.is_coasting:
            fcs_state = eng_state.fcs_fire_cmd_state
            active_pan_cmd = -pan_cmd if pan_invert else pan_cmd
            active_tilt_cmd = -tilt_cmd if tilt_invert else tilt_cmd
            self.stm.send(active_pan_cmd, active_tilt_cmd, fcs_state, speed_pwm=flywheel_speed)
        elif fcs.is_returning_to_center:
            fcs_state = FCSState.TRACKING
            active_pan_cmd = -pan_cmd if pan_invert else pan_cmd
            active_tilt_cmd = -tilt_cmd if tilt_invert else tilt_cmd
            self.stm.send(active_pan_cmd, active_tilt_cmd, int(fcs_state) | FLAG_SMOOTH, speed_pwm=0)
        elif eng_state.is_physical_firing:
            fcs_state = eng_state.fcs_fire_cmd_state
            self.stm.send(0.0, 0.0, fcs_state, speed_pwm=flywheel_speed)
        elif fcs.patrol_enabled:
            fcs_state = FCSState.TRACKING
            active_pan_cmd = -pan_cmd if pan_invert else pan_cmd
            active_tilt_cmd = -tilt_cmd if tilt_invert else tilt_cmd
            self.stm.send(active_pan_cmd, active_tilt_cmd, int(fcs_state) | FLAG_SMOOTH, speed_pwm=0)
        else:
            fcs_state = FCSState.TRACKING
            self.stm.send(0.0, 0.0, FCSState.TRACKING, speed_pwm=0)

        target_box_tuple = tuple(best_box[:4]) if best_box is not None else None
        if telemetry is not None:
            has_motion_cmd = (
                target_detected
                or fcs.is_coasting
                or fcs.is_returning_to_center
                or fcs.patrol_enabled
            )
            telemetry.log_frame(
                dt=dt,
                fps=fps,
                target_detected=target_detected,
                best_box=best_box,
                fcs=fcs,
                pan_cmd=pan_cmd if has_motion_cmd else 0.0,
                tilt_cmd=tilt_cmd if has_motion_cmd else 0.0,
                dist_cm=dist_cm,
                strength=strength,
                fcs_state=int(fcs_state),
                fire_stage=eng_state.phase,
                servo_pan_fb=eff_hw_pan,
                servo_tilt_fb=eff_hw_tilt,
                frame_id=frame_id,
                latency_ms=(time.perf_counter() - loop_started) * 1000.0,
            )

        hit_feedback = "ENGAGEMENT COMPLETED" if eng_state.phase == "EVAL" else None
        bundle.presenter.render(
            frame=frame,
            fcs=fcs,
            engagement_state=eng_state,
            target_box=target_box_tuple,
            center_x=center_x,
            center_y=center_y,
            fps=int(fps),
            dist_cm=dist_cm,
            strength=strength,
            is_estop=bundle.is_estop,
            hit_feedback=hit_feedback,
            show_vff_toggle=True,
        )
        return frame

    def _step_challenge(
        self,
        bundle: _ChallengeBundle,
        frame: np.ndarray,
        dt: float,
        fps: float,
        now_wall: float,
    ) -> np.ndarray:
        telemetry = bundle.telemetry

        def on_event(msg, color=(200, 210, 220)):
            bundle.hud.log_event(msg, color)
            if telemetry is not None:
                telemetry.log_event("SYS", msg)

        def on_shot(*args):
            bundle.hud.record_shot(*args)
            if telemetry is not None:
                telemetry.log_event("SHOT", "|".join(str(a) for a in args))

        status = bundle.manager.step(
            frame=frame,
            dt=dt,
            now=now_wall,
            on_event_cb=on_event,
            on_shot_cb=on_shot,
        )
        if telemetry is not None:
            telemetry.log_frame(status=status, dt=dt, fps=fps)
        if self.active_mission == "DART":
            return bundle.presenter.render(
                frame=frame,
                status=status,
                fps=fps,
                moving_mode=bool(getattr(bundle.manager, "moving_target_mode", False)),
            )
        return bundle.presenter.render(frame=frame, status=status, fps=fps)

    def _render_standby_mission(
        self,
        bundle,
        frame: np.ndarray,
        fps: float,
        now_mono: float,
    ) -> np.ndarray:
        """Kamera yokken YOLO calistirmadan aktif gorevin HUD'unu cizer ve STM32'yi guvende tutar."""
        dist_cm, strength = self.stm.get_luna_data()
        if self.active_mission == "FCS":
            if bundle.is_estop:
                self.stm.send(0.0, 0.0, FCSState.ESTOP, speed_pwm=0)
            else:
                self.stm.send(0.0, 0.0, FCSState.TRACKING, speed_pwm=0)
            eng_state = bundle.engagement.update(now_mono, is_locked=False, target_present=False)
            h, w = frame.shape[:2]
            bundle.presenter.render(
                frame=frame,
                fcs=bundle.fcs,
                engagement_state=eng_state,
                target_box=None,
                center_x=w // 2,
                center_y=h // 2,
                fps=int(fps),
                dist_cm=dist_cm,
                strength=strength,
                is_estop=bundle.is_estop,
                hit_feedback=None,
            )
            return frame

        mgr = bundle.manager
        if mgr.is_estop:
            self.stm.send(0.0, 0.0, FCSState.ESTOP, speed_pwm=0)
        else:
            self.stm.send(0.0, 0.0, FCSState.TRACKING, speed_pwm=0)

        if self.active_mission == "BASKET":
            from turret_basket.basket_manager import BasketStatus

            status = BasketStatus(
                cup_detected=False,
                bbox=None,
                confidence=0.0,
                distance_m=mgr.dist_m,
                err_pan_deg=0.0,
                err_tilt_deg=0.0,
                is_locked=False,
                firing=False,
                is_estop=mgr.is_estop,
                lock_ratio=0.0,
                speed_mps=mgr.target_speed_mps,
                tilt_offset_deg=mgr.target_tilt_offset,
                center_px=None,
                lidar_valid=(dist_cm > 0),
                lidar_strength=strength,
            )
        else:
            from turret_dart.dart_manager import DartStatus

            status = DartStatus(
                board_detected=False,
                bbox=None,
                confidence=0.0,
                distance_m=mgr.dist_m,
                err_pan_deg=0.0,
                err_tilt_deg=0.0,
                is_locked=False,
                firing=False,
                is_estop=mgr.is_estop,
                lock_ratio=0.0,
                speed_mps=mgr.target_speed_mps,
                tilt_offset_deg=mgr.target_tilt_offset,
                center_px=None,
                last_score=mgr.last_score,
                total_score=mgr.total_score,
                last_ring=mgr.last_ring,
                target_label=mgr.target_spec.label,
                wind_mps=mgr.wind_mps,
                pan_trim_deg=mgr.ballistics.compute_pan_trim_deg(
                    mgr.dist_m, mgr.target_speed_mps, external_wind_mps=mgr.wind_mps
                ),
                tilt_trim_deg=mgr.ballistics.feedback_tilt_trim_deg,
                lidar_valid=(dist_cm > 0),
                lidar_strength=strength,
            )
        if self.active_mission == "DART":
            return bundle.presenter.render(
                frame=frame,
                status=status,
                fps=fps,
                moving_mode=bool(getattr(bundle.manager, "moving_target_mode", False)),
            )
        return bundle.presenter.render(frame=frame, status=status, fps=fps)

    def _log_hw_status(self, hud) -> None:
        if self.cap.isOpened():
            cam_tag = "LOGI C270" if "c270" in self.cap.cam_name.lower() else "CAMERA"
            hud.log_event(f"[CAM] {cam_tag} ONLINE (1280x720@30FPS)", (0, 255, 128))
        else:
            hud.log_event("[CAM] OFFLINE - STANDBY PREVIEW MODE", (0, 191, 255))

        if self.stm.is_connected:
            hud.log_event(f"[STM32] {self.stm.port} CONNECTED (115200 BAUD)", (0, 255, 128))
        else:
            hud.log_event("[STM32] OFFLINE (WAITING AUTO-DETECT)", (0, 191, 255))

        time.sleep(0.04)
        if self.stm.is_luna_online:
            hud.log_event("[LIDAR] TF-LUNA ONLINE (100 Hz)", (0, 255, 128))
        else:
            hud.log_event("[LIDAR] TF-LUNA STANDBY / WAITING", (0, 191, 255))

    def run(self) -> None:
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        active_bundle = self._ensure_mission(self.active_mission)
        self._log_hw_status(active_bundle.hud)

        prev_cam_online = self.cap.isOpened()
        prev_stm_connected = self.stm.is_connected
        prev_luna_online = self.stm.is_luna_online
        prev_mono = time.monotonic()
        fps_avg = 30.0

        try:
            while True:
                active_bundle = self._ensure_mission(self.active_mission)

                curr_cam = self.cap.isOpened()
                if curr_cam != prev_cam_online:
                    prev_cam_online = curr_cam
                    if curr_cam:
                        active_bundle.hud.log_event("[CAM] CAMERA ONLINE", (0, 255, 128))
                    else:
                        active_bundle.hud.log_event("[CAM] CAMERA LOST - STANDBY PREVIEW", (0, 191, 255))

                if self.stm.is_connected != prev_stm_connected:
                    prev_stm_connected = self.stm.is_connected
                    msg = (
                        f"[STM32] {self.stm.port} CONNECTED (AUTO)"
                        if prev_stm_connected
                        else "[STM32] CONNECTION LOST (OFFLINE)"
                    )
                    col = (0, 255, 128) if prev_stm_connected else (0, 0, 255)
                    active_bundle.hud.log_event(msg, col)

                curr_luna = self.stm.is_luna_online
                if curr_luna != prev_luna_online:
                    prev_luna_online = curr_luna
                    msg = "[LIDAR] TF-LUNA ONLINE" if curr_luna else "[LIDAR] TF-LUNA TIMEOUT / OFFLINE"
                    col = (0, 255, 128) if curr_luna else (0, 0, 255)
                    active_bundle.hud.log_event(msg, col)

                cam_live = False
                if curr_cam:
                    ret, frame, frame_id = self.cap.read(wait_for_new=True, return_id=True)
                    cam_live = bool(ret and frame is not None)
                else:
                    frame_id = 0
                    frame = make_standby_frame()

                now_mono = time.monotonic()
                dt = min(0.10, max(1e-4, now_mono - prev_mono))
                fps_avg = 0.9 * fps_avg + 0.1 * (1.0 / dt)
                prev_mono = now_mono

                if cam_live:
                    if self.active_mission == "FCS":
                        rendered = self._step_fcs(active_bundle, frame, frame_id, dt, fps_avg, now_mono)
                    else:
                        rendered = self._step_challenge(active_bundle, frame, dt, fps_avg, now_mono)
                else:
                    if curr_cam:
                        frame = make_standby_frame()
                    rendered = self._render_standby_mission(active_bundle, frame, fps_avg, now_mono)

                draw_mission_bar(rendered, self.active_mission)
                cv2.imshow(self.WINDOW_NAME, rendered)

                raw_key = cv2.waitKeyEx(1 if cam_live else 30)
                if cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                target_mission = detect_mission_switch_key(raw_key)
                if target_mission is not None:
                    self.switch_mission(target_mission)
                    continue

                key_code = extract_ascii_key(raw_key)
                if self.active_mission == "FCS":
                    def emit_event(msg, color=(200, 210, 220), bundle=active_bundle):
                        bundle.hud.log_event(msg, color)
                        if bundle.telemetry is not None:
                            bundle.telemetry.log_event("SYS", msg)

                    prev_estop = active_bundle.is_estop
                    should_exit, active_bundle.is_estop = fcs_process_key_event(
                        key_code=key_code,
                        fcs=active_bundle.fcs,
                        engagement=active_bundle.engagement,
                        is_estop=active_bundle.is_estop,
                        now=now_mono,
                        is_range_valid=(active_bundle.fcs.range_valid and active_bundle.fcs.range_stable),
                        log_event_cb=emit_event,
                        allow_vff_toggle=True,
                    )
                    if active_bundle.is_estop and not prev_estop:
                        self.stm.send(0.0, 0.0, FCSState.ESTOP, speed_pwm=0)
                        if self.stm.is_connected:
                            time.sleep(0.003)
                        self.stm.send(0.0, 0.0, FCSState.ESTOP, speed_pwm=0)
                elif self.active_mission == "DART":
                    should_exit = active_bundle.process_key_fn(
                        key_code=key_code,
                        manager=active_bundle.manager,
                        hud=active_bundle.hud,
                        allow_wind_keys=False,
                        now=now_mono,
                    )
                else:
                    should_exit = active_bundle.process_key_fn(
                        key_code=key_code,
                        manager=active_bundle.manager,
                        hud=active_bundle.hud,
                        now=now_mono,
                    )

                if should_exit:
                    break
        finally:
            for bundle in self.bundles.values():
                if getattr(bundle, "telemetry", None) is not None:
                    bundle.telemetry.close()
            cur_bundle = self.bundles.get(self.active_mission)
            cur_estop = False
            if cur_bundle is not None:
                cur_estop = bool(
                    cur_bundle.is_estop if self.active_mission == "FCS" else getattr(cur_bundle.manager, "is_estop", False)
                )
            if cur_estop:
                self.stm.send(0.0, 0.0, FCSState.ESTOP, speed_pwm=0)
                if self.stm.is_connected:
                    time.sleep(0.003)
                self.stm.send(0.0, 0.0, FCSState.ESTOP, speed_pwm=0)
            else:
                self.stm.send(0.0, 0.0, STATE_TRACKING, speed_pwm=0)
            self.stm.close()
            self.cap.stop()
            cv2.destroyAllWindows()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Turret Multi-Mission Live Launcher (F1:FCS F2:Basket F3:Dart)")
    parser.add_argument(
        "--mission",
        choices=["fcs", "basket", "dart"],
        default="fcs",
        help="Initial mission at startup (default: fcs)",
    )
    parser.add_argument("--port", default=None, help="Optional explicit serial COM port (e.g. COM3)")
    parser.add_argument("--no-telemetry", action="store_true", help="Disable CSV telemetry recording for all missions")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    launcher = UnifiedMissionLauncher(
        initial_mission=args.mission.upper(),
        port=args.port,
        enable_telemetry=not args.no_telemetry,
    )
    launcher.run()


if __name__ == "__main__":
    main()
