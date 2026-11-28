"""
================================================================================
DART CHALLENGE: GERCEK DONANIM ANA YONETICISI (MAIN)
================================================================================
STM32F401RE tareti ve Logitech C270 kamerasini otonom tespit edip baglayarak
dart tahtasinin merkezine (bullseye) kilitlenen, 15-D PPO takip + direkt
karesel RK4 balistik cozucu + 2B online ILC ile atis yapan ve puan okuyan
ana uretim betigi.
================================================================================
"""

import sys
import time
from pathlib import Path
import cv2

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from turret_dart.config import CONFIG
from turret_dart.protocol import STATE_ESTOP, STATE_TRACKING
from turret_dart.dart_comm import FCSCommunicator
from turret_dart.camera_thread import CameraThread
from turret_dart.yolo.dart_detector import DartDetector
from turret_dart.rl_tracker import RLTracker
from turret_dart.rl_ballistics import RLBallistics
from turret_dart.engagement import DartEngagement
from turret_dart.dart_manager import DartManager
from turret_dart.dart_hud import DartHUD
from turret_dart.presenter import DartPresenter
from turret_dart.keymap import process_key_event
from turret_dart.telemetry import DartTelemetryLogger


def main():
    models_dir = Path(__file__).resolve().parent / "rl" / "models"

    comm = FCSCommunicator(port=CONFIG.hardware.manual_port, baudrate=CONFIG.hardware.baudrate)
    cam = CameraThread(src=CONFIG.camera.device_id, width=CONFIG.camera.width, height=CONFIG.camera.height)
    detector = DartDetector()
    tracker = RLTracker(
        model_path=str(models_dir / "dart_tracker_policy.npz"),
        params_path=str(models_dir / "dart_tracker_params.json"),
    )
    ballistics = RLBallistics()
    engagement = DartEngagement()

    manager = DartManager(
        comm=comm,
        detector=detector,
        tracker=tracker,
        ballistics=ballistics,
        engagement=engagement,
    )
    hud = DartHUD()
    presenter = DartPresenter(hud)
    telemetry = DartTelemetryLogger()

    def on_event(msg, color=(200, 210, 220)):
        hud.log_event(msg, color)
        telemetry.log_event("SYS", msg)

    def on_shot(score, ring):
        hud.record_shot(score, ring)
        telemetry.log_event("SCORE", f"{ring}:+{score}")

    WINDOW_NAME = "Turret Dart"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    on_event("[SYS] TURRET DART ONLINE", hud.C_GREEN)
    on_event(f"[TLM] RECORDING ACTIVE ({telemetry.csv_path.name})", hud.C_GREEN)
    if cam.isOpened():
        cam_tag = "LOGI C270" if "c270" in cam.cam_name.lower() else cam.cam_name
        hud.log_event(f"[CAM] {cam_tag} ONLINE (1280x720@30FPS)", hud.C_GREEN)
    else:
        hud.log_event("[CAM] CAMERA OFFLINE / NOT FOUND", hud.C_RED)

    if comm.is_port_open:
        hud.log_event(f"[STM32] {comm.port} CONNECTED (115200 BAUD)", hud.C_GREEN)
    else:
        hud.log_event("[STM32] OFFLINE (WAITING AUTO-DETECT)", hud.C_AMBER)

    time.sleep(0.04)
    if comm.is_luna_online:
        hud.log_event("[LIDAR] TF-LUNA ONLINE (100 Hz)", hud.C_GREEN)
    else:
        hud.log_event("[LIDAR] TF-LUNA STANDBY / WAITING", hud.C_AMBER)

    hud.log_event("[RL] PPO TRACKER + RK4 & 2D ONLINE ILC ACTIVE", hud.C_CYAN)

    prev_stm_open = comm.is_port_open
    prev_luna_online = comm.is_luna_online
    prev_time = time.monotonic()
    fps = 30.0

    try:
        while True:
            if comm.is_port_open != prev_stm_open:
                prev_stm_open = comm.is_port_open
                if prev_stm_open:
                    hud.log_event(f"[STM32] {comm.port} CONNECTED (AUTO)", hud.C_GREEN)
                else:
                    hud.log_event("[STM32] CONNECTION LOST (OFFLINE)", hud.C_RED)

            curr_luna = comm.is_luna_online
            if curr_luna != prev_luna_online:
                prev_luna_online = curr_luna
                if curr_luna:
                    hud.log_event("[LIDAR] TF-LUNA ONLINE", hud.C_GREEN)
                else:
                    hud.log_event("[LIDAR] TF-LUNA TIMEOUT / OFFLINE", hud.C_RED)

            t_mono = time.monotonic()
            dt = min(0.10, max(1e-4, t_mono - prev_time))
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
            prev_time = t_mono

            grabbed, frame = cam.read(wait_for_new=True)
            if grabbed and frame is not None:
                status = manager.step(
                    frame=frame,
                    dt=dt,
                    now=t_mono,
                    on_event_cb=on_event,
                    on_shot_cb=on_shot,
                )
                telemetry.log_frame(status=status, dt=dt, fps=fps)

                rendered = presenter.render(
                    frame=frame,
                    status=status,
                    fps=fps,
                )
                cv2.imshow(WINDOW_NAME, rendered)
            key = cv2.waitKey(1 if (grabbed and frame is not None) else 20) & 0xFF

            if process_key_event(key_code=key, manager=manager, hud=hud, allow_wind_keys=False, now=t_mono):
                break

    finally:
        telemetry.close()
        cam.stop()
        if comm:
            if manager.is_estop:
                comm.send_command(0.0, 0.0, state=STATE_ESTOP)
            else:
                comm.send_command(0.0, 0.0, state=STATE_TRACKING)
            comm.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
