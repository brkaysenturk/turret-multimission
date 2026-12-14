"""
================================================================================
DART CHALLENGE: WEBOTS TARET KONTROLCUSU (SAF RL 0-WRAPPER + PRE_AIM -> RL FIRE)
================================================================================
1. Asama: Model 1 (DartTracker - 21-D 0-wrapper + 27-D Standalone Fire Policy) ile dart tahtasi
          veya donen hedef dilimine kilitlenir.
2. Otomatik PRE_AIM -> READY: Kilit ve LiDAR dogrulandiginda volan kapali
          (`STATE_TRACKING`) olarak otomatik balistik aciya gecer ve bekler.
3. Operator [Y] (ARM): Volani devirlendirir (`STATE_LOCKED`); sabit hedefte
          namluyu sabit tutarak atar, donen hedefte (`DART_ROTATING_SPEED_DPS`)
          sanal nisangah ofsetiyle takip edip `RLTracker.predict_fire()` (`FIRE=1`)
          aninda solenoidi tetikler.
================================================================================
"""

import collections
import sys
import os
import math
import time
from pathlib import Path
from typing import Optional
import numpy as np
import cv2
from controller import Supervisor

project_root = Path(__file__).resolve().parents[3]
dart_dir = project_root / "turret_dart"
fcs_ctrl_dir = project_root / "webots" / "controllers" / "webots_turret_fcs"
for p in [str(project_root), str(dart_dir), str(fcs_ctrl_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from actuator_plant import WebotsActuatorPlant, compute_quadratic_drag_force
from turret_core.geometry import apply_centered_backlash, rot_matrix_to_axis_angle
from turret_fcs.config import CONFIG as FCS_CONFIG
from turret_fcs.weights import ensure_webots_assets_for_supervisor
from turret_dart.config import CONFIG
from turret_dart.protocol import STATE_FIRING, STATE_LOCKED
from turret_dart.dartboard_targets import (
    PRESET_TARGETS,
    parse_target_spec,
    score_board_impact_2d,
    target_offset_to_pixel,
    target_spec_radius_m,
)
from turret_dart.yolo.dart_detector import DartDetector
from turret_dart.rl_fire import compute_shot_uncertainty
from turret_dart.rl_tracker import RLTracker as DartTracker
from turret_dart.rl_ballistics import RLBallistics, check_dartboard_ccd_3d, compute_dart_3d_geometry
from turret_dart.engagement import DartEngagement
from turret_dart.dart_hud import DartHUD

BOARD_FACE_LOCAL_Y = -0.012  # turret_dart.wbt front texture yuzeyi (-0.011 - 0.001)
PAN_MIN_DEG = CONFIG.hardware.pan_min_deg - CONFIG.hardware.pan_center_deg
PAN_MAX_DEG = CONFIG.hardware.pan_max_deg - CONFIG.hardware.pan_center_deg
TILT_MIN_DEG = CONFIG.hardware.tilt_min_deg - CONFIG.hardware.tilt_center_deg
TILT_MAX_DEG = CONFIG.hardware.tilt_max_deg - CONFIG.hardware.tilt_center_deg


def main():
    robot = Supervisor()
    if ensure_webots_assets_for_supervisor(robot):
        return
    basic_step = int(robot.getBasicTimeStep())
    if basic_step > 0:
        steps_32ms = max(1, round(32.0 / basic_step))
        timestep = steps_32ms * basic_step
    else:
        timestep = 32
    dt = timestep / 1000.0

    print("=" * 65)
    print(f"[WEBOTS] DARTBOARD CHALLENGE (PURE RL PRE_AIM->RL_FIRE) | Timestep: {timestep}ms ({1.0/dt:.1f} FPS)")
    print("=" * 65)

    physics_substeps = max(1, round(timestep / basic_step)) if basic_step > 0 else 1
    pan_motor = robot.getDevice("pan_motor")
    tilt_motor = robot.getDevice("tilt_motor")
    pan_sensor = robot.getDevice("pan_sensor")
    tilt_sensor = robot.getDevice("tilt_sensor")

    if pan_motor:
        pan_motor.setPosition(0.0)
        pan_motor.setVelocity(1.5)
    if tilt_motor:
        tilt_motor.setPosition(0.0)
        tilt_motor.setVelocity(1.5)

    if pan_sensor:
        pan_sensor.enable(timestep)
    if tilt_sensor:
        tilt_sensor.enable(timestep)

    camera = robot.getDevice("c270")
    if camera:
        camera.enable(timestep)
        cam_w = camera.getWidth()
        cam_h = camera.getHeight()
    else:
        cam_w, cam_h = 1280, 720

    lidar = robot.getDevice("tf_luna")
    if lidar:
        lidar.enable(timestep)

    keyboard = robot.getKeyboard()
    keyboard.enable(timestep)

    flywheel_left = robot.getDevice("flywheel_left")
    flywheel_right = robot.getDevice("flywheel_right")
    if flywheel_left and flywheel_right:
        flywheel_left.setPosition(float("inf"))
        flywheel_right.setPosition(float("inf"))
        flywheel_left.setVelocity(0.0)
        flywheel_right.setVelocity(0.0)

    board_node = robot.getFromDef("DARTBOARD")
    board_rotor_node = robot.getFromDef("BOARD_ROTOR")
    board_rotor_rot = board_rotor_node.getField("rotation") if board_rotor_node else None
    desk_node = robot.getFromDef("DART_DESK")
    kafa_node = robot.getFromDef("KAFA_BLOGU")
    root_children = robot.getRoot().getField("children")

    headless = os.environ.get("DART_HEADLESS", "0").strip() == "1"
    auto_fire = os.environ.get("DART_AUTO_FIRE", "0").strip() == "1"
    max_sim_time_env = os.environ.get("DART_MAX_SIM_TIME", "").strip()
    max_sim_time = float(max_sim_time_env) if max_sim_time_env else None
    tuning_json = os.environ.get("DART_TUNING_JSON", "").strip() or None
    tracker_model_env = os.environ.get("DART_TRACKER_MODEL", "").strip() or None
    rotating_model_env = os.environ.get("DART_ROTATING_TRACKER_MODEL", "").strip() or None
    ballistic_model_env = os.environ.get("DART_BALLISTIC_MODEL", "").strip() or None
    telemetry_path = os.environ.get("DART_TELEMETRY_CSV", "").strip() or None
    target_x_env = os.environ.get("DART_TARGET_X", "").strip()
    target_y_env = os.environ.get("DART_TARGET_Y", "").strip()
    target_z_env = os.environ.get("DART_TARGET_Z", "").strip()
    wind_env = os.environ.get("DART_WIND_MPS", "").strip()
    target_spec_env = os.environ.get("DART_TARGET", "").strip()
    rotating_speed_dps = float(os.environ.get("DART_ROTATING_SPEED_DPS", "0.0").strip() or "0.0")
    world_is_rotating = abs(rotating_speed_dps) > 1e-6

    if target_x_env and target_y_env:
        tx = float(target_x_env)
        ty = float(target_y_env)
        tz = float(target_z_env) if target_z_env else 1.05
        if desk_node:
            trans_desk = desk_node.getField("translation")
            if trans_desk:
                trans_desk.setSFVec3f([tx, ty, tz - 1.05])
        if board_node:
            trans_board = board_node.getField("translation")
            if trans_board:
                trans_board.setSFVec3f([tx, ty, tz])
                print(f"[INIT] Dartboard repositioned by ENV: X={tx:.2f}m, Y={ty:.2f}m, Z={tz:.2f}m")

    detector = DartDetector()
    fire_policy_env = os.environ.get("DART_FIRE_POLICY", "").strip() or None
    if tracker_model_env is not None or rotating_model_env is not None:
        tracker = DartTracker(
            model_path=tracker_model_env,
            params_path=tuning_json,
            rotating_model_path=rotating_model_env,
            fire_policy_path=fire_policy_env,
        )
    elif fire_policy_env is not None:
        tracker = DartTracker(params_path=tuning_json, fire_policy_path=fire_policy_env)
    else:
        tracker = DartTracker() if tuning_json is None else DartTracker(params_path=tuning_json)
    if ballistic_model_env is not None:
        bp = Path(ballistic_model_env)
        ballistics = RLBallistics(models_dir=bp.parent, model_name=bp.name)
    else:
        ballistics = RLBallistics()
    engagement = DartEngagement()
    hud = DartHUD()
    hud.log_event("[SYS] DARTBOARD DIGITAL TWIN READY", (0, 255, 128))
    hud.log_event("[RL] 0-WRAPPER PPO TRACKER + PURE RL BALLISTICS", (0, 215, 255))
    if getattr(tracker, "has_standalone_fire", False):
        fire_msg = f"[RL] 27-D STANDALONE FIRE POLICY ACTIVE (thr={tracker.standalone_fire_threshold:.2f})"
        hud.log_event(fire_msg, (0, 255, 128))
        print(fire_msg)

    ideal_actuator = os.environ.get("WEBOTS_IDEAL_ACTUATOR", "0").strip() == "1"
    obs_delay_s = float(os.environ.get("WEBOTS_OBS_DELAY_S", str(3 * dt)))
    plant = WebotsActuatorPlant(
        dt=dt,
        servo_tau=FCS_CONFIG.mount.servo_tau,
        backlash_deg=FCS_CONFIG.actuator.backlash_deg,
        quant_step_deg=FCS_CONFIG.actuator.servo_deadband_deg,
        obs_delay_s=obs_delay_s,
        ideal=ideal_actuator,
    )

    def drive_motors(cmd_pan: float, cmd_tilt: float):
        nonlocal est_pan_out, est_tilt_out
        bl_deg = float(FCS_CONFIG.actuator.backlash_deg)
        est_pan_out = apply_centered_backlash(cmd_pan, est_pan_out, bl_deg)
        est_tilt_out = apply_centered_backlash(cmd_tilt, est_tilt_out, bl_deg)
        act_pan, act_tilt = plant.step_command(cmd_pan, cmd_tilt)
        if pan_motor:
            pan_motor.setPosition(math.radians(-act_pan))
        if tilt_motor:
            tilt_motor.setPosition(math.radians(act_tilt))

    def set_flywheel_speed(speed_mps: float, active: bool):
        nonlocal is_spinning
        if flywheel_left and flywheel_right:
            if active:
                wheel_rad_s = float(speed_mps) * 246.0
                flywheel_left.setVelocity(wheel_rad_s)
                flywheel_right.setVelocity(-wheel_rad_s)
                is_spinning = True
            elif is_spinning:
                flywheel_left.setVelocity(0.0)
                flywheel_right.setVelocity(0.0)
                is_spinning = False

    # Hedef Dilim & Yan Ruzgar Bozucusu Durumu
    target_spec = parse_target_spec(target_spec_env) if target_spec_env else None
    if target_spec is None:
        target_spec = PRESET_TARGETS[2] if world_is_rotating else PRESET_TARGETS[1]
    wind_mps = float(np.clip(float(wind_env), -3.0, 3.0)) if wind_env else 0.0

    WIND_SIDE_DRAG_K = CONFIG.ballistics.wind_side_drag_k

    if abs(wind_mps) > 1e-3:
        hud.log_event(f"[WIND] CROSSWIND: {wind_mps:+.1f} m/s", (0, 191, 255))
    if world_is_rotating:
        hud.log_event(
            f"[TARGET] ROTATING WORLD {target_spec.label} @ {rotating_speed_dps:+.1f} DPS (AUTO-DETECT)",
            (0, 215, 255),
        )
    elif target_spec.label != "BULL":
        hud.log_event(f"[TARGET] {target_spec.label} ({target_spec.expected_points} PTS)", (255, 215, 0))

    pan_cmd_deg = 0.0
    tilt_cmd_deg = 0.0
    est_pan_out = 0.0
    est_tilt_out = 0.0
    board_rot_deg = 0.0
    is_spinning = False
    total_darts = 0
    is_estop = False
    last_valid_dist_m = CONFIG.board.nominal_distance_m
    dist_m = last_valid_dist_m
    lidar_window = collections.deque(maxlen=3)
    lidar_valid = False
    locked_dist_m = None
    target_tilt_offset = 2.0
    target_speed_mps = CONFIG.ballistics.default_speed_mps
    d_flight = CONFIG.board.nominal_distance_m
    los_tilt_at_lock = 0.0
    is_locked = False

    lock_counter = 0
    LOCK_THRESHOLD_FRAMES = CONFIG.board.lock_threshold_frames
    prev_locked = False
    target_lost_counter = 0
    is_moving_detected = bool(getattr(tracker, "is_rotating_mode", False))
    prev_tracker_rot_mode = is_moving_detected

    def reset_target_lock_state(reset_ballistics: bool = False, cancel_now: Optional[float] = None) -> None:
        nonlocal lock_counter, is_locked, prev_locked, locked_dist_m
        if engagement.is_active and cancel_now is not None:
            engagement.cancel(now=cancel_now)
        elif engagement.is_active:
            engagement.abort(clear_cooldown=True)
        set_flywheel_speed(0.0, False)
        if hasattr(tracker, "reset_motion_detector"):
            tracker.reset_motion_detector()
        if reset_ballistics:
            ballistics.reset_feedback()
        lock_counter = 0
        is_locked = False
        prev_locked = False
        locked_dist_m = None

    WINDOW_NAME = "Turret Dart - Webots Digital Twin"
    if not headless:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 960, 540)

    active_darts = []
    stuck_darts = []
    telemetry_rows = []

    def spawn_dart(v0_mps: float):
        nonlocal total_darts
        total_darts += 1
        head_pos = kafa_node.getPosition() if kafa_node else [0.0, 0.0, 1.0131]
        head_rot = kafa_node.getOrientation() if kafa_node else [1, 0, 0, 0, 1, 0, 0, 0, 1]

        fx, fy, fz = head_rot[1], head_rot[4], head_rot[7]

        # Namlu ucundan firlat (CAD v10: +0.075m ileri, +0.0256m yukari)
        sx = head_pos[0] + head_rot[1] * 0.075 + head_rot[2] * 0.0256
        sy = head_pos[1] + head_rot[4] * 0.075 + head_rot[5] * 0.0256
        sz = head_pos[2] + head_rot[7] * 0.075 + head_rot[8] * 0.0256

        vx = fx * v0_mps
        vy = fy * v0_mps
        vz = fz * v0_mps

        R_pitch90 = [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ]
        R_comb = [
            [sum(head_rot[3 * r + k] * R_pitch90[k][c] for k in range(3)) for c in range(3)]
            for r in range(3)
        ]
        rot_str = rot_matrix_to_axis_angle(R_comb)

        dart_vrml = f"""
        DEF DART_{total_darts} Solid {{
          translation {sx:.4f} {sy:.4f} {sz:.4f}
          rotation {rot_str}
          children [
            DEF DART_SHAPE Pose {{
              children [
                Shape {{
                  appearance PBRAppearance {{
                    baseColor 0.1 0.45 0.95
                    roughness 0.4
                    metalness 0.1
                  }}
                  geometry Cylinder {{
                    height 0.072
                    radius 0.006
                  }}
                }}
              ]
            }}
          ]
          name "dart_{total_darts}"
          contactMaterial "dart_foam"
          physics Physics {{
            density -1
            mass {CONFIG.ballistics.projectile_mass_kg:.5f}
            centerOfMass [
              0 0 0
            ]
            inertiaMatrix [
              1e-05 1e-05 1e-05
              0 0 0
            ]
            damping Damping {{
              linear 0.0
              angular 0.10
            }}
          }}
        }}
        """
        if root_children:
            root_children.importMFNodeFromString(-1, dart_vrml)
            new_dart = robot.getFromDef(f"DART_{total_darts}")
            if not new_dart:
                new_dart = root_children.getMFNode(-1)

            if new_dart:
                new_dart.setVelocity([vx, vy, vz, 0.0, 0.0, 0.0])
                active_darts.append([new_dart, robot.getTime(), [sx, sy, sz]])
                print(f"[FIRE] Dart #{total_darts} released! Velocity: {v0_mps:.1f} m/s")

    prev_wall_t = time.perf_counter()
    live_fps = 31.0

    while robot.step(timestep) != -1:
        step_start_wall = time.perf_counter()
        sim_t = robot.getTime()

        now_wall = time.perf_counter()
        dt_wall = now_wall - prev_wall_t
        prev_wall_t = now_wall
        if dt_wall > 0.001:
            live_fps = 0.90 * live_fps + 0.10 * (1.0 / dt_wall)

        # Ham sensor + kamera verisini oku ve 96 ms gozlem gecikme kuyrugundan cek
        tilt_raw_deg = math.degrees(tilt_sensor.getValue()) if tilt_sensor else tilt_cmd_deg
        pan_raw_deg = -math.degrees(pan_sensor.getValue()) if pan_sensor else pan_cmd_deg
        raw_lidar_val = lidar.getValue() if lidar else None

        frame_raw = None
        if camera:
            cam_data = camera.getImage()
            if cam_data:
                img_np = np.frombuffer(cam_data, np.uint8).reshape((cam_h, cam_w, 4))
                frame_raw = cv2.cvtColor(img_np, cv2.COLOR_BGRA2BGR)
        if frame_raw is None:
            frame_raw = np.zeros((cam_h, cam_w, 3), dtype=np.uint8)

        _, (frame_bgr, _, tilt_sensor_deg, obs_lidar_val, obs_board_rot_deg) = plant.push_and_get_observation(
            sim_t, (frame_raw, pan_raw_deg, tilt_raw_deg, raw_lidar_val, board_rot_deg)
        )

        # Gozlem projeksiyonunda 96 ms gecikmeli obs_board_rot_deg kullanilir (gecikmesiz faz sizintisi yok)
        if world_is_rotating:
            obs_theta_rot = math.radians(float(obs_board_rot_deg))
            cos_o, sin_o = math.cos(obs_theta_rot), math.sin(obs_theta_rot)
            obs_eff_dx_m = target_spec.dx_m * cos_o - target_spec.dz_m * sin_o
            obs_eff_dz_m = target_spec.dx_m * sin_o + target_spec.dz_m * cos_o
            cur_theta_rot = math.radians(board_rot_deg)
            cos_r, sin_r = math.cos(cur_theta_rot), math.sin(cur_theta_rot)
            eff_dx_m = target_spec.dx_m * cos_r - target_spec.dz_m * sin_r
            eff_dz_m = target_spec.dx_m * sin_r + target_spec.dz_m * cos_r
        else:
            obs_eff_dx_m = target_spec.dx_m
            obs_eff_dz_m = target_spec.dz_m
            cur_theta_rot = 0.0
            eff_dx_m = target_spec.dx_m
            eff_dz_m = target_spec.dz_m

        # Once tahtayi ve secili dilimi tespit et, sonra pan kapili 3-kare medyan LiDAR oku
        detection = detector.detect(frame_bgr, tilt_deg=tilt_sensor_deg)

        aim_px = detection.center_px
        err_pan_deg = float(detection.err_pan_deg)
        err_tilt_deg = float(detection.err_tilt_deg)
        if detection.detected and detection.bbox is not None and (
            abs(obs_eff_dx_m) > 1e-5 or abs(obs_eff_dz_m) > 1e-5
        ):
            aim_px = target_offset_to_pixel(detection.bbox, detection.center_px, obs_eff_dx_m, obs_eff_dz_m)
            fx_dyn = CONFIG.camera.compute_fx(cam_w)
            fy_dyn = CONFIG.camera.compute_fy(cam_h)
            err_pan_deg = math.degrees(math.atan((aim_px[0] - cam_w * 0.5) / max(1.0, fx_dyn)))
            err_tilt_deg = math.degrees(math.atan(-(aim_px[1] - cam_h * 0.5) / max(1.0, fy_dyn)))

        if detection.detected and hasattr(tracker, "update_target_motion"):
            board_r_px = float(getattr(detection, "board_radius_px", 0.0) or 0.0)
            if board_r_px <= 1.0 and detection.bbox is not None:
                board_r_px = 0.5 * max(
                    1.0,
                    float(detection.bbox[2] - detection.bbox[0]),
                    float(detection.bbox[3] - detection.bbox[1]),
                )
            now_rot_mode = bool(
                tracker.update_target_motion(
                    aim_px=aim_px,
                    board_center_px=detection.center_px,
                    board_radius_px=board_r_px,
                    dt=dt,
                )
            )
            if now_rot_mode != prev_tracker_rot_mode:
                hud.log_event(
                    "[TRACK] ROTATING POLICY ACTIVE" if now_rot_mode else "[TRACK] STATIC POLICY ACTIVE",
                    (0, 215, 255) if now_rot_mode else (0, 255, 128),
                )
                prev_tracker_rot_mode = now_rot_mode
            is_moving_detected = now_rot_mode
        else:
            is_moving_detected = bool(getattr(tracker, "is_rotating_mode", False))
            prev_tracker_rot_mode = is_moving_detected

        BOARD_OFFSET_M = CONFIG.board.board_surface_offset_m
        if obs_lidar_val is not None and obs_lidar_val > 0.0:
            lidar_board_dist = float(obs_lidar_val) + BOARD_OFFSET_M
        else:
            lidar_board_dist = 0.0

        beam_on_board = (
            detection.detected
            and abs(err_pan_deg) < 2.5
            and abs(err_tilt_deg) < 2.5
            and (CONFIG.board.lidar_range_min_m <= lidar_board_dist <= CONFIG.board.lidar_range_max_m)
        )
        if beam_on_board:
            lidar_window.append(lidar_board_dist)
            dist_m = float(np.median(lidar_window))
            last_valid_dist_m = dist_m
            lidar_valid = True
        else:
            dist_m = last_valid_dist_m
            if len(lidar_window) == 0 and not is_locked and not engagement.is_active:
                lidar_valid = False

        if (is_locked or engagement.is_active) and locked_dist_m is not None:
            dist_m = locked_dist_m

        # 2. ASAMA: Balistik Parametreleri (Uretim Saf RLBallistics + CAD v10 3B namlu ucu kinematigi)
        if not engagement.is_active:
            err_t_now = float(err_tilt_deg) if detection.detected else 0.0
            d_flight, delta_z_m = compute_dart_3d_geometry(
                dist_m,
                tilt_sensor_deg,
                err_tilt_deg=err_t_now,
                target_tilt_hint_deg=target_tilt_offset,
            )
            launch_params = ballistics.compute_launch_parameters(d_flight, delta_z_m=delta_z_m)
            target_tilt_offset = launch_params.tilt_offset_deg
            target_speed_mps = launch_params.speed_mps

        # 1. ASAMA & ANGAJMAN: Takip -> Otomatik PRE_AIM -> READY -> ARM -> (RL FIRE) -> FIRING -> RECOVER
        if is_estop:
            lock_counter = 0
            is_locked = False
            prev_locked = False
            locked_dist_m = None
            pan_cmd_deg = 0.0
            tilt_cmd_deg = 0.0
            set_flywheel_speed(0.0, False)
            drive_motors(0.0, 0.0)

        elif engagement.is_active:
            if engagement.phase in ("PRE_AIM", "READY", "ARMED"):
                engagement.moving_mode = is_moving_detected
            target_lost_counter = 0 if detection.detected else (target_lost_counter + 1)
            if (
                engagement.phase in ("PRE_AIM", "READY")
                and not engagement.is_cancelling
                and target_lost_counter >= 10
                and (
                    engagement.moving_mode
                    or abs(engagement.applied_super_elevation - los_tilt_at_lock) < 8.0
                )
            ):
                engagement.cancel(now=sim_t)
                set_flywheel_speed(0.0, False)
                lock_counter = 0
                is_locked = False
                prev_locked = False
                locked_dist_m = None
                hud.log_event("[ABORT] TARGET LOST - PRE-AIM CANCELLED", (0, 60, 255))
            else:
                rl_fire = None
                track_step_pan = 0.0
                track_step_tilt = 0.0
                if (
                    engagement.moving_mode
                    and not engagement.is_cancelling
                    and engagement.phase in ("READY", "ARMED")
                    and detection.detected
                ):
                    ballistic_pan_off = float(engagement._applied_pan_trim_deg)
                    ballistic_tilt_off = float(engagement.active_fire_tilt - los_tilt_at_lock)
                    err_pan_eff = err_pan_deg + ballistic_pan_off
                    err_tilt_eff = err_tilt_deg + ballistic_tilt_off
                    fx_dyn = CONFIG.camera.compute_fx(cam_w)
                    fy_dyn = CONFIG.camera.compute_fy(cam_h)
                    cx_eff = cam_w * 0.5 + fx_dyn * math.tan(math.radians(err_pan_eff))
                    cy_eff = cam_h * 0.5 - fy_dyn * math.tan(math.radians(err_tilt_eff))
                    track_step_pan, track_step_tilt, _ = tracker.compute(
                        cx=cx_eff,
                        cy=cy_eff,
                        center_x=cam_w // 2,
                        center_y=cam_h // 2,
                        screen_w=cam_w,
                        screen_h=cam_h,
                        distance_m=dist_m,
                        dt=dt,
                    )
                    if hasattr(tracker, "set_fire_context"):
                        tracker.set_fire_context(
                            target_radius_m=target_spec_radius_m(target_spec),
                            dist_m=float(dist_m),
                            speed_mps=float(engagement.active_fire_speed),
                            det_conf=float(detection.confidence),
                            shot_unc=compute_shot_uncertainty(
                                ballistics.shot_idx,
                                ballistics.prev_err_x_m,
                                ballistics.prev_err_z_m,
                            ),
                        )
                    rl_fire, _ = tracker.predict_fire()

                prev_phase = engagement.phase
                eng_step = engagement.update(
                    now=sim_t,
                    current_tilt=plant.servo_lag_tilt_deg,
                    dt=dt,
                    has_tilt_feedback=True,
                    rl_fire=rl_fire,
                    track_step_pan=track_step_pan,
                    track_step_tilt=track_step_tilt,
                )
                pan_cmd_deg = float(np.clip(pan_cmd_deg + eng_step.step_pan, PAN_MIN_DEG, PAN_MAX_DEG))
                tilt_cmd_deg = float(np.clip(tilt_cmd_deg + eng_step.step_tilt, TILT_MIN_DEG, TILT_MAX_DEG))
                drive_motors(pan_cmd_deg, tilt_cmd_deg)

                # Donanim guvenligi: volan yalnizca ARMED (STATE_LOCKED) ve FIRING (STATE_FIRING) fazinda doner
                set_flywheel_speed(
                    eng_step.active_fire_speed,
                    active=(eng_step.cmd_state in (STATE_LOCKED, STATE_FIRING)),
                )

                if prev_phase == "PRE_AIM" and eng_step.phase == "READY":
                    hud.log_event("[READY] BALLISTIC POSE REACHED - [Y] FIRE / [N] CANCEL (FLYWHEEL OFF)", (0, 255, 128))

                if eng_step.just_fired:
                    actual_tilt_now = math.degrees(tilt_sensor.getValue()) if tilt_sensor else est_tilt_out
                    spawn_dart(v0_mps=eng_step.active_fire_speed)
                    hud.log_event(
                        f"[FIRE] DART #{total_darts} -> {target_spec.label} ({eng_step.active_fire_speed:.1f} M/S @ {actual_tilt_now:+.1f} DEG)",
                        (0, 255, 128),
                    )

                if eng_step.is_finished:
                    tracker.reset()
                    locked_dist_m = None
                    lock_counter = 0
                    is_locked = False
                    prev_locked = False
                    set_flywheel_speed(0.0, False)

        else:
            set_flywheel_speed(0.0, False)
            if engagement.is_in_cooldown(sim_t):
                lock_counter = 0
                is_locked = False
                prev_locked = False
                locked_dist_m = None

            if detection.detected:
                target_lost_counter = 0
                cx, cy = aim_px
                d_pan, d_tilt, locked_cand = tracker.compute(
                    cx=cx,
                    cy=cy,
                    center_x=cam_w // 2,
                    center_y=cam_h // 2,
                    screen_w=cam_w,
                    screen_h=cam_h,
                    distance_m=dist_m,
                    dt=dt,
                )
                pan_cmd_deg = float(np.clip(pan_cmd_deg + d_pan, PAN_MIN_DEG, PAN_MAX_DEG))
                tilt_cmd_deg = float(np.clip(tilt_cmd_deg + d_tilt, TILT_MIN_DEG, TILT_MAX_DEG))
                drive_motors(pan_cmd_deg, tilt_cmd_deg)

                lock_thresh_now = 8 if is_moving_detected else LOCK_THRESHOLD_FRAMES
                if not engagement.is_in_cooldown(sim_t):
                    locked_step = (
                        locked_cand or (abs(err_pan_deg) < 1.6 and abs(err_tilt_deg) < 1.6)
                        if is_moving_detected
                        else locked_cand
                    )
                    if locked_step:
                        lock_counter = min(lock_thresh_now, lock_counter + 1)
                    else:
                        lock_counter = max(0, lock_counter - 1)
                    is_locked = (lock_counter >= lock_thresh_now)
                else:
                    is_locked = False

                if is_locked:
                    if locked_dist_m is None:
                        locked_dist_m = dist_m
                        hud.log_event(f"[LOCK] RANGE FROZEN: {locked_dist_m:.2f}m", (0, 255, 200))
                    dist_m = locked_dist_m
                    if not prev_locked:
                        hud.log_event(f"[AIM] {target_spec.label} LOCKED ({target_tilt_offset:+.1f} DEG)", (0, 255, 128))

                    if lidar_valid:
                        pan_trim_now = ballistics.compute_pan_trim_deg(
                            d_flight, target_speed_mps, external_wind_mps=wind_mps
                        )
                        fine_pan = (0.85 * err_pan_deg) if (not is_moving_detected and abs(err_pan_deg) < 2.0) else 0.0
                        total_pan_trim = float(np.clip(fine_pan + pan_trim_now, -12.0, 12.0))
                        bl_p = float(FCS_CONFIG.actuator.backlash_deg)
                        if (not is_moving_detected) and bl_p > 0.0 and abs(total_pan_trim) > 0.05:
                            desired_pan_out = est_pan_out + total_pan_trim
                            needed_pan_cmd = desired_pan_out + math.copysign(0.5 * bl_p, total_pan_trim)
                            total_pan_trim = float(np.clip(needed_pan_cmd - pan_cmd_deg, -12.0, 12.0))
                        half_bl_t = 0.5 * FCS_CONFIG.actuator.backlash_deg
                        tilt_dir = target_tilt_offset - est_tilt_out
                        bl_comp_t = math.copysign(half_bl_t, tilt_dir) if abs(tilt_dir) > 0.05 else 0.0
                        super_elev = float(np.clip(target_tilt_offset + bl_comp_t, TILT_MIN_DEG, TILT_MAX_DEG))
                        los_tilt_at_lock = float(tilt_sensor_deg) + (float(err_tilt_deg) if detection.detected else 0.0)
                        ok, pre_msg = engagement.begin_pre_aim(
                            now=sim_t,
                            tilt_at_lock=plant.servo_lag_tilt_deg,
                            fire_speed=target_speed_mps,
                            fire_tilt=target_tilt_offset,
                            super_elevation=super_elev,
                            pan_at_lock=pan_cmd_deg,
                            pan_trim_deg=total_pan_trim,
                            moving_mode=is_moving_detected,
                        )
                        if ok:
                            hud.log_event(f"[PRE-AIM] {pre_msg}", (0, 215, 255))
                else:
                    locked_dist_m = None

                prev_locked = is_locked
            else:
                target_lost_counter += 1
                lock_counter = max(0, lock_counter - 1)
                is_locked = False
                prev_locked = False
                locked_dist_m = None

                if target_lost_counter >= 10:
                    tracker.on_target_lost()
                    pan_cmd_deg *= 0.96
                    tilt_cmd_deg *= 0.96
                    if abs(pan_cmd_deg) < 0.05:
                        pan_cmd_deg = 0.0
                    if abs(tilt_cmd_deg) < 0.05:
                        tilt_cmd_deg = 0.0
                    drive_motors(pan_cmd_deg, tilt_cmd_deg)

        if telemetry_path:
            telemetry_rows.append({
                "sim_time_sec": f"{sim_t:.3f}",
                "target_detected": 1 if detection.detected else 0,
                "err_pan": f"{err_pan_deg:.4f}",
                "err_tilt": f"{err_tilt_deg:.4f}",
                "is_locked": 1 if is_locked else 0,
                "cmd_pan_deg": f"{pan_cmd_deg:.4f}",
                "cmd_tilt_deg": f"{tilt_cmd_deg:.4f}",
            })

        # Ucus Sirasinda Karesel Surukleme + Yan Ruzgar Kuvveti & 20 Alt Adimli 3B CCD
        if active_darts:
            board_pos = np.array(board_node.getPosition(), dtype=np.float64) if board_node else None
            rot_flat = board_node.getOrientation() if board_node else None
            board_rot = (
                np.array(rot_flat, dtype=np.float64).reshape(3, 3)
                if rot_flat and len(rot_flat) == 9
                else np.eye(3, dtype=np.float64)
            )
            board_face_local_y = BOARD_FACE_LOCAL_Y

            for entry in list(active_darts):
                dart_node, spawn_t, prev_pos = entry
                try:
                    vel_w = dart_node.getVelocity()
                    if vel_w and len(vel_w) >= 3:
                        f_air = compute_quadratic_drag_force(
                            vel_w[:3],
                            CONFIG.ballistics.projectile_mass_kg,
                            CONFIG.ballistics.drag_k,
                            substeps=physics_substeps,
                        )
                        if abs(wind_mps) > 1e-3:
                            v_rel_x = wind_mps - float(vel_w[0])
                            f_air[0] += (
                                CONFIG.ballistics.projectile_mass_kg
                                * WIND_SIDE_DRAG_K
                                * abs(v_rel_x)
                                * v_rel_x
                                * physics_substeps
                            )
                        dart_node.addForce(f_air, False)

                    dart_pos = np.array(dart_node.getPosition(), dtype=np.float64)
                    if board_pos is None:
                        entry[2] = [float(dart_pos[0]), float(dart_pos[1]), float(dart_pos[2])]
                        continue

                    vel = dart_node.getVelocity()
                    hit_board, impact_lx, impact_lz = check_dartboard_ccd_3d(
                        prev_pos,
                        dart_pos,
                        board_pos,
                        board_rot=board_rot,
                        board_face_local_y=board_face_local_y,
                        dart_half_length_m=0.036,
                        board_radius_m=CONFIG.board.board_radius_m,
                        velocity_world=vel,
                        substeps=20,
                    )

                    entry[2] = [float(dart_pos[0]), float(dart_pos[1]), float(dart_pos[2])]

                    if hit_board:
                        if world_is_rotating:
                            cos_r, sin_r = math.cos(cur_theta_rot), math.sin(cur_theta_rot)
                            board_dx = impact_lx * cos_r + impact_lz * sin_r
                            board_dz = -impact_lx * sin_r + impact_lz * cos_r
                        else:
                            board_dx, board_dz = impact_lx, impact_lz
                        score, ring_name = score_board_impact_2d(board_dx, board_dz)
                        err_x_m = impact_lx - eff_dx_m
                        err_z_m = impact_lz - eff_dz_m
                        tgt_err_m = math.hypot(err_x_m, err_z_m)
                        is_target_hit = (
                            (ring_name == target_spec.label)
                            or (target_spec.label == "BULL" and ring_name == "BULLSEYE")
                        )
                        match_tag = "TARGET HIT" if is_target_hit else "OFF-TARGET"
                        if not is_moving_detected:
                            ballistics.record_shot_feedback(
                                err_z_m,
                                d_flight,
                                horizontal_err_m=err_x_m,
                                speed_mps=engagement.active_fire_speed,
                                external_wind_mps=wind_mps,
                            )
                        hud.record_shot(score, ring_name)
                        hud.log_event(
                            f"[SCORE] {ring_name} (+{score}) [{match_tag}] | tgt {target_spec.label} (err {tgt_err_m*100:.1f} cm)",
                            (0, 255, 128) if is_target_hit else (255, 215, 0),
                        )
                        pan_trim_disp = ballistics.compute_pan_trim_deg(
                            d_flight, engagement.active_fire_speed, external_wind_mps=wind_mps
                        )
                        print(
                            f"[IMPACT] {ring_name} (+{score} pts) [{match_tag}] | Target: {target_spec.label} | "
                            f"dX: {err_x_m*100:+.2f} cm | dZ: {err_z_m*100:+.2f} cm | "
                            f"2D Trim: pan={pan_trim_disp:+.2f} tilt={ballistics.feedback_tilt_trim_deg:+.2f} deg | "
                            f"Total: {hud.total_score}"
                        )
                        pinned_local = np.array([impact_lx, board_face_local_y - 0.036, impact_lz], dtype=np.float64)
                        pinned_pos = (board_pos + board_rot @ pinned_local).tolist()
                        try:
                            dart_node.setVelocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                            phys_f = dart_node.getField("physics")
                            if phys_f:
                                phys_f.removeSF()
                            bo_f = dart_node.getField("boundingObject")
                            if bo_f and bo_f.getSFNode() is not None:
                                bo_f.removeSF()
                            trans_d = dart_node.getField("translation")
                            if trans_d:
                                trans_d.setSFVec3f(pinned_pos)
                        except Exception:
                            pass
                        active_darts.remove(entry)
                        stuck_darts.append((dart_node, sim_t, board_dx, board_dz))
                    elif (sim_t - spawn_t) > 2.2:
                        hud.record_shot(0, "MISS")
                        hud.log_event("[RESULT] SHOT MISSED BOARD (0 PTS)", (0, 60, 255))
                        print("[MISS] Dart missed dartboard.")
                        active_darts.remove(entry)
                        stuck_darts.append((dart_node, sim_t, None, None))
                except Exception:
                    pass

        if world_is_rotating:
            board_rot_deg = (board_rot_deg + rotating_speed_dps * dt) % 360.0
            theta_rot = math.radians(board_rot_deg)
            if board_rotor_rot is not None:
                board_rotor_rot.setSFRotation([0.0, -1.0, 0.0, theta_rot])
        else:
            theta_rot = 0.0

        for item in list(stuck_darts):
            d_node, finish_t, b_dx, b_dz = item
            try:
                if (sim_t - finish_t) > 1.5:
                    d_node.remove()
                    stuck_darts.remove(item)
                elif world_is_rotating and b_dx is not None and board_node is not None:
                    cos_r, sin_r = math.cos(theta_rot), math.sin(theta_rot)
                    b_pos = np.array(board_node.getPosition(), dtype=np.float64)
                    rot_f = board_node.getOrientation()
                    b_rot = (
                        np.array(rot_f, dtype=np.float64).reshape(3, 3)
                        if rot_f and len(rot_f) == 9
                        else np.eye(3, dtype=np.float64)
                    )
                    rot_local = np.array(
                        [
                            b_dx * cos_r - b_dz * sin_r,
                            BOARD_FACE_LOCAL_Y - 0.036,
                            b_dx * sin_r + b_dz * cos_r,
                        ],
                        dtype=np.float64,
                    )
                    trans_d = d_node.getField("translation")
                    if trans_d:
                        trans_d.setSFVec3f((b_pos + b_rot @ rot_local).tolist())
            except Exception:
                if item in stuck_darts:
                    stuck_darts.remove(item)

        if not headless:
            lock_thresh_disp = 8 if is_moving_detected else LOCK_THRESHOLD_FRAMES
            lock_ratio = float(lock_counter / max(1, lock_thresh_disp))
            disp_speed = engagement.active_fire_speed if engagement.is_active else target_speed_mps
            disp_tilt = engagement.applied_super_elevation if engagement.is_active else target_tilt_offset
            eng_phase = engagement.phase if (engagement.is_active and engagement.phase) else "IDLE"
            is_ready_hud = bool(engagement.is_active and engagement.phase == "READY")
            is_armed_hud = bool(engagement.is_active and engagement.phase == "ARMED")
            is_firing_hud = bool(
                engagement.is_active
                and engagement.phase in ("ARMED", "FIRING", "RECOVER")
                and not engagement.is_cancelling
            )
            rendered = hud.render(
                frame=frame_bgr,
                board_detected=detection.detected,
                bbox=detection.bbox,
                confidence=detection.confidence,
                distance_m=dist_m,
                err_pan_deg=err_pan_deg,
                err_tilt_deg=err_tilt_deg,
                fps=live_fps,
                is_locked=is_locked,
                firing=is_firing_hud,
                is_estop=is_estop,
                lock_ratio=lock_ratio,
                speed_mps=disp_speed,
                tilt_offset_deg=disp_tilt,
                center_px=aim_px,
                target_label=target_spec.label,
                wind_mps=wind_mps,
                pan_trim_deg=ballistics.compute_pan_trim_deg(
                    d_flight, target_speed_mps, external_wind_mps=wind_mps
                ),
                tilt_trim_deg=ballistics.feedback_tilt_trim_deg,
                lidar_valid=lidar_valid,
                lidar_strength=1500 if lidar_valid else 0,
                show_wind=True,
                eng_phase=eng_phase,
                is_ready=is_ready_hud,
                is_armed=is_armed_hud,
                moving_mode=is_moving_detected,
            )
            cv2.imshow(WINDOW_NAME, rendered)

            elapsed_step = time.perf_counter() - step_start_wall
            rem_ms = int(round((dt - elapsed_step) * 1000.0))
            wait_ms = max(1, min(33, rem_ms)) if rem_ms > 0 else 1
            cv_k = cv2.waitKey(wait_ms) & 0xFF
        else:
            cv_k = 255

        keys_pressed = []
        wb_k = keyboard.getKey()
        while wb_k > 0:
            keys_pressed.append(wb_k)
            wb_k = keyboard.getKey()
        if cv_k not in (255, 0):
            keys_pressed.append(cv_k)
        if auto_fire and engagement.is_active and engagement.phase == "READY" and not active_darts and not stuck_darts:
            keys_pressed.append(ord("Y"))

        should_break = False
        for k in keys_pressed:
            if getattr(hud, "target_input_active", False):
                if k == 32:
                    hud.target_input_active = False
                    hud.target_input_buffer = ""
                elif k == 27:
                    hud.target_input_active = False
                    hud.target_input_buffer = ""
                    hud.log_event("[TARGET] INPUT CANCELLED", (180, 180, 180))
                    continue
                elif k in (10, 13):
                    raw_t = getattr(hud, "target_input_buffer", "").strip()
                    hud.target_input_active = False
                    hud.target_input_buffer = ""
                    if raw_t:
                        parsed_t = parse_target_spec(raw_t)
                        if parsed_t is not None:
                            if engagement.is_active and engagement.phase == "FIRING":
                                hud.log_event("[WARN] CANNOT SWITCH TARGET WHILE FIRING", (0, 60, 255))
                            else:
                                target_spec = parsed_t
                                reset_target_lock_state(reset_ballistics=True, cancel_now=sim_t)
                                hud.log_event(
                                    f"[TARGET] {parsed_t.label} ({parsed_t.expected_points} PTS)",
                                    (255, 215, 0),
                                )
                                print(f"[TARGET] Selected {parsed_t.label} ({parsed_t.expected_points} PTS)")
                        else:
                            hud.log_event(f"[WARN] INVALID TARGET: {raw_t}", (0, 60, 255))
                    continue
                elif k in (8, 127):
                    hud.target_input_buffer = getattr(hud, "target_input_buffer", "")[:-1]
                    continue
                elif 32 < k < 127 and chr(k).isalnum():
                    if len(getattr(hud, "target_input_buffer", "")) < 12:
                        hud.target_input_buffer = getattr(hud, "target_input_buffer", "") + chr(k).upper()
                    continue
                else:
                    continue

            if k == 32:
                is_estop = not is_estop
                if is_estop:
                    hud.log_event("[E-STOP] MOTORS HALTED & ZEROED", (0, 60, 255))
                    engagement.abort(clear_cooldown=True)
                    lock_counter = 0
                    is_locked = False
                    prev_locked = False
                    locked_dist_m = None
                    set_flywheel_speed(0.0, False)
                    tracker.reset()
                    detector.reset()
                    plant.reset()
                    lidar_window.clear()
                    lidar_valid = False
                    pan_cmd_deg = 0.0
                    tilt_cmd_deg = 0.0
                    est_pan_out = 0.0
                    est_tilt_out = 0.0
                    drive_motors(0.0, 0.0)
                else:
                    hud.log_event("[E-STOP] DISENGAGED - RESUMING ALIGNMENT", (0, 255, 128))

            elif k in (ord("Y"), ord("y")):
                if is_estop:
                    hud.log_event("[WARN] CANNOT FIRE - E-STOP ACTIVE", (0, 60, 255))
                elif engagement.is_active and engagement.phase in ("PRE_AIM", "READY") and not engagement.is_cancelling:
                    det_ok = True if (not engagement.moving_mode) else bool(detection.detected)
                    if det_ok and lidar_valid:
                        ok, reason = engagement.arm(now=sim_t)
                        if ok:
                            hud.log_event(f"[AUTH] {reason} ({target_spec.label})", (0, 191, 255))
                    else:
                        hud.log_event("[WARN] CANNOT FIRE - TARGET OR LIDAR LOST", (0, 0, 255))
                elif not engagement.is_active:
                    hud.log_event("[WARN] CANNOT FIRE - BOARD NOT LOCKED", (0, 0, 255))

            elif k in (ord("N"), ord("n")):
                lock_counter = 0
                is_locked = False
                prev_locked = False
                locked_dist_m = None
                set_flywheel_speed(0.0, False)
                if engagement.is_active:
                    engagement.cancel(now=sim_t)
                    hud.log_event("[ABORT] SHOT CANCELLED BY OPERATOR - FLYWHEEL OFF", (0, 60, 255))
                else:
                    engagement.cancel(now=sim_t)

            elif ord("1") <= k <= ord("6"):
                preset = PRESET_TARGETS.get(k - ord("0"))
                if preset is not None:
                    if engagement.is_active and engagement.phase == "FIRING":
                        hud.log_event("[WARN] CANNOT SWITCH TARGET WHILE FIRING", (0, 60, 255))
                    else:
                        target_spec = preset
                        reset_target_lock_state(reset_ballistics=True, cancel_now=sim_t)
                        hud.log_event(
                            f"[TARGET] {preset.label} ({preset.expected_points} PTS)",
                            (255, 215, 0),
                        )
                        print(f"[TARGET] Selected {preset.label} ({preset.expected_points} PTS)")

            elif k in (ord("T"), ord("t")):
                hud.target_input_active = True
                hud.target_input_buffer = ""
                hud.log_event("[TARGET] TYPE TARGET (e.g. T20, D16, BULL) + ENTER / ESC", (255, 215, 0))

            elif k in (ord("W"), ord("w")):
                if engagement.is_active and engagement.phase == "FIRING":
                    hud.log_event("[WARN] CANNOT CHANGE WIND WHILE FIRING", (0, 60, 255))
                else:
                    wind_mps = float(np.clip(round(wind_mps + 0.5, 2), -3.0, 3.0))
                    ballistics.reset_wind_feedback()
                    if engagement.is_active and engagement.phase in ("PRE_AIM", "READY", "ARMED"):
                        reset_target_lock_state(reset_ballistics=False, cancel_now=sim_t)
                    hud.log_event(f"[WIND] CROSSWIND: {wind_mps:+.1f} m/s", (0, 191, 255))
                    print(f"[WIND] Crosswind set to {wind_mps:+.1f} m/s")

            elif k in (ord("X"), ord("x")):
                if engagement.is_active and engagement.phase == "FIRING":
                    hud.log_event("[WARN] CANNOT CHANGE WIND WHILE FIRING", (0, 60, 255))
                else:
                    wind_mps = float(np.clip(round(wind_mps - 0.5, 2), -3.0, 3.0))
                    ballistics.reset_wind_feedback()
                    if engagement.is_active and engagement.phase in ("PRE_AIM", "READY", "ARMED"):
                        reset_target_lock_state(reset_ballistics=False, cancel_now=sim_t)
                    hud.log_event(f"[WIND] CROSSWIND: {wind_mps:+.1f} m/s", (0, 191, 255))
                    print(f"[WIND] Crosswind set to {wind_mps:+.1f} m/s")

            elif k in (ord("Z"), ord("z")):
                if engagement.is_active and engagement.phase == "FIRING":
                    hud.log_event("[WARN] CANNOT CHANGE WIND WHILE FIRING", (0, 60, 255))
                else:
                    wind_mps = 0.0
                    ballistics.reset_wind_feedback()
                    if engagement.is_active and engagement.phase in ("PRE_AIM", "READY", "ARMED"):
                        reset_target_lock_state(reset_ballistics=False, cancel_now=sim_t)
                    hud.log_event("[WIND] CROSSWIND: 0.0 m/s (CALM)", (180, 180, 180))
                    print("[WIND] Crosswind cleared (0.0 m/s)")

            elif k in (ord("O"), ord("o")):
                if engagement.is_active and engagement.phase == "FIRING":
                    hud.log_event("[WARN] CANNOT TOGGLE ROTATION WHILE FIRING", (0, 60, 255))
                else:
                    if abs(rotating_speed_dps) < 1e-6:
                        rotating_speed_dps = 30.0
                    elif rotating_speed_dps > 0.0:
                        rotating_speed_dps = -30.0
                    else:
                        rotating_speed_dps = 0.0
                    world_is_rotating = abs(rotating_speed_dps) > 1e-6
                    if world_is_rotating and target_spec.label == "BULL":
                        target_spec = PRESET_TARGETS[2]
                    reset_target_lock_state(reset_ballistics=True, cancel_now=sim_t)
                    if world_is_rotating:
                        hud.log_event(
                            f"[TARGET] ROTATING WORLD {target_spec.label} @ {rotating_speed_dps:+.1f} DPS (AUTO-DETECT)",
                            (0, 215, 255),
                        )
                        print(f"[TARGET] Rotating mode ON: {target_spec.label} @ {rotating_speed_dps:+.1f} deg/s")
                    else:
                        board_rot_deg = 0.0
                        if board_rotor_rot is not None:
                            board_rotor_rot.setSFRotation([0.0, -1.0, 0.0, 0.0])
                        hud.log_event(f"[TARGET] STATIC {target_spec.label} (0.0 DPS)", (180, 180, 180))
                        print(f"[TARGET] Rotating mode OFF: static {target_spec.label}")

            elif k in (ord("R"), ord("r")):
                if board_node:
                    rand_y = float(np.random.uniform(1.25, 2.65))
                    rand_x = float(np.random.uniform(-0.40, 0.40))
                    rand_dz = float(np.random.uniform(-0.20, 0.30))
                    board_z = 1.05 + rand_dz

                    if desk_node:
                        trans_desk = desk_node.getField("translation")
                        if trans_desk:
                            trans_desk.setSFVec3f([rand_x, rand_y, rand_dz])

                    trans_board = board_node.getField("translation")
                    if trans_board:
                        trans_board.setSFVec3f([rand_x, rand_y, board_z])

                    for item in list(active_darts) + list(stuck_darts):
                        try:
                            item[0].remove()
                        except Exception:
                            pass
                    active_darts.clear()
                    stuck_darts.clear()

                    engagement.abort(clear_cooldown=True)
                    set_flywheel_speed(0.0, False)
                    lock_counter = 0
                    locked_dist_m = None
                    lidar_window.clear()
                    lidar_valid = False
                    last_valid_dist_m = CONFIG.board.nominal_distance_m
                    dist_m = last_valid_dist_m
                    target_lost_counter = 0
                    is_locked = False
                    prev_locked = False
                    tracker.reset()
                    detector.reset()
                    ballistics.reset_feedback()
                    if not world_is_rotating:
                        board_rot_deg = 0.0
                        if board_rotor_rot is not None:
                            board_rotor_rot.setSFRotation([0.0, -1.0, 0.0, 0.0])
                    hud.log_event(
                        f"[BOARD] RELOCATED ({rand_y:.2f}m | Z:{board_z:.2f}m)",
                        (200, 210, 220),
                    )

            elif k in (ord("Q"), ord("q"), 27):
                should_break = True
                break

        if should_break:
            break
        if max_sim_time is not None and sim_t >= max_sim_time:
            break

    if telemetry_path and telemetry_rows:
        import csv
        out_csv = Path(telemetry_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(telemetry_rows[0].keys()))
            writer.writeheader()
            writer.writerows(telemetry_rows)

    if not headless:
        cv2.destroyAllWindows()
    elif max_sim_time is not None:
        robot.simulationQuit(0)


if __name__ == "__main__":
    main()
