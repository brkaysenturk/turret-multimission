"""
================================================================================
DART CHALLENGE: WEBOTS TARET KONTROLCUSU (HIYERARSIK 2-ASAMALI MIMARI)
================================================================================
1. Asama: Model 1 (DartTracker - PPO) ile dart tahtasinin tam merkezindeki
          bullseye noktasina kilitlenir.
2. Asama: Hedef kilitlendiginde LiDAR mesafesine ve tahta kot farkina gore:
          - Mutlak Atis Egim Acisi (Tilt Offset)
          - Dinamik Volan Surucu Hizi (Muzzle Velocity)
          ile dart tahtasinin merkezini vurur ve 20 alt adimli 3B CCD ile
          halka puanini (50/25/20/10/5) okuyup RL geri bildirimi gunceller.
================================================================================
"""

import collections
import sys
import os
import math
import time
from pathlib import Path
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
from turret_fcs.config import CONFIG as FCS_CONFIG
from turret_dart.config import CONFIG
from turret_dart.dartboard_targets import (
    PRESET_TARGETS,
    parse_target_spec,
    score_board_impact_2d,
    target_offset_to_pixel,
)
from turret_dart.yolo.dart_detector import DartDetector
from turret_dart.dart_tracker import DartTracker
from turret_dart.rl_ballistics import RLBallistics, compute_dart_3d_geometry
from turret_dart.dart_hud import DartHUD

BOARD_FACE_LOCAL_Y = -0.012  # turret_dart.wbt front texture yuzeyi (-0.011 - 0.001)
PAN_MIN_DEG = CONFIG.hardware.pan_min_deg - CONFIG.hardware.pan_center_deg
PAN_MAX_DEG = CONFIG.hardware.pan_max_deg - CONFIG.hardware.pan_center_deg
TILT_MIN_DEG = CONFIG.hardware.tilt_min_deg - CONFIG.hardware.tilt_center_deg
TILT_MAX_DEG = CONFIG.hardware.tilt_max_deg - CONFIG.hardware.tilt_center_deg


def rot_matrix_to_axis_angle(R):
    """3x3 donus matrisini Webots eksen-aci [x, y, z, angle] formatina cevirir."""
    trace = R[0][0] + R[1][1] + R[2][2]
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    theta = math.acos(cos_theta)
    if abs(theta) < 1e-4:
        return "0 0 1 0"
    sin_theta = math.sin(theta)
    x = (R[2][1] - R[1][2]) / (2.0 * sin_theta)
    y = (R[0][2] - R[2][0]) / (2.0 * sin_theta)
    z = (R[1][0] - R[0][1]) / (2.0 * sin_theta)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm < 1e-6:
        return "0 0 1 0"
    return f"{x/norm:.4f} {y/norm:.4f} {z/norm:.4f} {theta:.4f}"


def main():
    robot = Supervisor()
    basic_step = int(robot.getBasicTimeStep())
    if basic_step > 0:
        steps_32ms = max(1, round(32.0 / basic_step))
        timestep = steps_32ms * basic_step
    else:
        timestep = 32
    dt = timestep / 1000.0

    print("=" * 65)
    print(f"[WEBOTS] DARTBOARD BULLSEYE CHALLENGE (2-STAGE RL) | Timestep: {timestep}ms ({1.0/dt:.1f} FPS)")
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
    desk_node = robot.getFromDef("DART_DESK")
    kafa_node = robot.getFromDef("KAFA_BLOGU")
    root_children = robot.getRoot().getField("children")

    headless = os.environ.get("DART_HEADLESS", "0").strip() == "1"
    auto_fire = os.environ.get("DART_AUTO_FIRE", "0").strip() == "1"
    max_sim_time_env = os.environ.get("DART_MAX_SIM_TIME", "").strip()
    max_sim_time = float(max_sim_time_env) if max_sim_time_env else None
    tuning_json = os.environ.get("DART_TUNING_JSON", "").strip() or None
    telemetry_path = os.environ.get("DART_TELEMETRY_CSV", "").strip() or None
    target_x_env = os.environ.get("DART_TARGET_X", "").strip()
    target_y_env = os.environ.get("DART_TARGET_Y", "").strip()
    target_z_env = os.environ.get("DART_TARGET_Z", "").strip()
    wind_env = os.environ.get("DART_WIND_MPS", "").strip()
    target_spec_env = os.environ.get("DART_TARGET", "").strip()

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
    tracker = DartTracker(params_path=tuning_json)
    ballistics = RLBallistics()
    hud = DartHUD()
    hud.log_event("[SYS] DARTBOARD DIGITAL TWIN READY", (0, 255, 128))
    hud.log_event("[RL] PPO TRACKER + RK4 & 2D ONLINE ILC ACTIVE", (0, 215, 255))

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
        act_pan, act_tilt = plant.step_command(cmd_pan, cmd_tilt)
        if pan_motor:
            pan_motor.setPosition(math.radians(-act_pan))
        if tilt_motor:
            tilt_motor.setPosition(math.radians(act_tilt))

    # Hedef Dilim & Yan Ruzgar Bozucusu Durumu
    target_spec = parse_target_spec(target_spec_env) if target_spec_env else None
    if target_spec is None:
        target_spec = PRESET_TARGETS[1]  # Varsayilan: BULL (50)
    wind_mps = float(np.clip(float(wind_env), -3.0, 3.0)) if wind_env else 0.0

    # 72mm x 13mm x 1.25g sunger dart yanal surukleme katsayisi (SSOT)
    WIND_SIDE_DRAG_K = CONFIG.ballistics.wind_side_drag_k

    if abs(wind_mps) > 1e-3:
        hud.log_event(f"[WIND] CROSSWIND: {wind_mps:+.1f} m/s", (0, 191, 255))
    if target_spec.label != "BULL":
        hud.log_event(f"[TARGET] {target_spec.label} ({target_spec.expected_points} PTS)", (255, 215, 0))

    pan_cmd_deg = 0.0
    tilt_cmd_deg = 0.0
    applied_pan_deg = 0.0
    is_spinning = False
    shot_in_progress = False
    dart_spawned = False
    shot_time = 0.0
    total_darts = 0
    is_estop = False
    active_fire_speed = CONFIG.ballistics.default_speed_mps
    active_fire_tilt = 2.0
    applied_tilt_deg = 0.0
    last_valid_dist_m = CONFIG.board.nominal_distance_m
    dist_m = last_valid_dist_m
    lidar_window = collections.deque(maxlen=3)
    locked_dist_m = None
    target_tilt_offset = 2.0
    target_speed_mps = CONFIG.ballistics.default_speed_mps
    is_locked = False

    lock_counter = 0
    LOCK_THRESHOLD_FRAMES = CONFIG.board.lock_threshold_frames
    t_fire_ready = CONFIG.ballistics.spinup_time_s + CONFIG.ballistics.settle_time_s
    t_fire_end = t_fire_ready + CONFIG.ballistics.firing_pulse_s
    t_total_seq = t_fire_end + CONFIG.ballistics.recovery_time_s
    prev_locked = False
    target_lost_counter = 0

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
          boundingObject USE DART_SHAPE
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

        _, (frame_bgr, _, tilt_sensor_deg, obs_lidar_val) = plant.push_and_get_observation(
            sim_t, (frame_raw, pan_raw_deg, tilt_raw_deg, raw_lidar_val)
        )

        # Once tahtayi ve secili dilimi tespit et, sonra pan kapili 3-kare medyan LiDAR oku
        detection = detector.detect(frame_bgr, tilt_deg=tilt_sensor_deg)

        aim_px = detection.center_px
        err_pan_deg = float(detection.err_pan_deg)
        err_tilt_deg = float(detection.err_tilt_deg)
        if detection.detected and detection.bbox is not None and (
            abs(target_spec.dx_m) > 1e-5 or abs(target_spec.dz_m) > 1e-5
        ):
            aim_px = target_offset_to_pixel(detection.bbox, detection.center_px, target_spec.dx_m, target_spec.dz_m)
            fx_dyn = CONFIG.camera.compute_fx(cam_w)
            fy_dyn = CONFIG.camera.compute_fy(cam_h)
            err_pan_deg = math.degrees(math.atan((aim_px[0] - cam_w * 0.5) / max(1.0, fx_dyn)))
            err_tilt_deg = math.degrees(math.atan(-(aim_px[1] - cam_h * 0.5) / max(1.0, fy_dyn)))

        BOARD_OFFSET_M = CONFIG.board.board_surface_offset_m
        cos_tilt = max(0.5, math.cos(math.radians(tilt_sensor_deg)))
        if obs_lidar_val is not None and obs_lidar_val > 0.0:
            lidar_board_dist = (float(obs_lidar_val) + BOARD_OFFSET_M) * cos_tilt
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
        else:
            dist_m = last_valid_dist_m

        if (is_locked or shot_in_progress) and locked_dist_m is not None:
            dist_m = locked_dist_m

        # 1. ASAMA: Model 1 (DartTracker / RLController) ile Hedef Dilim Merkezleme
        is_locked = False
        if not is_estop:
            if detection.detected and not shot_in_progress:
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

                if locked_cand:
                    lock_counter = min(LOCK_THRESHOLD_FRAMES, lock_counter + 1)
                else:
                    lock_counter = max(0, lock_counter - 1)

                is_locked = (lock_counter >= LOCK_THRESHOLD_FRAMES)
                if is_locked:
                    if locked_dist_m is None:
                        locked_dist_m = dist_m
                        hud.log_event(f"[LOCK] RANGE FROZEN: {locked_dist_m:.2f}m", (0, 255, 200))
                    dist_m = locked_dist_m
                    if not prev_locked:
                        hud.log_event(f"[AIM] {target_spec.label} LOCKED ({target_tilt_offset:+.1f} DEG)", (0, 255, 128))
                elif not shot_in_progress:
                    locked_dist_m = None

                prev_locked = is_locked
            elif not detection.detected and not shot_in_progress:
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
        else:
            lock_counter = 0
            is_locked = False
            locked_dist_m = None
            pan_cmd_deg = 0.0
            tilt_cmd_deg = 0.0
            drive_motors(0.0, 0.0)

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

        # 2. ASAMA: Balistik Parametreleri (Uretim RLBallistics + CAD v10 3B namlu ucu kinematigi)
        if not shot_in_progress:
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

        # Atis ve Toparlanma Sekansi (CONFIG.ballistics zamanlamalari)
        if shot_in_progress and not is_estop:
            time_since_trigger = sim_t - shot_time
            if not dart_spawned:
                drive_motors(applied_pan_deg, applied_tilt_deg)
            elif time_since_trigger >= t_fire_end:
                drive_motors(pan_cmd_deg, tilt_cmd_deg)

            actual_pan = -math.degrees(pan_sensor.getValue()) if pan_sensor else plant.backlash_pan_out
            actual_tilt = math.degrees(tilt_sensor.getValue()) if tilt_sensor else plant.backlash_tilt_out
            pan_settled = (
                abs(plant.servo_lag_pan_deg - applied_pan_deg) < 0.4
                and abs(actual_pan - plant.backlash_pan_out) < 0.5
            )
            tilt_settled = (
                abs(plant.servo_lag_tilt_deg - applied_tilt_deg) < 0.4
                and abs(actual_tilt - plant.backlash_tilt_out) < 0.5
            )

            if ((pan_settled and tilt_settled and time_since_trigger >= t_fire_ready) or (time_since_trigger >= 1.25)) and not dart_spawned:
                dart_spawned = True
                spawn_dart(v0_mps=active_fire_speed)
                hud.log_event(
                    f"[FIRE] DART #{total_darts} -> {target_spec.label} ({active_fire_speed:.1f} M/S @ {actual_tilt:+.1f} DEG)",
                    (0, 255, 128),
                )

            if time_since_trigger > t_total_seq:
                shot_in_progress = False
                dart_spawned = False
                locked_dist_m = None
                if is_spinning and flywheel_left and flywheel_right:
                    flywheel_left.setVelocity(0.0)
                    flywheel_right.setVelocity(0.0)
                    is_spinning = False
                drive_motors(pan_cmd_deg, tilt_cmd_deg)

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
            # ODE 4ms sekme yarisini onlemek icin 32ms oncesinde yakalama marji (0.036 yariboy + 0.032 marj)
            capture_local_y = board_face_local_y - 0.068

            for entry in list(active_darts):
                dart_node, spawn_t, prev_pos = entry
                try:
                    # Karesel aerodinamik surukleme + yan ruzgar kuvveti (+X yonunde wind_mps)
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

                    prev_vec = np.array(prev_pos, dtype=np.float64)
                    prev_local = board_rot.T @ (prev_vec - board_pos)
                    curr_local = board_rot.T @ (dart_pos - board_pos)

                    hit_board = False
                    impact_lx = float(curr_local[0])
                    impact_lz = float(curr_local[2])

                    # 1. 32 ms kareler arasindaki ucus dogru parcasini yerel tahta ekseninde 20 alt adimda tara
                    for step_i in range(1, 21):
                        alpha_s = step_i / 20.0
                        loc_i = prev_local + alpha_s * (curr_local - prev_local)
                        if capture_local_y <= loc_i[1] <= 0.08:
                            r_i = math.hypot(float(loc_i[0]), float(loc_i[2]))
                            if r_i <= CONFIG.board.board_radius_m + 0.012:
                                hit_board = True
                                impact_lx = float(loc_i[0])
                                impact_lz = float(loc_i[2])
                                break

                    # 2. Ek sigorta: ODE ara adimda (4 ms) carptirip geri sektirdiyse hiz dususunden yakala
                    if not hit_board:
                        vel = dart_node.getVelocity()
                        vel_local = board_rot.T @ np.array(vel[:3], dtype=np.float64) if vel else np.zeros(3)
                        r_curr = math.hypot(float(curr_local[0]), float(curr_local[2]))
                        if (
                            -0.14 <= curr_local[1] <= 0.06
                            and r_curr <= CONFIG.board.board_radius_m + 0.015
                            and float(vel_local[1]) <= 0.8
                        ):
                            hit_board = True
                            impact_lx = float(curr_local[0])
                            impact_lz = float(curr_local[2])

                    entry[2] = [float(dart_pos[0]), float(dart_pos[1]), float(dart_pos[2])]

                    if hit_board:
                        score, ring_name = score_board_impact_2d(impact_lx, impact_lz)
                        err_x_m = impact_lx - target_spec.dx_m
                        err_z_m = impact_lz - target_spec.dz_m
                        tgt_err_m = math.hypot(err_x_m, err_z_m)
                        ballistics.record_shot_feedback(
                            err_z_m,
                            d_flight,
                            horizontal_err_m=err_x_m,
                            speed_mps=active_fire_speed,
                            external_wind_mps=wind_mps,
                        )
                        hud.record_shot(score, ring_name)
                        hud.log_event(
                            f"[SCORE] {ring_name} (+{score}) | tgt {target_spec.label} (err {tgt_err_m*100:.1f} cm)",
                            (0, 255, 128) if score >= 25 else (255, 215, 0),
                        )
                        pan_trim_disp = ballistics.compute_pan_trim_deg(
                            dist_m, active_fire_speed, external_wind_mps=wind_mps
                        )
                        print(
                            f"[IMPACT] {ring_name} (+{score} pts) | Target: {target_spec.label} | "
                            f"dX: {err_x_m*100:+.2f} cm | dZ: {err_z_m*100:+.2f} cm | "
                            f"2D Trim: pan={pan_trim_disp:+.2f} tilt={ballistics.feedback_tilt_trim_deg:+.2f} deg | "
                            f"Total: {hud.total_score}"
                        )
                        # Cirt yapismasi: yerel on yuzeye hizala ve fiziksel carpismayi sonlandir
                        pinned_local = np.array([impact_lx, board_face_local_y - 0.036, impact_lz], dtype=np.float64)
                        pinned_pos = (board_pos + board_rot @ pinned_local).tolist()
                        try:
                            dart_node.setVelocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                            phys_f = dart_node.getField("physics")
                            if phys_f:
                                phys_f.removeSF()
                            bo_f = dart_node.getField("boundingObject")
                            if bo_f:
                                bo_f.removeSF()
                            trans_d = dart_node.getField("translation")
                            if trans_d:
                                trans_d.setSFVec3f(pinned_pos)
                        except Exception:
                            pass
                        active_darts.remove(entry)
                        stuck_darts.append((dart_node, sim_t))
                    elif (sim_t - spawn_t) > 2.2:
                        hud.record_shot(0, "MISS")
                        hud.log_event("[RESULT] SHOT MISSED BOARD (0 PTS)", (0, 60, 255))
                        print("[MISS] Dart missed dartboard.")
                        active_darts.remove(entry)
                        stuck_darts.append((dart_node, sim_t))
                except Exception:
                    pass

        # Yapismis dartlari 1.5s sonra sonraki atis icin sahneden temizle
        for d_node, finish_t in list(stuck_darts):
            try:
                if (sim_t - finish_t) > 1.5:
                    d_node.remove()
                    stuck_darts.remove((d_node, finish_t))
            except Exception:
                if (d_node, finish_t) in stuck_darts:
                    stuck_darts.remove((d_node, finish_t))

        if not headless:
            lock_ratio = float(lock_counter / LOCK_THRESHOLD_FRAMES)
            disp_speed = active_fire_speed if shot_in_progress else target_speed_mps
            disp_tilt = active_fire_tilt if shot_in_progress else target_tilt_offset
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
                firing=shot_in_progress,
                is_estop=is_estop,
                lock_ratio=lock_ratio,
                speed_mps=disp_speed,
                tilt_offset_deg=disp_tilt,
                center_px=aim_px,
                target_label=target_spec.label,
                wind_mps=wind_mps,
                pan_trim_deg=ballistics.compute_pan_trim_deg(
                    dist_m, target_speed_mps, external_wind_mps=wind_mps
                ),
                tilt_trim_deg=ballistics.feedback_tilt_trim_deg,
                lidar_valid=(dist_m > 0.05),
                lidar_strength=1500 if dist_m > 0.05 else 0,
                show_wind=True,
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
        if auto_fire and is_locked and not shot_in_progress and not active_darts and not stuck_darts:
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
                            target_spec = parsed_t
                            lock_counter = 0
                            is_locked = False
                            locked_dist_m = None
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
                    shot_in_progress = False
                    dart_spawned = False
                    lock_counter = 0
                    is_locked = False
                    locked_dist_m = None
                    if flywheel_left and flywheel_right:
                        flywheel_left.setVelocity(0.0)
                        flywheel_right.setVelocity(0.0)
                        is_spinning = False
                    tracker.reset()
                    detector.reset()
                    plant.reset()
                    lidar_window.clear()
                    drive_motors(0.0, 0.0)
                else:
                    hud.log_event("[E-STOP] DISENGAGED - RESUMING ALIGNMENT", (0, 255, 128))

            elif k in (ord("Y"), ord("y")):
                if is_estop:
                    hud.log_event("[WARN] CANNOT FIRE - E-STOP ACTIVE", (0, 60, 255))
                elif not shot_in_progress:
                    if is_locked:
                        pan_trim_now = ballistics.compute_pan_trim_deg(
                            dist_m, target_speed_mps, external_wind_mps=wind_mps
                        )
                        if detection.detected and abs(err_pan_deg) < 2.0:
                            pan_cmd_deg = float(np.clip(pan_cmd_deg + 0.85 * err_pan_deg, PAN_MIN_DEG, PAN_MAX_DEG))
                        applied_pan_deg = float(np.clip(pan_cmd_deg + pan_trim_now, PAN_MIN_DEG, PAN_MAX_DEG))

                        active_fire_speed = target_speed_mps
                        active_fire_tilt = target_tilt_offset
                        applied_tilt_deg = float(np.clip(active_fire_tilt, TILT_MIN_DEG, TILT_MAX_DEG))
                        shot_in_progress = True
                        dart_spawned = False
                        shot_time = sim_t
                        hud.log_event(
                            f"[AUTH] SHOT INITIATED: {target_spec.label} | {applied_tilt_deg:+.1f} DEG @ {active_fire_speed:.1f} M/S | PAN TRIM {pan_trim_now:+.1f} DEG",
                            (0, 191, 255),
                        )

                        wheel_rad_s = active_fire_speed * 246.0
                        if flywheel_left and flywheel_right:
                            flywheel_left.setVelocity(wheel_rad_s)
                            flywheel_right.setVelocity(-wheel_rad_s)
                            is_spinning = True
                        drive_motors(applied_pan_deg, applied_tilt_deg)
                    else:
                        hud.log_event("[WARN] CANNOT FIRE - BOARD NOT LOCKED", (0, 0, 255))

            elif k in (ord("N"), ord("n")):
                lock_counter = 0
                is_locked = False
                locked_dist_m = None
                if shot_in_progress:
                    shot_in_progress = False
                    dart_spawned = False
                    if flywheel_left and flywheel_right:
                        flywheel_left.setVelocity(0.0)
                        flywheel_right.setVelocity(0.0)
                        is_spinning = False
                    drive_motors(pan_cmd_deg, tilt_cmd_deg)
                    hud.log_event("[ABORT] SHOT CANCELLED BY OPERATOR", (0, 60, 255))

            elif ord("1") <= k <= ord("6"):
                preset = PRESET_TARGETS.get(k - ord("0"))
                if preset is not None:
                    target_spec = preset
                    lock_counter = 0
                    is_locked = False
                    locked_dist_m = None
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
                wind_mps = float(np.clip(round(wind_mps + 0.5, 2), -3.0, 3.0))
                ballistics.reset_wind_feedback()
                hud.log_event(f"[WIND] CROSSWIND: {wind_mps:+.1f} m/s", (0, 191, 255))
                print(f"[WIND] Crosswind set to {wind_mps:+.1f} m/s")

            elif k in (ord("X"), ord("x")):
                wind_mps = float(np.clip(round(wind_mps - 0.5, 2), -3.0, 3.0))
                ballistics.reset_wind_feedback()
                hud.log_event(f"[WIND] CROSSWIND: {wind_mps:+.1f} m/s", (0, 191, 255))
                print(f"[WIND] Crosswind set to {wind_mps:+.1f} m/s")

            elif k in (ord("Z"), ord("z")):
                wind_mps = 0.0
                ballistics.reset_wind_feedback()
                hud.log_event("[WIND] CROSSWIND: 0.0 m/s (CALM)", (180, 180, 180))
                print("[WIND] Crosswind cleared (0.0 m/s)")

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

                    shot_in_progress = False
                    dart_spawned = False
                    if is_spinning and flywheel_left and flywheel_right:
                        flywheel_left.setVelocity(0.0)
                        flywheel_right.setVelocity(0.0)
                        is_spinning = False

                    lock_counter = 0
                    locked_dist_m = None
                    lidar_window.clear()
                    last_valid_dist_m = CONFIG.board.nominal_distance_m
                    dist_m = last_valid_dist_m
                    target_lost_counter = 0
                    is_locked = False
                    prev_locked = False
                    tracker.reset()
                    detector.reset()
                    ballistics.reset_feedback()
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
