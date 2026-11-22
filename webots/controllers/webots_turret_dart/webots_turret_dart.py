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
for p in [str(project_root), str(dart_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from turret_dart.config import CONFIG
from turret_dart.dartboard_targets import (
    PRESET_TARGETS,
    parse_target_spec,
    score_board_impact_2d,
    target_offset_to_pixel,
)
from turret_dart.yolo.dart_detector import DartDetector
from turret_dart.dart_tracker import DartTracker
from turret_dart.rl_ballistics import RLBallistics
from turret_dart.dart_hud import DartHUD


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
    models_dir = project_root / "turret_dart" / "rl" / "models"
    webots_npz = models_dir / "webots_dart_ballistic_policy.npz"
    model2_name = "webots_dart_ballistic_policy.npz" if webots_npz.exists() else "dart_ballistic_policy.npz"
    ballistics = RLBallistics(models_dir=models_dir, model_name=model2_name)
    hud = DartHUD()
    hud.log_event("[SYS] DARTBOARD DIGITAL TWIN READY", (0, 255, 128))
    hud.log_event("[RL] TRACKER + 2D WINDAGE & SECTOR TARGETING ONLINE", (0, 215, 255))

    # Hedef Dilim & Yan Ruzgar Bozucusu Durumu
    target_spec = parse_target_spec(target_spec_env) if target_spec_env else None
    if target_spec is None:
        target_spec = PRESET_TARGETS[1]  # Varsayilan: BULL (50)
    wind_mps = float(np.clip(float(wind_env), -3.0, 3.0)) if wind_env else 0.0

    # 72mm x 13mm x 1.25g sunger dart yanal surukleme katsayisi (k_side = 0.5*rho*Cd*A/m)
    WIND_SIDE_DRAG_K = 0.53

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
    locked_dist_m = None
    target_tilt_offset = 2.0
    target_speed_mps = CONFIG.ballistics.default_speed_mps
    is_locked = False

    lock_counter = 0
    LOCK_THRESHOLD_FRAMES = 12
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
                    radius 0.0065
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
            mass 0.00125
            centerOfMass [
              0 0 0
            ]
            inertiaMatrix [
              1e-05 1e-05 1e-05
              0 0 0
            ]
            damping Damping {{
              linear 0.05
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

        if pan_sensor:
            _ = -math.degrees(pan_sensor.getValue())
        tilt_sensor_deg = math.degrees(tilt_sensor.getValue()) if tilt_sensor else tilt_cmd_deg

        # Ground Truth Mesafe (taret ekseninden tahta on yuzune)
        gt_dist = CONFIG.board.nominal_distance_m
        if board_node and kafa_node:
            bp = board_node.getPosition()
            hp = kafa_node.getPosition()
            gt_dist = float(math.hypot(bp[0] - hp[0], (bp[1] - 0.016) - hp[1]))

        BOARD_OFFSET_M = CONFIG.board.board_surface_offset_m
        cos_tilt = max(0.5, math.cos(math.radians(tilt_sensor_deg)))
        raw_lidar = lidar.getValue() if lidar else (gt_dist / cos_tilt - BOARD_OFFSET_M)
        lidar_board_dist = (raw_lidar + BOARD_OFFSET_M) * cos_tilt

        beam_on_board = (0.5 <= lidar_board_dist <= 3.5) and (abs(lidar_board_dist - gt_dist) <= 0.25)
        if beam_on_board:
            last_valid_dist_m = lidar_board_dist
            dist_m = lidar_board_dist
        else:
            if abs(last_valid_dist_m - gt_dist) <= 0.20:
                dist_m = last_valid_dist_m
            else:
                last_valid_dist_m = gt_dist
                dist_m = gt_dist

        if (is_locked or shot_in_progress) and locked_dist_m is not None:
            dist_m = locked_dist_m

        frame_bgr = None
        if camera:
            cam_data = camera.getImage()
            if cam_data:
                img_np = np.frombuffer(cam_data, np.uint8).reshape((cam_h, cam_w, 4))
                frame_bgr = cv2.cvtColor(img_np, cv2.COLOR_BGRA2BGR)

        if frame_bgr is None:
            frame_bgr = np.zeros((cam_h, cam_w, 3), dtype=np.uint8)

        detection = detector.detect(frame_bgr, tilt_deg=tilt_sensor_deg)

        # Secilen hedef dilim (BULL, T20, D16 vb.) piksel ve acisal hata hesabi
        aim_px = detection.center_px
        err_pan_deg = float(detection.err_pan_deg)
        err_tilt_deg = float(detection.err_tilt_deg)
        if detection.detected and detection.bbox is not None and (
            abs(target_spec.dx_m) > 1e-5 or abs(target_spec.dz_m) > 1e-5
        ):
            aim_px = target_offset_to_pixel(detection.bbox, detection.center_px, target_spec.dx_m, target_spec.dz_m)
            err_pan_deg = math.degrees(math.atan((aim_px[0] - cam_w * 0.5) / max(1.0, CONFIG.camera.fx)))
            err_tilt_deg = math.degrees(math.atan((aim_px[1] - cam_h * 0.5) / max(1.0, CONFIG.camera.fy)))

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
                pan_cmd_deg = float(np.clip(pan_cmd_deg + d_pan, -75.0, 75.0))
                tilt_cmd_deg = float(np.clip(tilt_cmd_deg + d_tilt, -25.0, 35.0))

                if pan_motor:
                    pan_motor.setPosition(math.radians(-pan_cmd_deg))
                if tilt_motor:
                    tilt_motor.setPosition(math.radians(tilt_cmd_deg))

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
                        hud.log_event(f"[AIM] {target_spec.label} LOCKED ({target_tilt_offset:+.1f} deg)", (0, 255, 128))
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
                    if pan_motor:
                        pan_motor.setPosition(math.radians(-pan_cmd_deg))
                    if tilt_motor:
                        tilt_motor.setPosition(math.radians(tilt_cmd_deg))
        else:
            lock_counter = 0
            is_locked = False
            locked_dist_m = None
            pan_cmd_deg = 0.0
            tilt_cmd_deg = 0.0

        if telemetry_path:
            telemetry_rows.append({
                "sim_time_sec": f"{sim_t:.3f}",
                "target_detected": 1 if detection.detected else 0,
                "err_pan": f"{detection.err_pan_deg:.4f}",
                "err_tilt": f"{detection.err_tilt_deg:.4f}",
                "is_locked": 1 if is_locked else 0,
                "cmd_pan_deg": f"{pan_cmd_deg:.4f}",
                "cmd_tilt_deg": f"{tilt_cmd_deg:.4f}",
            })

        # 2. ASAMA: Balistik Parametreleri (RLBallistics)
        if not shot_in_progress:
            delta_z_camera = dist_m * math.tan(math.radians(tilt_cmd_deg))
            delta_z_m = delta_z_camera - CONFIG.ballistics.camera_to_muzzle_z_m
            launch_params = ballistics.compute_launch_parameters(dist_m, delta_z_m=delta_z_m)
            target_tilt_offset = launch_params.tilt_offset_deg
            target_speed_mps = launch_params.speed_mps

        # Atis ve Toparlanma Sekansi
        if shot_in_progress and not is_estop:
            time_since_trigger = sim_t - shot_time
            actual_pan = -math.degrees(pan_sensor.getValue()) if pan_sensor else applied_pan_deg
            actual_tilt = math.degrees(tilt_sensor.getValue()) if tilt_sensor else applied_tilt_deg
            pan_settled = abs(actual_pan - applied_pan_deg) < 0.35
            tilt_settled = abs(actual_tilt - applied_tilt_deg) < 0.25

            if ((pan_settled and tilt_settled and time_since_trigger >= 0.75) or (time_since_trigger >= 1.25)) and not dart_spawned:
                dart_spawned = True
                spawn_dart(v0_mps=active_fire_speed)
                hud.log_event(
                    f"[FIRE] DART #{total_darts} -> {target_spec.label} ({active_fire_speed:.1f} m/s @ {actual_tilt:+.1f} deg)",
                    (0, 255, 128),
                )

            if time_since_trigger > 1.38:
                shot_in_progress = False
                dart_spawned = False
                locked_dist_m = None
                if is_spinning and flywheel_left and flywheel_right:
                    flywheel_left.setVelocity(0.0)
                    flywheel_right.setVelocity(0.0)
                    is_spinning = False
                if pan_motor:
                    pan_motor.setPosition(math.radians(-pan_cmd_deg))
                if tilt_motor:
                    tilt_motor.setPosition(math.radians(tilt_cmd_deg))

        # Ucus Sirasinda Yan Ruzgar Bozucusu & 20 Alt Adimli 3B Yerel-Tahta CCD
        if board_node and active_darts:
            board_pos = np.array(board_node.getPosition(), dtype=np.float64)
            rot_flat = board_node.getOrientation()
            board_rot = (
                np.array(rot_flat, dtype=np.float64).reshape(3, 3)
                if rot_flat and len(rot_flat) == 9
                else np.eye(3, dtype=np.float64)
            )
            board_face_local_y = -0.016
            # ODE 4ms sekme yarisini onlemek icin 32ms oncesinde yakalama marji (0.036 yariboy + 0.032 marj)
            capture_local_y = board_face_local_y - 0.068

            for entry in list(active_darts):
                dart_node, spawn_t, prev_pos = entry
                try:
                    # Yan ruzgar aerodinamik kuvveti (+X yonunde wind_mps)
                    if abs(wind_mps) > 1e-3:
                        vel_w = dart_node.getVelocity()
                        if vel_w and len(vel_w) >= 6:
                            v_rel_x = wind_mps - float(vel_w[0])
                            dv_x = WIND_SIDE_DRAG_K * abs(v_rel_x) * v_rel_x * dt
                            dart_node.setVelocity([
                                float(vel_w[0]) + dv_x,
                                float(vel_w[1]),
                                float(vel_w[2]),
                                float(vel_w[3]),
                                float(vel_w[4]),
                                float(vel_w[5]),
                            ])

                    dart_pos = np.array(dart_node.getPosition(), dtype=np.float64)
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
                        ballistics.record_shot_feedback(err_z_m, dist_m, horizontal_err_m=err_x_m)
                        hud.record_shot(score, ring_name)
                        hud.log_event(
                            f"[SCORE] {ring_name} (+{score}) | tgt {target_spec.label} (err {tgt_err_m*100:.1f} cm)",
                            (0, 255, 128) if score >= 25 else (255, 215, 0),
                        )
                        print(
                            f"[IMPACT] {ring_name} (+{score} pts) | Target: {target_spec.label} | "
                            f"dX: {err_x_m*100:+.2f} cm | dZ: {err_z_m*100:+.2f} cm | "
                            f"2D Trim: pan={ballistics.feedback_pan_trim_deg:+.2f} tilt={ballistics.feedback_tilt_trim_deg:+.2f} deg | "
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
                        break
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
                pan_trim_deg=ballistics.feedback_pan_trim_deg,
                tilt_trim_deg=ballistics.feedback_tilt_trim_deg,
            )
            cv2.imshow(WINDOW_NAME, rendered)

            elapsed_step = time.perf_counter() - step_start_wall
            rem_ms = int(round((dt - elapsed_step) * 1000.0))
            wait_ms = max(1, min(33, rem_ms)) if rem_ms > 0 else 1
            cv_k = cv2.waitKey(wait_ms) & 0xFF
        else:
            elapsed_step = time.perf_counter() - step_start_wall
            rem_s = dt - elapsed_step
            if rem_s > 0.001:
                time.sleep(rem_s)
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
            if k == 32:
                is_estop = not is_estop
                if is_estop:
                    hud.log_event("[SYS] SAFETY STOP ENGAGED", (0, 60, 255))
                    shot_in_progress = False
                    dart_spawned = False
                    lock_counter = 0
                    is_locked = False
                    locked_dist_m = None
                    if flywheel_left and flywheel_right:
                        flywheel_left.setVelocity(0.0)
                        flywheel_right.setVelocity(0.0)
                        is_spinning = False
                    if pan_motor:
                        pan_motor.setPosition(0.0)
                    if tilt_motor:
                        tilt_motor.setPosition(0.0)
                else:
                    hud.log_event("[SYS] SYSTEM RESUMED", (0, 255, 128))

            elif k in (ord("Y"), ord("y")):
                if not is_estop and not shot_in_progress:
                    if is_locked:
                        if detection.detected and abs(err_pan_deg) < 2.0:
                            pan_cmd_deg = float(np.clip(pan_cmd_deg + 0.85 * err_pan_deg, -75.0, 75.0))
                        applied_pan_deg = float(
                            np.clip(pan_cmd_deg + ballistics.feedback_pan_trim_deg, -75.0, 75.0)
                        )
                        if pan_motor:
                            pan_motor.setPosition(math.radians(-applied_pan_deg))

                        active_fire_speed = target_speed_mps
                        active_fire_tilt = target_tilt_offset
                        applied_tilt_deg = float(np.clip(active_fire_tilt, -20.0, 32.0))
                        shot_in_progress = True
                        dart_spawned = False
                        shot_time = sim_t
                        hud.log_event(
                            f"[FIRE] {target_spec.label} | {active_fire_speed:.1f} m/s | tilt {applied_tilt_deg:+.1f} | panTrim {ballistics.feedback_pan_trim_deg:+.1f}",
                            (0, 191, 255),
                        )

                        wheel_rad_s = active_fire_speed * 246.0
                        if flywheel_left and flywheel_right:
                            flywheel_left.setVelocity(wheel_rad_s)
                            flywheel_right.setVelocity(-wheel_rad_s)
                            is_spinning = True
                        if tilt_motor:
                            tilt_motor.setPosition(math.radians(applied_tilt_deg))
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
                    if pan_motor:
                        pan_motor.setPosition(math.radians(-pan_cmd_deg))
                    if tilt_motor:
                        tilt_motor.setPosition(math.radians(tilt_cmd_deg))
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
                try:
                    raw_t = input("[TARGET] Hedef puan/dilim girin (orn. BULL, T20, D16, 57, 32): ")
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
                except (EOFError, KeyboardInterrupt):
                    pass

            elif k in (ord("W"), ord("w")):
                wind_mps = float(np.clip(round(wind_mps + 0.5, 2), -3.0, 3.0))
                hud.log_event(f"[WIND] CROSSWIND: {wind_mps:+.1f} m/s", (0, 191, 255))
                print(f"[WIND] Crosswind set to {wind_mps:+.1f} m/s")

            elif k in (ord("X"), ord("x")):
                wind_mps = float(np.clip(round(wind_mps - 0.5, 2), -3.0, 3.0))
                hud.log_event(f"[WIND] CROSSWIND: {wind_mps:+.1f} m/s", (0, 191, 255))
                print(f"[WIND] Crosswind set to {wind_mps:+.1f} m/s")

            elif k in (ord("Z"), ord("z")):
                wind_mps = 0.0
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
                    new_dist = float(math.hypot(rand_x, rand_y - 0.016))
                    last_valid_dist_m = new_dist
                    dist_m = new_dist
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
