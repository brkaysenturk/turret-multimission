"""
================================================================================
BASKET CHALLENGE: WEBOTS TARET KONTROLCUSU (HIYERARSIK 2-ASAMALI MIMARI)
================================================================================
1. Asama: Model 1 (CupTracker - PPO) ile kupayi optik eksenin tam ortasina kilitler.
2. Asama: Hedef kilitlendiginde LiDAR mesafesine gore:
          - Dinamik Tilt Asirtma Acisi (Süper-elevasyon)
          - Dinamik Volan Sürücü Hizi (Muzzle Velocity)
          ile kupanin agzindan iceriye basket atar.
HUD: turret_fcs tasarimiyla tam uyumlu, Ingilizce, [RL CONTROLLER] banneri,
     Y: Fire, N: Abort, SPACE: E-Stop, ESC/Q: Quit kontrolleri.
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

# Proje koku ve basket/fcs modullerini sys.path'e ekle
project_root = Path(__file__).resolve().parents[3]
basket_dir = project_root / "turret_basket"
fcs_ctrl_dir = project_root / "webots" / "controllers" / "webots_turret_fcs"
for p in [str(project_root), str(basket_dir), str(fcs_ctrl_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from actuator_plant import WebotsActuatorPlant, compute_quadratic_drag_force
from turret_fcs.config import CONFIG as FCS_CONFIG
from turret_fcs.weights import ensure_webots_assets_for_supervisor
from turret_basket.config import CONFIG
from turret_basket.yolo.cup_detector import CupDetector
from turret_basket.cup_tracker import CupTracker
from turret_basket.rl_ballistics import (
    RLBallistics,
    check_cup_ccd_3d,
    compute_basket_3d_geometry,
    is_dart_settled_in_cup,
)
from turret_basket.basket_hud import BasketHUD

BARREL_WORLD_Z_M = 1.0387
CUP_HEIGHT_M = 0.1065
CUP_INNER_R_M = CONFIG.cup.inner_mouth_diameter_m / 2.0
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
    if ensure_webots_assets_for_supervisor(robot):
        return
    # 30 FPS kamera dongusu ile uyumlu 32 ms timestep (8 x 4 ms basicTimeStep)
    basic_step = int(robot.getBasicTimeStep())
    if basic_step > 0:
        steps_32ms = max(1, round(32.0 / basic_step))
        timestep = steps_32ms * basic_step
    else:
        timestep = 32
    dt = timestep / 1000.0

    print("=" * 65)
    print(f"[WEBOTS] CUP BASKET CHALLENGE (2-STAGE RL TURRET FCS) | Timestep: {timestep}ms ({1.0/dt:.1f} FPS)")
    print("=" * 65)

    # 1. Motor ve Sensor Baglantilari (hiz/gecikme siniri RLController + WebotsActuatorPlant icinde uygulanir)
    physics_substeps = max(1, round(timestep / basic_step)) if basic_step > 0 else 1
    pan_motor = robot.getDevice('pan_motor')
    tilt_motor = robot.getDevice('tilt_motor')
    pan_sensor = robot.getDevice('pan_sensor')
    tilt_sensor = robot.getDevice('tilt_sensor')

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

    # Kamera C270
    camera = robot.getDevice('c270')
    if camera:
        camera.enable(timestep)
        cam_w = camera.getWidth()
        cam_h = camera.getHeight()
    else:
        cam_w, cam_h = 640, 480

    # TF-Luna LiDAR
    lidar = robot.getDevice('tf_luna')
    if lidar:
        lidar.enable(timestep)

    # Klavye
    keyboard = robot.getKeyboard()
    keyboard.enable(timestep)

    # Volan Motorlari
    flywheel_left = robot.getDevice('flywheel_left')
    flywheel_right = robot.getDevice('flywheel_right')
    if flywheel_left and flywheel_right:
        flywheel_left.setPosition(float('inf'))
        flywheel_right.setPosition(float('inf'))
        flywheel_left.setVelocity(0.0)
        flywheel_right.setVelocity(0.0)

    # Dugum Baglantilari
    cup_node = robot.getFromDef("CUP")
    desk_node = robot.getFromDef("CUP_DESK")
    kafa_node = robot.getFromDef("KAFA_BLOGU")
    root_children = robot.getRoot().getField("children")

    # Ortam Degiskenleri (Optuna Webots Tuning ve Headless Destegi)
    headless = os.environ.get("CUP_HEADLESS", "0").strip() == "1"
    auto_fire = os.environ.get("CUP_AUTO_FIRE", "0").strip() == "1"
    max_sim_time_env = os.environ.get("CUP_MAX_SIM_TIME", "").strip()
    max_sim_time = float(max_sim_time_env) if max_sim_time_env else None
    tuning_json = os.environ.get("CUP_TUNING_JSON", "").strip() or None
    telemetry_path = os.environ.get("CUP_TELEMETRY_CSV", "").strip() or None
    target_x_env = os.environ.get("CUP_TARGET_X", "").strip()
    target_y_env = os.environ.get("CUP_TARGET_Y", "").strip()

    if target_x_env and target_y_env:
        tx = float(target_x_env)
        ty = float(target_y_env)
        if desk_node:
            trans_desk = desk_node.getField("translation")
            if trans_desk:
                trans_desk.setSFVec3f([0.0, ty, 0.0])
        if cup_node:
            trans_field = cup_node.getField("translation")
            if trans_field:
                trans_field.setSFVec3f([tx, ty, 0.71])
                print(f"[INIT] Cup repositioned by ENV: X={tx:.2f}m, Y={ty:.2f}m (Desk Y={ty:.2f}m)")

    # 2. Moduller: Tespitci, Model 1 (Tracker), Model 2 (Uretim RLBallistics) ve Modern HUD
    detector = CupDetector()
    tracker = CupTracker(params_path=tuning_json)  # 1. MODEL: turret-fcs PPO Agirliklari
    ballistics = RLBallistics()
    hud = BasketHUD()
    hud.log_event("[SYS] BASKET CHALLENGE DIGITAL TWIN READY", (0, 255, 128))
    hud.log_event("[RL] RESIDUAL RL CONTROLLER ACTIVE", (0, 215, 255))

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

    # Taret Aci, Kilit ve E-Stop Durumlari
    pan_cmd_deg = 0.0
    tilt_cmd_deg = 0.0
    is_spinning = False
    shot_in_progress = False
    dart_spawned = False
    shot_time = 0.0
    total_darts = 0
    is_estop = False
    active_fire_speed = CONFIG.ballistics.default_speed_mps
    active_fire_tilt = 21.8
    applied_tilt_deg = 0.0
    last_valid_dist_m = CONFIG.cup.nominal_distance_m
    dist_m = last_valid_dist_m
    lidar_window = collections.deque(maxlen=3)
    locked_dist_m = None
    target_tilt_offset = 21.8
    target_speed_mps = CONFIG.ballistics.default_speed_mps
    is_locked = False

    lock_counter = 0
    LOCK_THRESHOLD_FRAMES = CONFIG.cup.lock_threshold_frames
    t_fire_ready = CONFIG.ballistics.spinup_time_s + CONFIG.ballistics.settle_time_s
    t_fire_end = t_fire_ready + CONFIG.ballistics.firing_pulse_s
    t_total_seq = t_fire_end + CONFIG.ballistics.recovery_time_s
    prev_locked = False
    target_lost_counter = 0

    WINDOW_NAME = "Turret Basket - Webots Digital Twin"
    if not headless:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 960, 540)

    active_darts = []
    cleanup_darts = []
    telemetry_rows = []

    def spawn_dart(v0_mps: float, launch_pitch_deg: float = 21.5, target_dist_m: float = 1.60):
        nonlocal total_darts
        total_darts += 1
        head_pos = kafa_node.getPosition() if kafa_node else [0.0, 0.0, 1.0131]
        head_rot = kafa_node.getOrientation() if kafa_node else [1, 0, 0, 0, 1, 0, 0, 0, 1]

        rx, ry, rz = head_rot[0], head_rot[3], head_rot[6]
        fx, fy, fz = head_rot[1], head_rot[4], head_rot[7]

        # Namlu ucundan firlat (CAD v10: Namlu ucu +0.075 m onde, kafa Z ekseninde +0.0256 m yukarida)
        sx = head_pos[0] + head_rot[1] * 0.075 + head_rot[2] * 0.0256
        sy = head_pos[1] + head_rot[4] * 0.075 + head_rot[5] * 0.0256
        sz = head_pos[2] + head_rot[7] * 0.075 + head_rot[8] * 0.0256

        vx = fx * v0_mps
        vy = fy * v0_mps
        vz = fz * v0_mps

        # Gercek agir uclu sunger dart yunuslama (weathercocking) acisal hizi (karesel surukleme uyumlu)
        th_rad = math.radians(launch_pitch_deg)
        r_sp = 0.075 * math.cos(th_rad) - 0.0256 * math.sin(th_rad)
        d_fl = max(0.50, target_dist_m - r_sp)
        vx0_h = max(1.0, v0_mps * math.cos(th_rad))
        vz0_v = v0_mps * math.sin(th_rad)
        k_quad = max(1e-4, CONFIG.ballistics.drag_k)
        b_ang = 0.10
        g_acc = CONFIG.ballistics.gravity
        t_fl = (math.exp(k_quad * d_fl) - 1.0) / (k_quad * vx0_h)
        vx_imp = vx0_h * math.exp(-k_quad * d_fl)
        vz_imp = vz0_v * math.exp(-k_quad * d_fl) - g_acc * t_fl
        impact_pitch_rad = math.atan2(vz_imp, vx_imp)
        delta_pitch_rad = impact_pitch_rad - th_rad
        omega_pitch = delta_pitch_rad * b_ang / max(1e-4, 1.0 - math.exp(-b_ang * t_fl))
        wx = rx * omega_pitch
        wy = ry * omega_pitch
        wz = rz * omega_pitch

        # Silindir govdesini namlu eksenine hizala (VRML Cylinder Z eksenindedir, namlu Y eksenindedir)
        R_pitch90 = [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0]
        ]
        R_comb = [
            [sum(head_rot[3*r + k] * R_pitch90[k][c] for k in range(3)) for c in range(3)]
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
                new_dart.setVelocity([vx, vy, vz, wx, wy, wz])
                active_darts.append([new_dart, robot.getTime(), [sx, sy, sz], None, None])
                print(f"[FIRE] Dart #{total_darts} released! Launch Velocity: {v0_mps:.1f} m/s")
            else:
                print(f"[ERROR] Could not reference imported dart node #{total_darts}!")
        else:
            print("[ERROR] root_children is None! Supervisor permissions required.")

    # 3. Ana Kontrol Dongusu
    prev_wall_t = time.perf_counter()
    live_fps = 31.0

    while robot.step(timestep) != -1:
        step_start_wall = time.perf_counter()
        sim_t = robot.getTime()

        # Gercek dunya FPS olcumu (Simulasyon hizi gostergesi)
        now_wall = time.perf_counter()
        dt_wall = now_wall - prev_wall_t
        prev_wall_t = now_wall
        if dt_wall > 0.001:
            inst_fps = 1.0 / dt_wall
            live_fps = 0.90 * live_fps + 0.10 * inst_fps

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

        # Kupa Tespiti (once tespit, sonra gercekci LiDAR pan kapilama)
        detection = detector.detect(frame_bgr, tilt_deg=tilt_sensor_deg)

        # TF-Luna egik mesafe olcer; yalnizca kamera retikulu kupa govdesi icindeyken (dar pan/tilt kapisi) guncellenir
        CUP_CENTER_OFFSET_M = CONFIG.cup.cup_center_offset_m
        cos_tilt = max(0.5, math.cos(math.radians(tilt_sensor_deg)))
        if obs_lidar_val is not None and obs_lidar_val > 0.0:
            lidar_center_dist = (float(obs_lidar_val) + CUP_CENTER_OFFSET_M) * cos_tilt
        else:
            lidar_center_dist = 0.0

        beam_on_cup = (
            detection.detected
            and abs(detection.err_pan_deg) < 1.15
            and abs(detection.err_tilt_deg) < 1.35
            and (CONFIG.cup.lidar_range_min_m <= lidar_center_dist <= CONFIG.cup.lidar_range_max_m)
        )
        if beam_on_cup:
            # On-plan (kupa on yuzeyi) filtresi: penceredeki olasi arka masa sicramasina karsi alt-medyan / min secimi
            lidar_window.append(lidar_center_dist)
            sorted_w = sorted(lidar_window)
            dist_m = float(sorted_w[len(sorted_w) // 2])
            last_valid_dist_m = dist_m
        else:
            dist_m = last_valid_dist_m

        # Kilitli veya atis halinde mesafeyi kilit anindaki degerde dondur (Menzil Kilit Mandal / Range Latch)
        if (is_locked or shot_in_progress) and locked_dist_m is not None:
            dist_m = locked_dist_m

        # 1. ASAMA: Model 1 (CupTracker / RLController) ile Merkezleme & Kilitlenme
        is_locked = False
        if not is_estop:
            if detection.detected and not shot_in_progress:
                target_lost_counter = 0
                cx, cy = detection.center_px
                d_pan, d_tilt, locked_cand = tracker.compute(
                    cx=cx,
                    cy=cy,
                    center_x=cam_w // 2,
                    center_y=cam_h // 2,
                    screen_w=cam_w,
                    screen_h=cam_h,
                    distance_m=dist_m,
                    dt=dt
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
                        hud.log_event(f"[AIM] CUP ALIGNED (+{target_tilt_offset:.1f} DEG)", (0, 255, 128))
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
                "err_pan": f"{detection.err_pan_deg:.4f}",
                "err_tilt": f"{detection.err_tilt_deg:.4f}",
                "is_locked": 1 if is_locked else 0,
                "cmd_pan_deg": f"{pan_cmd_deg:.4f}",
                "cmd_tilt_deg": f"{tilt_cmd_deg:.4f}",
            })

        # 2. ASAMA: Uretim RLBallistics (RK4 + Reziduel PPO) Balistik Cikarimi
        # Salt sensor fuzyonu (Kamera acisi + piksel hatasi + LiDAR + CAD v10 3B namlu ucu kinematigi; sifir GT hilesi)
        if not shot_in_progress:
            d_flight, delta_z_m = compute_basket_3d_geometry(
                dist_m,
                tilt_sensor_deg,
                err_tilt_deg=(detection.err_tilt_deg if detection.detected else 0.0),
                target_tilt_hint_deg=target_tilt_offset,
            )
            launch_params = ballistics.compute_launch_parameters(d_flight, delta_z_m=delta_z_m)
            target_tilt_offset = launch_params.tilt_offset_deg
            target_speed_mps = launch_params.speed_mps

        # Atis Firlatma ve Toparlanma Sekansi (CONFIG.ballistics zamanlamalari)
        if shot_in_progress and not is_estop:
            time_since_trigger = sim_t - shot_time
            if not dart_spawned:
                drive_motors(pan_cmd_deg, applied_tilt_deg)
            elif time_since_trigger >= t_fire_end:
                drive_motors(pan_cmd_deg, tilt_cmd_deg)

            actual_tilt = math.degrees(tilt_sensor.getValue()) if tilt_sensor else plant.backlash_tilt_out
            tilt_settled = (
                abs(plant.servo_lag_tilt_deg - applied_tilt_deg) < 0.4
                and abs(actual_tilt - plant.backlash_tilt_out) < 0.5
            )

            if ((tilt_settled and time_since_trigger >= t_fire_ready) or (time_since_trigger >= 1.25)) and not dart_spawned:
                dart_spawned = True
                actual_th = math.degrees(tilt_sensor.getValue()) if tilt_sensor else applied_tilt_deg
                spawn_dart(v0_mps=active_fire_speed, launch_pitch_deg=actual_th, target_dist_m=dist_m)
                hud.log_event(f"[THROW] DART #{total_darts} RELEASED ({active_fire_speed:.1f} M/S @ +{actual_th:.1f} DEG)", (0, 255, 128))
                print(f"[FIRE] Dart #{total_darts} released! Launch Velocity: {active_fire_speed:.1f} m/s, Actual Pitch: +{actual_th:.1f} deg")

            if time_since_trigger > t_total_seq:
                shot_in_progress = False
                dart_spawned = False
                locked_dist_m = None
                if is_spinning and flywheel_left and flywheel_right:
                    flywheel_left.setVelocity(0.0)
                    flywheel_right.setVelocity(0.0)
                    is_spinning = False
                drive_motors(pan_cmd_deg, tilt_cmd_deg)

        # Basket Kontrolu: Karesel aerodinamik surukleme + 3B CCD + kupa ici yerlesme teyidi
        if active_darts:
            cup_pos = cup_node.getPosition() if cup_node else None
            cup_rot = cup_node.getOrientation() if cup_node else None

            for entry in list(active_darts):
                dart_node, spawn_t, prev_pos, entered_t, entry_radial = entry
                try:
                    vel_d = dart_node.getVelocity()
                    if vel_d and len(vel_d) >= 3:
                        f_drag = compute_quadratic_drag_force(
                            vel_d[:3],
                            CONFIG.ballistics.projectile_mass_kg,
                            CONFIG.ballistics.drag_k,
                            substeps=physics_substeps,
                        )
                        dart_node.addForce(f_drag, False)

                    dart_pos = dart_node.getPosition()
                    if cup_pos is not None:
                        dx = dart_pos[0] - cup_pos[0]
                        dy = dart_pos[1] - cup_pos[1]
                        dz = dart_pos[2] - cup_pos[2]
                        dist_to_cup = math.hypot(dx, dy)

                        is_inside_cup, best_radial_off = check_cup_ccd_3d(
                            prev_pos,
                            dart_pos,
                            cup_pos,
                            cup_inner_r_m=CUP_INNER_R_M,
                            cup_height_m=CUP_HEIGHT_M,
                            substeps=20,
                            cup_rot=cup_rot,
                        )

                        entry[2] = [dart_pos[0], dart_pos[1], dart_pos[2]]

                        if is_inside_cup:
                            if entry[3] is None:
                                entry[3] = sim_t
                                entry[4] = best_radial_off
                            elif entry[4] is None or best_radial_off < entry[4]:
                                entry[4] = best_radial_off

                        scored_now = False
                        if entry[3] is not None:
                            settled_ok, _, dz_now = is_dart_settled_in_cup(
                                dart_pos,
                                cup_pos,
                                cup_inner_r_m=CUP_INNER_R_M,
                                cup_height_m=CUP_HEIGHT_M,
                                cup_rot=cup_rot,
                            )
                            speed_now = (
                                math.hypot(vel_d[0], math.hypot(vel_d[1], vel_d[2]))
                                if vel_d and len(vel_d) >= 3
                                else 0.0
                            )
                            since_entry = sim_t - float(entry[3])
                            settle_ready = (since_entry >= 0.30) or (
                                since_entry >= 0.18
                                and settled_ok
                                and speed_now < 0.25
                                and dz_now < (CUP_HEIGHT_M - 0.025)
                            )
                            if settle_ready:
                                if settled_ok:
                                    scored_now = True
                                    rep_r = float(entry[4]) if entry[4] is not None else float(best_radial_off)
                                    hud.record_shot(is_basket=True)
                                    hud.log_event("[SCORE] BASKET SCORED! (+100 PTS)", (0, 255, 128))
                                    print(f"[GOAL!] BASKET SCORED! Dart settled inside cup (radial off: {rep_r*100:.1f} cm)")
                                    active_darts.remove(entry)
                                    cleanup_darts.append((dart_node, sim_t))
                                else:
                                    # Kenardan disari sekti (rim-out) veya kupa devrildi
                                    entry[3] = None

                        if (not scored_now) and ((sim_t - spawn_t) > 2.2):
                            hud.record_shot(is_basket=False)
                            hud.log_event("[RESULT] SHOT MISSED CUP", (0, 60, 255))
                            if dist_to_cup < 0.060 and dz < 0.125:
                                print(f"[MISS] Dart hit cup exterior wall/lip (dist: {dist_to_cup*100:.1f} cm, dz: {dz*100:.1f} cm)")
                            else:
                                print(f"[MISS] Dart missed cup. Remaining distance: {dist_to_cup*100:.1f} cm (dx={dx*100:+.1f}cm, dy={dy*100:+.1f}cm, dz={dz*100:+.1f}cm)")
                            active_darts.remove(entry)
                            cleanup_darts.append((dart_node, sim_t))
                    else:
                        entry[2] = [dart_pos[0], dart_pos[1], dart_pos[2]]
                except Exception:
                    pass

        # Atisi tamamlanmis dartlari 1.5 saniye sonra sahneden temizle
        for d_node, finish_t in list(cleanup_darts):
            if (sim_t - finish_t) > 1.5:
                try:
                    d_node.remove()
                except Exception:
                    pass
                cleanup_darts.remove((d_node, finish_t))

        # Zaman asimina ugrayan eski aktif dartlari temizle
        if active_darts and (sim_t - active_darts[0][1]) > 3.0:
            old_entry = active_darts.pop(0)
            try:
                old_entry[0].remove()
            except Exception:
                pass

        # Modern Bilgilendirici HUD Render (Headless modda render/imshow yukunu atla)
        if not headless:
            lock_ratio = float(lock_counter / LOCK_THRESHOLD_FRAMES)
            disp_speed = active_fire_speed if shot_in_progress else target_speed_mps
            disp_tilt = active_fire_tilt if shot_in_progress else target_tilt_offset
            rendered = hud.render(
                frame=frame_bgr,
                cup_detected=detection.detected,
                bbox=detection.bbox,
                confidence=detection.confidence,
                distance_m=dist_m,
                err_pan_deg=detection.err_pan_deg,
                err_tilt_deg=detection.err_tilt_deg,
                fps=live_fps,
                is_locked=is_locked,
                firing=shot_in_progress,
                is_estop=is_estop,
                lock_ratio=lock_ratio,
                speed_mps=disp_speed,
                tilt_offset_deg=disp_tilt,
                center_px=detection.center_px,
                lidar_valid=(dist_m > 0.05),
                lidar_strength=1500 if dist_m > 0.05 else 0,
            )
            cv2.imshow(WINDOW_NAME, rendered)

            # Gercek zamanli 1.0x oynatma hizi sabitlemesi (Pacing):
            # 32 ms adimda (31.25 FPS) hesaplama erken biterse kalan sure kadar beklenerek normal insan gozu hizina kilitlenir.
            elapsed_step = time.perf_counter() - step_start_wall
            rem_ms = int(round((dt - elapsed_step) * 1000.0))
            wait_ms = max(1, min(33, rem_ms)) if rem_ms > 0 else 1
            cv_k = cv2.waitKey(wait_ms) & 0xFF
        else:
            cv_k = 255

        # Klavye Olaylari: HEM Webots 3B Gorunumu HEM DE OpenCV HUD Penceresinden Tuslari Topla!
        keys_pressed = []
        wb_k = keyboard.getKey()
        while wb_k > 0:
            keys_pressed.append(wb_k)
            wb_k = keyboard.getKey()

        if cv_k not in (255, 0):
            keys_pressed.append(cv_k)
        if auto_fire and is_locked and not shot_in_progress and total_darts == 0:
            keys_pressed.append(ord('Y'))

        should_break = False
        for k in keys_pressed:
            if k == 32:  # SPACE: E-Stop (Acil Durdurma Mandali)
                is_estop = not is_estop
                if is_estop:
                    print("[SAFETY] Safety stop engaged! Motors halted.")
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
                    print("[SAFETY] System resumed.")
                    hud.log_event("[E-STOP] DISENGAGED - RESUMING ALIGNMENT", (0, 255, 128))

            elif k in (ord('Y'), ord('y')):  # Y: Atisi Baslat / Authorize Fire
                if is_estop:
                    hud.log_event("[WARN] CANNOT FIRE - E-STOP ACTIVE", (0, 60, 255))
                elif not shot_in_progress:
                    if is_locked:
                        # Tetik aninda kameradaki kalan ince yatay (pan) hatasini ve disli boslugunu yazilimsal komut gecmisiyle telafi et
                        if detection.detected and abs(detection.err_pan_deg) < 2.0:
                            desired_pan = plant.backlash_pan_out + detection.err_pan_deg
                            half_bl_p = 0.5 * FCS_CONFIG.actuator.backlash_deg
                            if abs(detection.err_pan_deg) > 0.05:
                                pan_cmd_deg = float(np.clip(
                                    desired_pan + math.copysign(half_bl_p, detection.err_pan_deg),
                                    PAN_MIN_DEG,
                                    PAN_MAX_DEG,
                                ))

                        active_fire_speed = target_speed_mps
                        active_fire_tilt = target_tilt_offset
                        # Yukari dogru (+24 deg) monotonik sahlanmada yarim disli boslugu (+0.805 deg) on-telafisi
                        half_bl_t = 0.5 * FCS_CONFIG.actuator.backlash_deg
                        applied_tilt_deg = float(np.clip(active_fire_tilt + half_bl_t, TILT_MIN_DEG, TILT_MAX_DEG))
                        print(f"[INPUT] FIRE command received (Key: Y)! Range: {dist_m:.2f}m (LOCKED) -> Speed: {active_fire_speed:.1f} m/s, Elevating to +{applied_tilt_deg:.1f} deg & spin-up...")
                        shot_in_progress = True
                        dart_spawned = False
                        shot_time = sim_t
                        hud.log_event(f"[AUTH] THROW INITIATED: +{applied_tilt_deg:.1f} DEG @ {active_fire_speed:.1f} M/S", (0, 191, 255))

                        # Volan Suruculerini Dondurulan Hiza Cikar
                        wheel_rad_s = active_fire_speed * 246.0
                        if flywheel_left and flywheel_right:
                            flywheel_left.setVelocity(wheel_rad_s)
                            flywheel_right.setVelocity(-wheel_rad_s)
                            is_spinning = True

                        drive_motors(pan_cmd_deg, applied_tilt_deg)
                    else:
                        print("[WARN] Cannot fire: Target cup not locked! Wait for lock bar to fill.")
                        hud.log_event("[WARN] CANNOT FIRE - CUP NOT LOCKED", (0, 0, 255))

            elif k in (ord('N'), ord('n')):  # N: Kilidi Birak / Atisi Iptal Et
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
                    hud.log_event("[ABORT] THROW CANCELLED BY OPERATOR", (0, 60, 255))

            elif k in (ord('R'), ord('r')):  # R: Kupayi Yeni Konuma Tasi / Relocate
                if cup_node:
                    # Mesafe: 1.20m - 2.40m, Yatay Sapma: -0.35m ile +0.35m
                    rand_y = float(np.random.uniform(1.20, 2.40))
                    rand_x = float(np.random.uniform(-0.35, 0.35))
                    # Masa ve Kupa Yuksekligi: Masa tablasini -0.30m (alçak sehpa) ile +0.20m (yüksek masa) arasi rastgele tasi
                    rand_table_dz = float(np.random.uniform(-0.30, 0.20))
                    desk_z = rand_table_dz
                    cup_z = 0.71 + rand_table_dz

                    if desk_node:
                        trans_desk = desk_node.getField("translation")
                        if trans_desk:
                            trans_desk.setSFVec3f([0.0, rand_y, desk_z])
                            try:
                                desk_node.resetPhysics()
                            except Exception:
                                pass

                    trans_field = cup_node.getField("translation")
                    if trans_field:
                        trans_field.setSFVec3f([rand_x, rand_y, cup_z])
                        try:
                            cup_node.resetPhysics()
                            cup_node.setVelocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                        except Exception:
                            pass

                    # Onceki tum atis dartlarini dunya agacindan temizle
                    for item in list(active_darts) + list(cleanup_darts):
                        try:
                            item[0].remove()
                        except Exception:
                            pass
                    active_darts.clear()
                    cleanup_darts.clear()

                    # Atis sekansi devam ediyorsa guvenli sekilde sifirla
                    shot_in_progress = False
                    dart_spawned = False
                    if is_spinning and flywheel_left and flywheel_right:
                        flywheel_left.setVelocity(0.0)
                        flywheel_right.setVelocity(0.0)
                        is_spinning = False

                    lock_counter = 0
                    locked_dist_m = None
                    lidar_window.clear()
                    last_valid_dist_m = CONFIG.cup.nominal_distance_m
                    dist_m = last_valid_dist_m
                    target_lost_counter = 0
                    is_locked = False
                    prev_locked = False
                    tracker.reset()
                    detector.reset()
                    delta_z_display = cup_z + CUP_HEIGHT_M - BARREL_WORLD_Z_M
                    print(f"[WORLD] Cup relocated: Range={rand_y:.2f}m, X={rand_x:.2f}m, Table_Z={cup_z:.2f}m (Delta_Z={delta_z_display:+.2f}m)")
                    hud.log_event(f"[CUP] REPOSITIONED ({rand_y:.2f}m | dZ:{delta_z_display:+.2f}m)", (200, 210, 220))

            elif k in (ord('Q'), ord('q'), 27):  # Q veya ESC: Cikis
                should_break = True
                break

        if should_break:
            break

        if max_sim_time is not None and sim_t >= max_sim_time:
            break

    if telemetry_path and telemetry_rows:
        import csv
        with open(telemetry_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(telemetry_rows[0].keys()))
            writer.writeheader()
            writer.writerows(telemetry_rows)
        print(f"[TELEMETRY] Logged {len(telemetry_rows)} frames to {telemetry_path}")

    if not headless:
        cv2.destroyAllWindows()

    if max_sim_time is not None:
        try:
            robot.simulationQuit(0)
        except Exception:
            pass


if __name__ == "__main__":
    main()
