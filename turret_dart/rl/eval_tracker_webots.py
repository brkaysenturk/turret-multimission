"""
================================================================================
DART CHALLENGE: 1. MODEL WEBOTS 6-MESAFE VE DONEN HEDEF DEGERLENDIRICISI
================================================================================
Bu betik; Webots dijital ikizinde:
  1. 6 farkli statik mesafe ve yanal ofset senaryosunda (100..300 cm, 3.5 s):
     - Eski Sarmalayicili (Wrapped) Taban: `tracker_policy_v2-1.npz` + `dart_tracker_params.json`
     - Yeni 0-Wrapper Saf RL: `dart_tracker_policy.npz` (`zero_wrapper=True`)
     kafa kafaya kiyaslar (`turret_core/static_tracker_scoring.py` metrikleri).
  2. Donen dart tahtasi dilimi (carkifelek) senaryolarinda takip RMS, kilit %,
     yon degistirme ve `FIRE = 1` kararli kesisim zamanlama dogrulugunu olcer.

KULLANIM:
  .\\venv\\Scripts\\python.exe turret_dart/rl/eval_tracker_webots.py
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_core.models import DEFAULT_TRACKER_POLICY_PATH  # noqa: E402
from turret_core.static_tracker_scoring import (  # noqa: E402
    STATIC_TRACKER_SCENARIO_DURATION_S,
    score_static_tracker_arrays,
)
from turret_dart.dartboard_targets import target_offset_to_pixel  # noqa: E402
from turret_dart.rl_tracker import (  # noqa: E402
    DEFAULT_DART_TRACKER_POLICY_PATH,
    RLTracker as DartTracker,
)

WORLD_PATH = PROJECT_ROOT / "webots" / "worlds" / "turret_dart.wbt"
LEGACY_PARAMS_PATH = Path(__file__).resolve().parent / "models" / "dart_tracker_params.json"

SCENARIOS: list[tuple[float, float, float, float]] = [
    (1.00, -0.16, STATIC_TRACKER_SCENARIO_DURATION_S, 1.3),
    (1.40, +0.20, STATIC_TRACKER_SCENARIO_DURATION_S, 1.1),
    (1.80, -0.18, STATIC_TRACKER_SCENARIO_DURATION_S, 1.2),
    (2.20, +0.22, STATIC_TRACKER_SCENARIO_DURATION_S, 1.0),
    (2.60, -0.14, STATIC_TRACKER_SCENARIO_DURATION_S, 1.2),
    (3.00, +0.18, STATIC_TRACKER_SCENARIO_DURATION_S, 1.1),
]

# (dist_m, board_x_m, radius_m, omega_rad_s, duration_s, label)
ROTATING_SCENARIOS: list[tuple[float, float, float, float, float, str]] = [
    (1.40, 0.00, 0.084, +0.6, 5.0, "140cm_T20_0.6rad"),
    (1.40, 0.00, 0.084, +0.9, 5.0, "140cm_T20_0.9rad"),
    (1.80, 0.08, 0.084, -0.8, 5.0, "180cm_T20_-0.8rad"),
    (2.20, -0.06, 0.134, +1.0, 5.0, "220cm_D16_1.0rad"),
    (2.40, -0.08, 0.084, +1.8, 5.0, "240cm_T20_1.8rad*"),
]


def _load_webots_runtime():
    analysis_fcs = str(PROJECT_ROOT / "analysis" / "turret_fcs")
    if analysis_fcs not in sys.path:
        sys.path.insert(0, analysis_fcs)
    import webots_optuna_runtime as rt

    return rt


def evaluate_dart_trackers_in_webots(
    configs: list[dict[str, Any]],
    port: int = 1365,
    eval_rotating: bool = True,
) -> dict[str, Any]:
    """Verilen dart takipci konfigurasyonlarini tek Webots oturumunda olcer."""
    rt = _load_webots_runtime()
    rt.setup_webots_python_env(PROJECT_ROOT)
    dart_dir = str(PROJECT_ROOT / "turret_dart")
    if dart_dir not in sys.path:
        sys.path.insert(0, dart_dir)

    import cv2  # noqa: E402
    from actuator_plant import WebotsActuatorPlant  # noqa: E402
    from controller import Supervisor  # noqa: E402
    from turret_dart.config import CONFIG  # noqa: E402
    from turret_dart.yolo.dart_detector import DartDetector  # noqa: E402
    from turret_fcs.config import CONFIG as FCS_CONFIG  # noqa: E402

    tmp_world_dir = Path(tempfile.gettempdir()) / "turret_webots_extern_worlds"
    world_copy = rt.create_extern_world(
        orig_world=WORLD_PATH,
        worlds_dir=PROJECT_ROOT / "webots" / "worlds",
        out_path=tmp_world_dir / f"turret_dart_eval_{port}.wbt",
        asset_folders=("turret_cad_v10", "tf_luna", "logitech_c270", "textures"),
        extern_controller="webots_turret_dart",
    )

    proc = None
    robot = None
    static_results: dict[str, dict[str, Any]] = {}
    rotating_results: dict[str, dict[str, Any]] = {}
    try:
        proc, extern_url = rt.launch_webots_extern(world_copy, port=port, robot_name="turret_fcs")
        os.environ["WEBOTS_CONTROLLER_URL"] = extern_url
        robot = Supervisor()

        basic_step = int(robot.getBasicTimeStep())
        timestep = max(1, round(32.0 / basic_step)) * basic_step if basic_step > 0 else 32
        dt = timestep / 1000.0

        pan_motor = robot.getDevice("pan_motor")
        tilt_motor = robot.getDevice("tilt_motor")
        pan_sensor = robot.getDevice("pan_sensor")
        tilt_sensor = robot.getDevice("tilt_sensor")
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

        board_node = robot.getFromDef("DARTBOARD")
        desk_node = robot.getFromDef("DART_DESK")
        board_trans_field = board_node.getField("translation") if board_node else None
        board_rot_field = board_node.getField("rotation") if board_node else None
        desk_trans_field = desk_node.getField("translation") if desk_node else None

        detector = DartDetector()
        detector.aim_center_ratio = 0.50

        fx = CONFIG.camera.compute_fx(cam_w)
        fy = CONFIG.camera.compute_fy(cam_h)
        pan_min_deg = CONFIG.hardware.pan_min_deg - CONFIG.hardware.pan_center_deg
        pan_max_deg = CONFIG.hardware.pan_max_deg - CONFIG.hardware.pan_center_deg
        tilt_min_deg = CONFIG.hardware.tilt_min_deg - CONFIG.hardware.tilt_center_deg
        tilt_max_deg = CONFIG.hardware.tilt_max_deg - CONFIG.hardware.tilt_center_deg
        lock_thr = CONFIG.board.lock_threshold_frames
        obs_delay_s = float(os.environ.get("WEBOTS_OBS_DELAY_S", str(3 * dt)))

        def _get_pos_deg() -> tuple[float, float]:
            p = -math.degrees(pan_sensor.getValue()) if pan_sensor else 0.0
            t = math.degrees(tilt_sensor.getValue()) if tilt_sensor else 0.0
            return float(p), float(t)

        def _run_static(
            tracker: DartTracker,
            target_y: float,
            target_x: float,
            sim_t: float,
            weight: float,
        ) -> tuple[float, dict[str, Any]]:
            def _reposition_board() -> None:
                if desk_trans_field:
                    desk_trans_field.setSFVec3f([target_x, target_y, 0.0])
                if board_trans_field:
                    board_trans_field.setSFVec3f([target_x, target_y, 1.05])
                if board_rot_field:
                    board_rot_field.setSFRotation([0.0, 1.0, 0.0, 0.0])

            rt.snap_motors_to_zero(
                robot=robot,
                step_fn=lambda: robot.step(timestep),
                pan_motor=pan_motor,
                tilt_motor=tilt_motor,
                get_pos_deg_fn=_get_pos_deg,
                restore_pan_vel=1.5,
                restore_tilt_vel=1.5,
                before_reset_cb=_reposition_board,
            )

            detector.reset()
            tracker.reset()
            plant = WebotsActuatorPlant(
                dt=dt,
                servo_tau=FCS_CONFIG.mount.servo_tau,
                backlash_deg=FCS_CONFIG.actuator.backlash_deg,
                quant_step_deg=FCS_CONFIG.actuator.servo_deadband_deg,
                obs_delay_s=obs_delay_s,
                ideal=False,
            )

            pan_cmd_deg = 0.0
            tilt_cmd_deg = 0.0
            lock_counter = 0
            last_valid_dist_m = CONFIG.board.nominal_distance_m
            dist_m = last_valid_dist_m
            lidar_window: list[float] = []

            det_t, det_ep, det_et, det_lk, det_cp, det_ct = [], [], [], [], [], []
            t0 = robot.getTime()

            while (robot.getTime() - t0) < sim_t:
                if robot.step(timestep) == -1:
                    raise RuntimeError("Webots stepped -1 during dart static eval")
                ep_t = robot.getTime() - t0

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
                    ep_t, (frame_raw, pan_raw_deg, tilt_raw_deg, raw_lidar_val)
                )

                detection = detector.detect(frame_bgr, tilt_deg=tilt_sensor_deg)

                cos_tilt = max(0.5, math.cos(math.radians(tilt_sensor_deg)))
                if obs_lidar_val is not None and obs_lidar_val > 0.0:
                    lidar_board_dist = (float(obs_lidar_val) + CONFIG.board.board_surface_offset_m) * cos_tilt
                else:
                    lidar_board_dist = 0.0

                beam_on_board = (
                    detection.detected
                    and abs(detection.err_pan_deg) < 2.5
                    and abs(detection.err_tilt_deg) < 2.5
                    and (CONFIG.board.lidar_range_min_m <= lidar_board_dist <= CONFIG.board.lidar_range_max_m)
                )
                if beam_on_board:
                    lidar_window.append(lidar_board_dist)
                    if len(lidar_window) > 3:
                        lidar_window.pop(0)
                    dist_m = float(np.median(lidar_window))
                    last_valid_dist_m = dist_m
                else:
                    dist_m = last_valid_dist_m

                if detection.detected:
                    cx, cy = detection.center_px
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
                    pan_cmd_deg = float(np.clip(pan_cmd_deg + d_pan, pan_min_deg, pan_max_deg))
                    tilt_cmd_deg = float(np.clip(tilt_cmd_deg + d_tilt, tilt_min_deg, tilt_max_deg))
                    act_pan, act_tilt = plant.step_command(pan_cmd_deg, tilt_cmd_deg)
                    if pan_motor:
                        pan_motor.setPosition(math.radians(-act_pan))
                    if tilt_motor:
                        tilt_motor.setPosition(math.radians(act_tilt))

                    if locked_cand:
                        lock_counter = min(lock_thr, lock_counter + 1)
                    else:
                        lock_counter = max(0, lock_counter - 1)
                    is_locked = lock_counter >= lock_thr

                    det_t.append(ep_t)
                    det_ep.append(float(detection.err_pan_deg))
                    det_et.append(float(detection.err_tilt_deg))
                    det_lk.append(1 if is_locked else 0)
                    det_cp.append(pan_cmd_deg)
                    det_ct.append(tilt_cmd_deg)
                else:
                    lock_counter = max(0, lock_counter - 1)

            return score_static_tracker_arrays(
                sim_t=np.array(det_t, dtype=float),
                err_pan=np.array(det_ep, dtype=float),
                err_tilt=np.array(det_et, dtype=float),
                is_locked=np.array(det_lk, dtype=int),
                cmd_pan=np.array(det_cp, dtype=float),
                cmd_tilt=np.array(det_ct, dtype=float),
                weight=weight,
            )

        def _run_rotating(
            tracker: DartTracker,
            target_y: float,
            target_x: float,
            radius_m: float,
            omega_rad_s: float,
            sim_t: float,
        ) -> dict[str, Any]:
            def _reposition_board() -> None:
                if desk_trans_field:
                    desk_trans_field.setSFVec3f([target_x, target_y, 0.0])
                if board_trans_field:
                    board_trans_field.setSFVec3f([target_x, target_y, 1.05])
                if board_rot_field:
                    board_rot_field.setSFRotation([0.0, 1.0, 0.0, 0.0])

            rt.snap_motors_to_zero(
                robot=robot,
                step_fn=lambda: robot.step(timestep),
                pan_motor=pan_motor,
                tilt_motor=tilt_motor,
                get_pos_deg_fn=_get_pos_deg,
                restore_pan_vel=1.5,
                restore_tilt_vel=1.5,
                before_reset_cb=_reposition_board,
            )

            detector.reset()
            tracker.reset()
            plant = WebotsActuatorPlant(
                dt=dt,
                servo_tau=FCS_CONFIG.mount.servo_tau,
                backlash_deg=FCS_CONFIG.actuator.backlash_deg,
                quant_step_deg=FCS_CONFIG.actuator.servo_deadband_deg,
                obs_delay_s=obs_delay_s,
                ideal=False,
            )

            pan_cmd_deg = 0.0
            tilt_cmd_deg = 0.0
            lock_counter = 0
            last_valid_dist_m = target_y
            dist_m = target_y
            lidar_window: list[float] = []

            det_t, det_ep, det_et, det_lk, det_cp, det_ct = [], [], [], [], [], []
            prev_ep_et: tuple[float, float] | None = None
            fire_triggers: list[tuple[float, float, float, float, bool]] = []
            valid_window_frames = 0
            settle_grace_s = 0.60
            lock_tol_deg = 1.15
            stable_vel_dps = 5.0
            t0 = robot.getTime()

            while (robot.getTime() - t0) < sim_t:
                ep_t = robot.getTime() - t0
                if board_rot_field:
                    board_rot_field.setSFRotation([0.0, 1.0, 0.0, float(omega_rad_s * ep_t)])
                if robot.step(timestep) == -1:
                    raise RuntimeError("Webots stepped -1 during dart rotating eval")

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

                obs_time_s = max(0.0, ep_t - obs_delay_s)
                _, (frame_bgr, _, tilt_sensor_deg, obs_lidar_val) = plant.push_and_get_observation(
                    ep_t, (frame_raw, pan_raw_deg, tilt_raw_deg, raw_lidar_val)
                )

                detection = detector.detect(frame_bgr, tilt_deg=tilt_sensor_deg)

                cos_tilt = max(0.5, math.cos(math.radians(tilt_sensor_deg)))
                if obs_lidar_val is not None and obs_lidar_val > 0.0:
                    lidar_board_dist = (float(obs_lidar_val) + CONFIG.board.board_surface_offset_m) * cos_tilt
                else:
                    lidar_board_dist = 0.0

                beam_on_board = (
                    detection.detected
                    and abs(detection.err_pan_deg) < 2.5
                    and abs(detection.err_tilt_deg) < 2.5
                    and (CONFIG.board.lidar_range_min_m <= lidar_board_dist <= CONFIG.board.lidar_range_max_m)
                )
                if beam_on_board:
                    lidar_window.append(lidar_board_dist)
                    if len(lidar_window) > 3:
                        lidar_window.pop(0)
                    dist_m = float(np.median(lidar_window))
                    last_valid_dist_m = dist_m
                else:
                    dist_m = last_valid_dist_m

                if detection.detected:
                    ang = omega_rad_s * obs_time_s
                    dx_m = radius_m * math.cos(ang)
                    dz_m = radius_m * math.sin(ang)
                    aim_cx, aim_cy = target_offset_to_pixel(
                        detection.bbox,
                        detection.center_px,
                        dx_m=dx_m,
                        dz_m=dz_m,
                    )
                    aim_ep = math.degrees(math.atan((aim_cx - cam_w / 2.0) / fx))
                    aim_et = math.degrees(math.atan(-(aim_cy - cam_h / 2.0) / fy))

                    d_pan, d_tilt, locked_cand = tracker.compute(
                        cx=aim_cx,
                        cy=aim_cy,
                        center_x=cam_w // 2,
                        center_y=cam_h // 2,
                        screen_w=cam_w,
                        screen_h=cam_h,
                        distance_m=dist_m,
                        dt=dt,
                    )
                    trig, f_prob = tracker.predict_fire()

                    pan_cmd_deg = float(np.clip(pan_cmd_deg + d_pan, pan_min_deg, pan_max_deg))
                    tilt_cmd_deg = float(np.clip(tilt_cmd_deg + d_tilt, tilt_min_deg, tilt_max_deg))
                    act_pan, act_tilt = plant.step_command(pan_cmd_deg, tilt_cmd_deg)
                    if pan_motor:
                        pan_motor.setPosition(math.radians(-act_pan))
                    if tilt_motor:
                        tilt_motor.setPosition(math.radians(act_tilt))

                    if locked_cand:
                        lock_counter = min(lock_thr, lock_counter + 1)
                    else:
                        lock_counter = max(0, lock_counter - 1)
                    is_locked = lock_counter >= lock_thr

                    err_tot = math.hypot(aim_ep, aim_et)
                    if prev_ep_et is None:
                        slip_vel = 0.0
                    else:
                        slip_vel = math.hypot((aim_ep - prev_ep_et[0]) / dt, (aim_et - prev_ep_et[1]) / dt)
                    prev_ep_et = (aim_ep, aim_et)

                    is_valid = (ep_t >= settle_grace_s) and (err_tot <= lock_tol_deg) and (slip_vel <= stable_vel_dps)
                    if is_valid:
                        valid_window_frames += 1
                    if ep_t >= settle_grace_s and trig:
                        fire_triggers.append((ep_t, err_tot, slip_vel, f_prob, is_valid))

                    det_t.append(ep_t)
                    det_ep.append(aim_ep)
                    det_et.append(aim_et)
                    det_lk.append(1 if (is_locked or err_tot <= lock_tol_deg) else 0)
                    det_cp.append(pan_cmd_deg)
                    det_ct.append(tilt_cmd_deg)
                else:
                    lock_counter = max(0, lock_counter - 1)

            _, base_m = score_static_tracker_arrays(
                sim_t=np.array(det_t, dtype=float),
                err_pan=np.array(det_ep, dtype=float),
                err_tilt=np.array(det_et, dtype=float),
                is_locked=np.array(det_lk, dtype=int),
                cmd_pan=np.array(det_cp, dtype=float),
                cmd_tilt=np.array(det_ct, dtype=float),
                weight=1.0,
                tail_window_s=max(1.0, sim_t - 0.8),
            )
            n_fire = len(fire_triggers)
            fire_prec = (
                100.0 * sum(1 for item in fire_triggers if item[4]) / n_fire
                if n_fire > 0
                else 0.0
            )
            first_fire = fire_triggers[0] if n_fire > 0 else None
            return {
                "track_rms": base_m.get("tail_rms", 99.0),
                "lock_pct": base_m.get("tail_lock_pct", 0.0),
                "flip_rate": base_m.get("flip_rate", 99.0),
                "cmd_jerk": base_m.get("cmd_jerk", 99.0),
                "valid_windows": int(valid_window_frames),
                "fire_count": int(n_fire),
                "fire_precision_pct": round(fire_prec, 1),
                "first_fire_t": round(first_fire[0], 2) if first_fire else None,
                "first_fire_err": round(first_fire[1], 3) if first_fire else None,
                "first_fire_vel": round(first_fire[2], 2) if first_fire else None,
                "first_fire_valid": bool(first_fire[4]) if first_fire else False,
            }

        for cfg in configs:
            name = str(cfg["name"])
            tracker = cfg["factory"]()
            per_dist: dict[str, dict[str, Any]] = {}
            weighted_costs: list[float] = []
            for target_y, target_x, sim_t, weight in SCENARIOS:
                tag = f"{int(round(target_y * 100))}cm"
                w_cost, m = _run_static(tracker, target_y, target_x, sim_t, weight)
                per_dist[tag] = m
                weighted_costs.append(w_cost)

            valid = [m for m in per_dist.values() if "tail_rms" in m]
            robust_cost = float(np.mean(weighted_costs) + 0.30 * np.max(weighted_costs))
            static_results[name] = {
                "robust_cost": round(robust_cost, 3),
                "mean_cost": round(float(np.mean([m["cost"] for m in valid])), 3) if valid else 999.0,
                "mean_tail_rms": round(float(np.mean([m["tail_rms"] for m in valid])), 3) if valid else 99.0,
                "mean_lock_pct": round(float(np.mean([m["tail_lock_pct"] for m in valid])), 2) if valid else 0.0,
                "mean_overshoot": round(float(np.mean([m["overshoot_deg"] for m in valid])), 3) if valid else 99.0,
                "max_overshoot": round(float(np.max([m["overshoot_deg"] for m in valid])), 3) if valid else 99.0,
                "mean_flip_rate": round(float(np.mean([m["flip_rate"] for m in valid])), 2) if valid else 99.0,
                "mean_settling": round(float(np.mean([m["settling_time"] for m in valid])), 3) if valid else 3.5,
                "mean_jerk": round(float(np.mean([m["cmd_jerk"] for m in valid])), 4) if valid else 99.0,
                "per_distance": per_dist,
            }

            if eval_rotating:
                rot_per: dict[str, dict[str, Any]] = {}
                for dist_m, bx, rad, omg, dur_s, label in ROTATING_SCENARIOS:
                    rot_per[label] = _run_rotating(tracker, dist_m, bx, rad, omg, dur_s)
                rot_vals = list(rot_per.values())
                fired_eps = [r for r in rot_vals if r["fire_count"] > 0]
                first_hits = [1.0 if r["first_fire_valid"] else 0.0 for r in rot_vals if r["valid_windows"] > 0]
                rotating_results[name] = {
                    "mean_track_rms": round(float(np.mean([r["track_rms"] for r in rot_vals])), 3),
                    "mean_lock_pct": round(float(np.mean([r["lock_pct"] for r in rot_vals])), 1),
                    "mean_flip_rate": round(float(np.mean([r["flip_rate"] for r in rot_vals])), 2),
                    "mean_jerk": round(float(np.mean([r["cmd_jerk"] for r in rot_vals])), 4),
                    "first_fire_acc_pct": round(100.0 * float(np.mean(first_hits)), 1) if first_hits else 0.0,
                    "mean_fire_prec_pct": round(float(np.mean([r["fire_precision_pct"] for r in fired_eps])), 1)
                    if fired_eps
                    else 0.0,
                    "per_scenario": rot_per,
                }
    finally:
        rt.cleanup_webots(robot, proc)

    return {"static": static_results, "rotating": rotating_results}


def print_comparison(results: dict[str, Any]) -> None:
    """6-mesafe ve donen hedef Webots sonuclarini duz metin tablo halinde yazdirir."""
    static_res = results.get("static", {})
    print("=" * 108)
    print("DART POLICY 1: WEBOTS 6-MESAFE STATIK KARSILASTIRMA (100..300 cm, 3.5 s)")
    print("=" * 108)
    print(
        f"{'Model':<28} | {'Mesafe':<6} | {'TailRMS':>7} | {'Lock %':>7} | "
        f"{'Over':>6} | {'Flip %':>7} | {'Settle':>6} | {'Jerk':>7} | {'Cost':>7}"
    )
    print("-" * 108)
    for model_name, data in static_res.items():
        for tag, m in data["per_distance"].items():
            if "error" in m:
                print(f"{model_name:<28} | {tag:<6} | ERROR: {m['error']}")
                continue
            print(
                f"{model_name:<28} | {tag:<6} | {m['tail_rms']:>7.3f} | {m['tail_lock_pct']:>6.1f}% | "
                f"{m['overshoot_deg']:>6.3f} | {m['flip_rate']:>6.2f}% | {m['settling_time']:>6.3f} | "
                f"{m['cmd_jerk']:>7.4f} | {m['cost']:>7.3f}"
            )
        print("-" * 108)
        print(
            f"{model_name + ' [MEAN]':<28} | {'ALL':<6} | {data['mean_tail_rms']:>7.3f} | "
            f"{data['mean_lock_pct']:>6.1f}% | {data['mean_overshoot']:>6.3f} | "
            f"{data['mean_flip_rate']:>6.2f}% | {data['mean_settling']:>6.3f} | "
            f"{data['mean_jerk']:>7.4f} | {data['robust_cost']:>7.3f}"
        )
        print("=" * 108)

    rot_res = results.get("rotating", {})
    if rot_res:
        print("\n" + "=" * 114)
        print("DART POLICY 1: WEBOTS DONEN HEDEF + 27-D RL FIRE DEGERLENDIRMESI")
        print("=" * 114)
        print(
            f"{'Model':<26} | {'Senaryo':<18} | {'RMS':>6} | {'Lock%':>6} | {'Flip%':>6} | "
            f"{'Win':>4} | {'Fire#':>5} | {'Prec%':>6} | {'1stT':>5} | {'1stErr':>6} | {'1stVel':>6} | {'Hit'}"
        )
        print("-" * 114)
        for model_name, data in rot_res.items():
            for label, r in data["per_scenario"].items():
                ft = f"{r['first_fire_t']:.2f}" if r["first_fire_t"] is not None else "--"
                fe = f"{r['first_fire_err']:.3f}" if r["first_fire_err"] is not None else "--"
                fv = f"{r['first_fire_vel']:.2f}" if r["first_fire_vel"] is not None else "--"
                hit_s = "OK" if r["first_fire_valid"] else ("--" if r["fire_count"] == 0 else "MISS")
                print(
                    f"{model_name:<26} | {label:<18} | {r['track_rms']:>6.3f} | {r['lock_pct']:>5.1f}% | "
                    f"{r['flip_rate']:>5.2f}% | {r['valid_windows']:>4d} | {r['fire_count']:>5d} | "
                    f"{r['fire_precision_pct']:>5.1f}% | {ft:>5} | {fe:>6} | {fv:>6} | {hit_s}"
                )
            print("-" * 114)
            print(
                f"{model_name + ' [MEAN]':<26} | {'ALL':<18} | {data['mean_track_rms']:>6.3f} | "
                f"{data['mean_lock_pct']:>5.1f}% | {data['mean_flip_rate']:>5.2f}% | "
                f"1stAcc={data['first_fire_acc_pct']:>5.1f}% | Prec={data['mean_fire_prec_pct']:>5.1f}%"
            )
            print("=" * 114)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dart Policy 1 Webots 6-mesafe ve donen hedef karsilastirma")
    parser.add_argument("--port", type=int, default=1365)
    parser.add_argument("--candidate", type=Path, default=None, help="Ozel 0-wrapper aday .npz yolu")
    parser.add_argument("--legacy-only", action="store_true", help="Yalnizca eski sarmalayicili tabani olc")
    parser.add_argument("--no-rotating", action="store_true", help="Donen hedef testini atla")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    configs: list[dict[str, Any]] = [
        {
            "name": "Legacy Wrapped (v2-1+json)",
            "factory": lambda: DartTracker(
                model_path=str(DEFAULT_TRACKER_POLICY_PATH),
                params_path=str(LEGACY_PARAMS_PATH),
                zero_wrapper=False,
            ),
        }
    ]
    if not args.legacy_only:
        cand_path = Path(args.candidate) if args.candidate is not None else DEFAULT_DART_TRACKER_POLICY_PATH
        if not cand_path.exists():
            raise FileNotFoundError(f"Aday model bulunamadi: {cand_path}")
        configs.append(
            {
                "name": "New 0-Wrapper (dart_policy)",
                "factory": lambda p=str(cand_path): DartTracker(
                    model_path=p,
                    zero_wrapper=True,
                ),
            }
        )

    t0 = time.perf_counter()
    results = evaluate_dart_trackers_in_webots(
        configs,
        port=args.port,
        eval_rotating=not args.no_rotating,
    )
    elapsed = time.perf_counter() - t0
    print_comparison(results)
    print(f"[TIME] Webots degerlendirmesi {elapsed:.1f} s surdu.")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
