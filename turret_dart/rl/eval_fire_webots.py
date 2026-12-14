"""
================================================================================
DART CHALLENGE: CANLI WEBOTS R2025a KAPALI CEVRIM 27-D FIRE POLICY TESTI
================================================================================
Gercek Webots R2025a dijital ikizinde (Supervisor + WebotsActuatorPlant +
DartDetector + TF-Luna LiDAR + kayan pencereli update_target_motion):
  - Aktif Sifir-Oracle 27-D Bagimsiz Fire Policy (`dart_fire_policy.npz`)
modelini 6 statik mesafe (BULL r=1.5 cm + T20 r=2.2 cm) ve 5 donen tahta
senaryosu uzerinde uctan uca degerlendirir.

KULLANIM:
  .\\venv\\Scripts\\python.exe -B turret_dart/rl/eval_fire_webots.py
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
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_dart.dartboard_targets import PRESET_TARGETS, target_offset_to_pixel  # noqa: E402
from turret_dart.rl.eval_tracker_webots import ROTATING_SCENARIOS, SCENARIOS, WORLD_PATH  # noqa: E402
from turret_dart.rl_fire import (  # noqa: E402
    DEFAULT_DART_FIRE_POLICY_PATH as DEFAULT_FIRE_POLICY_PATH,
    StandaloneFirePolicy,
    build_fire_27_obs,
)
from turret_dart.rl_tracker import RLTracker as DartTracker  # noqa: E402


def _load_webots_runtime():
    analysis_fcs = str(PROJECT_ROOT / "analysis" / "turret_fcs")
    if analysis_fcs not in sys.path:
        sys.path.insert(0, analysis_fcs)
    import webots_optuna_runtime as rt

    return rt


def evaluate_fire_policies_in_webots(
    fire_policy_path: Path = DEFAULT_FIRE_POLICY_PATH,
    port: int = 1367,
) -> dict[str, Any]:
    """Canli Webots R2025a oturumunda Sifir-Oracle 27-D Bagimsiz Fire Policy degerlendirmesi."""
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

    standalone = StandaloneFirePolicy(fire_policy_path)
    tracker = DartTracker(direct_policy=True, load_fire_policy=False)

    tmp_world_dir = Path(tempfile.gettempdir()) / "turret_webots_extern_worlds"
    world_copy = rt.create_extern_world(
        orig_world=WORLD_PATH,
        worlds_dir=PROJECT_ROOT / "webots" / "worlds",
        out_path=tmp_world_dir / f"turret_dart_fire_eval_{port}.wbt",
        asset_folders=("turret_cad_v10", "tf_luna", "logitech_c270", "textures"),
        extern_controller="webots_turret_dart",
    )

    proc = None
    robot = None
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
        obs_delay_s = float(os.environ.get("WEBOTS_OBS_DELAY_S", str(3 * dt)))

        def _get_pos_deg() -> tuple[float, float]:
            p = -math.degrees(pan_sensor.getValue()) if pan_sensor else 0.0
            t = math.degrees(tilt_sensor.getValue()) if tilt_sensor else 0.0
            return float(p), float(t)

        def _run_episode(
            *,
            label: str,
            group: str,
            target_y: float,
            target_x: float,
            dx_base: float,
            dz_base: float,
            radius_m: float,
            omega_rad_s: float,
            target_radius_m: float,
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
            last_valid_dist_m = target_y
            dist_m = target_y
            lidar_window: list[float] = []
            nominal_speed = 11.7

            first_shot: Optional[dict[str, Any]] = None
            t0 = robot.getTime()

            while (robot.getTime() - t0) < sim_t:
                ep_t = robot.getTime() - t0
                if abs(omega_rad_s) > 1e-6 and board_rot_field:
                    board_rot_field.setSFRotation([0.0, 1.0, 0.0, float(omega_rad_s * ep_t)])
                if robot.step(timestep) == -1:
                    raise RuntimeError("Webots stepped -1 during fire eval")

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
                _, (frame_bgr, pan_obs_deg, tilt_obs_deg, obs_lidar_val) = plant.push_and_get_observation(
                    ep_t, (frame_raw, pan_raw_deg, tilt_raw_deg, raw_lidar_val)
                )

                detection = detector.detect(frame_bgr, tilt_deg=tilt_obs_deg)

                cos_tilt = max(0.5, math.cos(math.radians(tilt_obs_deg)))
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
                    if abs(omega_rad_s) > 1e-6:
                        ang_obs = omega_rad_s * obs_time_s
                        dx_obs = radius_m * math.cos(ang_obs)
                        dz_obs = radius_m * math.sin(ang_obs)
                    else:
                        dx_obs = dx_base
                        dz_obs = dz_base

                    aim_cx, aim_cy = target_offset_to_pixel(
                        detection.bbox,
                        detection.center_px,
                        dx_m=dx_obs,
                        dz_m=dz_obs,
                    )
                    x1, _, x2, _ = detection.bbox
                    board_r_px = max(12.0, 0.5 * float(x2 - x1))
                    tracker.update_target_motion(
                        aim_px=(aim_cx, aim_cy),
                        board_center_px=detection.center_px,
                        board_radius_px=board_r_px,
                        dt=dt,
                    )
                    d_pan, d_tilt, _ = tracker.compute(
                        cx=aim_cx,
                        cy=aim_cy,
                        center_x=cam_w // 2,
                        center_y=cam_h // 2,
                        screen_w=cam_w,
                        screen_h=cam_h,
                        distance_m=dist_m,
                        dt=dt,
                    )

                    obs_21 = tracker._last_obs_21
                    b_trig = False
                    b_prob = 0.0
                    if obs_21 is not None:
                        obs_27 = build_fire_27_obs(
                            obs_21=obs_21,
                            target_radius_m=target_radius_m,
                            dist_m=dist_m,
                            speed_mps=nominal_speed,
                            rel_speed=float(tracker._rel_speed_ema),
                            det_conf=float(detection.confidence),
                            shot_unc=0.50,
                            elapsed_s=ep_t,
                        )
                        b_trig, b_prob = standalone.predict_fire(obs_27)

                    # Taretin gercek anlik pozu + dart ucus suresi (t_flight) sonrasi fiziksel vurus hatasi
                    aim_ep = math.degrees(math.atan((aim_cx - cam_w / 2.0) / fx))
                    aim_et = math.degrees(math.atan(-(aim_cy - cam_h / 2.0) / fy))
                    t_flight = float(np.clip(target_y / nominal_speed, 0.08, 0.28))
                    if abs(omega_rad_s) > 1e-6:
                        ang_imp = omega_rad_s * (ep_t + t_flight)
                        dx_imp = radius_m * math.cos(ang_imp)
                        dz_imp = radius_m * math.sin(ang_imp)
                    else:
                        dx_imp, dz_imp = dx_obs, dz_obs

                    d_pan_since_obs = pan_raw_deg - float(pan_obs_deg)
                    d_tilt_since_obs = tilt_raw_deg - float(tilt_obs_deg)
                    d_tgt_pan = math.degrees(math.atan2(dx_imp - dx_obs, max(0.3, target_y)))
                    d_tgt_tilt = math.degrees(math.atan2(dz_imp - dz_obs, max(0.3, target_y)))

                    imp_ep = aim_ep - d_pan_since_obs + d_tgt_pan
                    imp_et = aim_et - d_tilt_since_obs + d_tgt_tilt
                    imp_err_m = math.hypot(
                        target_y * math.tan(math.radians(imp_ep)),
                        target_y * math.tan(math.radians(imp_et)),
                    )
                    imp_err_deg = math.hypot(imp_ep, imp_et)
                    is_hit = imp_err_m <= target_radius_m

                    if first_shot is None and b_trig:
                        first_shot = {
                            "time_s": round(float(ep_t), 3),
                            "imp_err_cm": round(float(imp_err_m * 100.0), 3),
                            "imp_err_deg": round(float(imp_err_deg), 3),
                            "hit": bool(is_hit),
                            "det_conf": round(float(detection.confidence), 3),
                            "prob": round(float(b_prob), 3),
                        }

                    pan_cmd_deg = float(np.clip(pan_cmd_deg + d_pan, pan_min_deg, pan_max_deg))
                    tilt_cmd_deg = float(np.clip(tilt_cmd_deg + d_tilt, tilt_min_deg, tilt_max_deg))
                    act_pan, act_tilt = plant.step_command(pan_cmd_deg, tilt_cmd_deg)
                    if pan_motor:
                        pan_motor.setPosition(math.radians(-act_pan))
                    if tilt_motor:
                        tilt_motor.setPosition(math.radians(act_tilt))

            return {
                "label": label,
                "group": group,
                "dist_m": float(target_y),
                "target_radius_cm": round(float(target_radius_m * 100.0), 2),
                "shot": first_shot,
            }

        episodes: list[dict[str, Any]] = []
        bull_spec = PRESET_TARGETS[1]
        t20_spec = PRESET_TARGETS[2]
        for dist_m, bx, sim_t, _ in SCENARIOS:
            episodes.append(
                _run_episode(
                    label=f"BULL_{int(round(dist_m * 100))}cm",
                    group="static_bullseye",
                    target_y=dist_m,
                    target_x=bx,
                    dx_base=bull_spec.dx_m,
                    dz_base=bull_spec.dz_m,
                    radius_m=0.0,
                    omega_rad_s=0.0,
                    target_radius_m=0.015,
                    sim_t=sim_t,
                )
            )
            episodes.append(
                _run_episode(
                    label=f"T20_{int(round(dist_m * 100))}cm",
                    group="static_ring",
                    target_y=dist_m,
                    target_x=bx,
                    dx_base=t20_spec.dx_m,
                    dz_base=t20_spec.dz_m,
                    radius_m=0.0,
                    omega_rad_s=0.0,
                    target_radius_m=0.022,
                    sim_t=sim_t,
                )
            )
        for dist_m, bx, rad, omg, dur_s, label in ROTATING_SCENARIOS:
            episodes.append(
                _run_episode(
                    label=label,
                    group="rotating_segment",
                    target_y=dist_m,
                    target_x=bx,
                    dx_base=0.0,
                    dz_base=0.0,
                    radius_m=rad,
                    omega_rad_s=omg,
                    target_radius_m=0.022,
                    sim_t=dur_s,
                )
            )
    finally:
        rt.cleanup_webots(robot, proc)

    groups = ("static_bullseye", "static_ring", "rotating_segment")
    summary: dict[str, Any] = {}
    for grp in (*groups, "OVERALL"):
        sub = episodes if grp == "OVERALL" else [e for e in episodes if e["group"] == grp]
        n = max(1, len(sub))
        fired = [e["shot"] for e in sub if e["shot"] is not None]
        hits = sum(1 for s in fired if s["hit"])
        summary[grp] = {
            "episodes": len(sub),
            "hit_rate_pct": round(100.0 * hits / n, 1),
            "precision_pct": round(100.0 * hits / len(fired), 1) if fired else 0.0,
            "fire_rate_pct": round(100.0 * len(fired) / n, 1),
            "mean_err_cm": round(float(np.mean([s["imp_err_cm"] for s in fired])), 2) if fired else 0.0,
            "mean_err_deg": round(float(np.mean([s["imp_err_deg"] for s in fired])), 2) if fired else 0.0,
            "mean_fire_time_s": round(float(np.mean([s["time_s"] for s in fired])), 2) if fired else 0.0,
        }

    return {
        "standalone_threshold": float(standalone.threshold),
        "episodes_total": len(episodes),
        "summary": summary,
        "episodes": episodes,
    }


def print_webots_summary(results: dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print(f"CANLI WEBOTS R2025a 27-D FIRE POLICY TESTI ({results['episodes_total']} Senaryo)")
    print("=" * 96)
    print(
        f"{'Politika':<30} | {'Grup':<16} | {'Hit%':>6} | {'Prec%':>6} | {'Fire%':>6} | "
        f"{'Err(cm)':>7} | {'Err(deg)':>8} | {'T(s)':>5}"
    )
    print("-" * 96)
    label = f"Standalone 27D (thr={results['standalone_threshold']:.2f})"
    for grp in ("static_bullseye", "static_ring", "rotating_segment", "OVERALL"):
        m = results["summary"][grp]
        print(
            f"{label:<30} | {grp:<16} | {m['hit_rate_pct']:>5.1f}% | {m['precision_pct']:>5.1f}% | "
            f"{m['fire_rate_pct']:>5.1f}% | {m['mean_err_cm']:>7.2f} | {m['mean_err_deg']:>8.2f} | "
            f"{m['mean_fire_time_s']:>5.2f}"
        )
    print("-" * 96)


def main() -> None:
    parser = argparse.ArgumentParser(description="Canli Webots R2025a 27-D Fire Policy testi")
    parser.add_argument("--port", type=int, default=1367)
    parser.add_argument("--policy", type=Path, default=DEFAULT_FIRE_POLICY_PATH)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    results = evaluate_fire_policies_in_webots(fire_policy_path=args.policy, port=args.port)
    elapsed = time.perf_counter() - t0
    print_webots_summary(results)
    print(f"[TIME] Canli Webots testi {elapsed:.1f} s surdu.")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[SAVED] Webots sonuclari kaydedildi: {args.json_out}")


if __name__ == "__main__":
    main()
