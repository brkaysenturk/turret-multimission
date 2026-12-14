"""
================================================================================
BASKET CHALLENGE: 1. MODEL WEBOTS 6-MESAFE KARSILASTIRMA DEGERLENDIRICISI
================================================================================
Bu betik; Webots dijital ikizinde 6 farkli mesafe ve yanal ofset senaryosunda
(100, 140, 180, 220, 260, 300 cm; her biri 3.5 s) iki takipciyi kafa kafaya
kiyaslar:
  1. Eski Sarmalayicili (Wrapped) Taban: `tracker_policy_v2-1.npz` + `cup_tracker_params.json`
  2. Yeni 0-Wrapper Saf RL: `cup_tracker_policy.npz` (`zero_wrapper=True`)

Metrikler (`turret_core/static_tracker_scoring.py`):
  Tail RMS (deg), Tail Lock %, Overshoot (deg), Flip Rate %, Settling (s), Jerk, Cost.

KULLANIM:
  .\\venv\\Scripts\\python.exe turret_basket/rl/eval_tracker_webots.py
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
from turret_basket.rl_tracker import (  # noqa: E402
    DEFAULT_CUP_TRACKER_POLICY_PATH,
    RLTracker as CupTracker,
)

WORLD_PATH = PROJECT_ROOT / "webots" / "worlds" / "turret_basket.wbt"
LEGACY_PARAMS_PATH = Path(__file__).resolve().parent / "models" / "cup_tracker_params.json"

SCENARIOS: list[tuple[float, float, float, float]] = [
    (1.00, -0.16, STATIC_TRACKER_SCENARIO_DURATION_S, 1.3),
    (1.40, +0.20, STATIC_TRACKER_SCENARIO_DURATION_S, 1.1),
    (1.80, -0.18, STATIC_TRACKER_SCENARIO_DURATION_S, 1.2),
    (2.20, +0.22, STATIC_TRACKER_SCENARIO_DURATION_S, 1.0),
    (2.60, -0.14, STATIC_TRACKER_SCENARIO_DURATION_S, 1.2),
    (3.00, +0.18, STATIC_TRACKER_SCENARIO_DURATION_S, 1.1),
]


def _load_webots_runtime():
    analysis_fcs = str(PROJECT_ROOT / "analysis" / "turret_fcs")
    if analysis_fcs not in sys.path:
        sys.path.insert(0, analysis_fcs)
    import webots_optuna_runtime as rt

    return rt


def evaluate_trackers_in_webots(
    configs: list[dict[str, Any]],
    port: int = 1355,
) -> dict[str, dict[str, Any]]:
    """Verilen takipci konfigurasyonlarini tek Webots oturumunda 6 mesafede olcer."""
    rt = _load_webots_runtime()
    rt.setup_webots_python_env(PROJECT_ROOT)
    basket_dir = str(PROJECT_ROOT / "turret_basket")
    if basket_dir not in sys.path:
        sys.path.insert(0, basket_dir)

    import cv2  # noqa: E402
    from actuator_plant import WebotsActuatorPlant  # noqa: E402
    from controller import Supervisor  # noqa: E402
    from turret_basket.config import CONFIG  # noqa: E402
    from turret_basket.yolo.cup_detector import CupDetector  # noqa: E402
    from turret_fcs.config import CONFIG as FCS_CONFIG  # noqa: E402

    tmp_world_dir = Path(tempfile.gettempdir()) / "turret_webots_extern_worlds"
    world_copy = rt.create_extern_world(
        orig_world=WORLD_PATH,
        worlds_dir=PROJECT_ROOT / "webots" / "worlds",
        out_path=tmp_world_dir / f"turret_basket_eval_{port}.wbt",
        asset_folders=("turret_cad_v10", "tf_luna", "logitech_c270", "cup_mug"),
        extern_controller="webots_turret_basket",
    )

    proc = None
    robot = None
    results: dict[str, dict[str, Any]] = {}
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

        cup_node = robot.getFromDef("CUP")
        desk_node = robot.getFromDef("CUP_DESK")
        cup_trans_field = cup_node.getField("translation") if cup_node else None
        cup_rot_field = cup_node.getField("rotation") if cup_node else None
        desk_trans_field = desk_node.getField("translation") if desk_node else None

        detector = CupDetector()
        detector.aim_mouth_ratio = 0.10

        pan_min_deg = CONFIG.hardware.pan_min_deg - CONFIG.hardware.pan_center_deg
        pan_max_deg = CONFIG.hardware.pan_max_deg - CONFIG.hardware.pan_center_deg
        tilt_min_deg = CONFIG.hardware.tilt_min_deg - CONFIG.hardware.tilt_center_deg
        tilt_max_deg = CONFIG.hardware.tilt_max_deg - CONFIG.hardware.tilt_center_deg
        lock_thr = CONFIG.cup.lock_threshold_frames
        obs_delay_s = float(os.environ.get("WEBOTS_OBS_DELAY_S", str(3 * dt)))

        def _get_pos_deg() -> tuple[float, float]:
            p = -math.degrees(pan_sensor.getValue()) if pan_sensor else 0.0
            t = math.degrees(tilt_sensor.getValue()) if tilt_sensor else 0.0
            return float(p), float(t)

        def _run_one(tracker: CupTracker, target_y: float, target_x: float, sim_t: float, weight: float) -> tuple[float, dict[str, Any]]:
            def _reposition_cup() -> None:
                if desk_trans_field:
                    desk_trans_field.setSFVec3f([0.0, target_y, 0.0])
                if cup_trans_field:
                    cup_trans_field.setSFVec3f([target_x, target_y, 0.71])
                if cup_rot_field:
                    cup_rot_field.setSFRotation([0.0, 0.0, 1.0, 0.0])
                if cup_node:
                    cup_node.resetPhysics()

            rt.snap_motors_to_zero(
                robot=robot,
                step_fn=lambda: robot.step(timestep),
                pan_motor=pan_motor,
                tilt_motor=tilt_motor,
                get_pos_deg_fn=_get_pos_deg,
                restore_pan_vel=1.5,
                restore_tilt_vel=1.5,
                before_reset_cb=_reposition_cup,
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
            last_valid_dist_m = CONFIG.cup.nominal_distance_m
            dist_m = last_valid_dist_m
            lidar_window: list[float] = []

            det_t, det_ep, det_et, det_lk, det_cp, det_ct = [], [], [], [], [], []
            t0 = robot.getTime()

            while (robot.getTime() - t0) < sim_t:
                if robot.step(timestep) == -1:
                    raise RuntimeError("Webots stepped -1 during cup eval")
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
                    lidar_center_dist = (float(obs_lidar_val) + CONFIG.cup.cup_center_offset_m) * cos_tilt
                else:
                    lidar_center_dist = 0.0

                beam_on_cup = (
                    detection.detected
                    and abs(detection.err_pan_deg) < 1.15
                    and abs(detection.err_tilt_deg) < 1.35
                    and (CONFIG.cup.lidar_range_min_m <= lidar_center_dist <= CONFIG.cup.lidar_range_max_m)
                )
                if beam_on_cup:
                    lidar_window.append(lidar_center_dist)
                    if len(lidar_window) > 3:
                        lidar_window.pop(0)
                    sorted_w = sorted(lidar_window)
                    dist_m = float(sorted_w[len(sorted_w) // 2])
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

        for cfg in configs:
            name = str(cfg["name"])
            tracker = cfg["factory"]()
            per_dist: dict[str, dict[str, Any]] = {}
            weighted_costs: list[float] = []
            for target_y, target_x, sim_t, weight in SCENARIOS:
                tag = f"{int(round(target_y * 100))}cm"
                w_cost, m = _run_one(tracker, target_y, target_x, sim_t, weight)
                per_dist[tag] = m
                weighted_costs.append(w_cost)

            valid = [m for m in per_dist.values() if "tail_rms" in m]
            robust_cost = float(np.mean(weighted_costs) + 0.30 * np.max(weighted_costs))
            summary = {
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
            results[name] = summary
    finally:
        rt.cleanup_webots(robot, proc)

    return results


def print_comparison(results: dict[str, dict[str, Any]]) -> None:
    """6-mesafe Webots sonuclarini duz metin tablo halinde yazdirir."""
    print("=" * 108)
    print("BASKET POLICY 1: WEBOTS 6-MESAFE KARSILASTIRMA (100..300 cm, 3.5 s)")
    print("=" * 108)
    print(
        f"{'Model':<28} | {'Mesafe':<6} | {'TailRMS':>7} | {'Lock %':>7} | "
        f"{'Over':>6} | {'Flip %':>7} | {'Settle':>6} | {'Jerk':>7} | {'Cost':>7}"
    )
    print("-" * 108)
    for model_name, data in results.items():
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Basket Policy 1 Webots 6-mesafe karsilastirma")
    parser.add_argument("--port", type=int, default=1355)
    parser.add_argument("--candidate", type=Path, default=None, help="Ozel 0-wrapper aday .npz yolu")
    parser.add_argument("--legacy-only", action="store_true", help="Yalnizca eski sarmalayicili tabani olc")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    configs: list[dict[str, Any]] = [
        {
            "name": "Legacy Wrapped (v2-1+json)",
            "factory": lambda: CupTracker(
                model_path=str(DEFAULT_TRACKER_POLICY_PATH),
                params_path=str(LEGACY_PARAMS_PATH),
                zero_wrapper=False,
            ),
        }
    ]
    if not args.legacy_only:
        cand_path = Path(args.candidate) if args.candidate is not None else DEFAULT_CUP_TRACKER_POLICY_PATH
        if not cand_path.exists():
            raise FileNotFoundError(f"Aday model bulunamadi: {cand_path}")
        configs.append(
            {
                "name": "New 0-Wrapper (cup_policy)",
                "factory": lambda p=str(cand_path): CupTracker(
                    model_path=p,
                    zero_wrapper=True,
                ),
            }
        )

    t0 = time.perf_counter()
    results = evaluate_trackers_in_webots(configs, port=args.port)
    elapsed = time.perf_counter() - t0
    print_comparison(results)
    print(f"[TIME] Webots 6-mesafe degerlendirmesi {elapsed:.1f} s surdu.")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
