#!/usr/bin/env python3
"""
================================================================================
DART CHALLENGE: WEBOTS OPTUNA TPE BULLSEYE KILITLENME OPTIMIZASYONU (1. MODEL)
================================================================================
1. Model (DartTracker / RL Kilitlenme Motoru) parametrelerini 6 farkli mesafede
(100cm, 140cm, 180cm, 220cm, 260cm, 300cm) kalici Webots oturumlari ve
paralel isci havuzu ile optimize eder; her trial sonunda SQLite + JSON kaydeder.
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "analysis" / "turret_fcs") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "analysis" / "turret_fcs"))

from analysis.optuna_registry import build_webots_enqueued_trials, get_study_spec  # noqa: E402
from optuna_utils import recommended_startup_trials  # noqa: E402
from webots_optuna_runtime import (  # noqa: E402
    WEBOTS_EXE,
    atomic_write_json,
    cleanup_webots,
    create_extern_world,
    init_wal_study,
    launch_webots_extern,
    make_rdb_storage,
    run_locked_ask_tell_optimize,
    run_parallel_worker_pool,
    setup_webots_python_env,
    snap_motors_to_zero,
)

SPEC = get_study_spec("dart_tracker")
WORLD_PATH = PROJECT_ROOT / "webots" / "worlds" / "turret_dart.wbt"
ANALYSIS_DIR = PROJECT_ROOT / "analysis" / "turret_dart"
DB_PATH = SPEC.webots_db
RES_FILE = SPEC.webots_json
STUDY_NAME = "dart_bullseye_tracker"

SCENARIOS = [
    (1.00, -0.16, 3.0, 1.3),
    (1.40, +0.20, 3.0, 1.1),
    (1.80, -0.18, 3.0, 1.2),
    (2.20, +0.22, 3.0, 1.0),
    (2.60, -0.14, 3.0, 1.2),
    (3.00, +0.18, 3.0, 1.1),
]

SEARCH_SPACE = SPEC.search_space


def _score_det_arrays(
    sim_t: np.ndarray,
    err_pan: np.ndarray,
    err_tilt: np.ndarray,
    is_locked: np.ndarray,
    cmd_pan: np.ndarray,
    cmd_tilt: np.ndarray,
    weight: float = 1.0,
) -> tuple[float, dict]:
    if len(sim_t) < 15:
        return 999.0, {"error": "insufficient_detections", "count": int(len(sim_t))}

    err_tot = np.hypot(err_pan, err_tilt)
    locked_idx = np.where(is_locked == 1)[0]
    settling_time = float(sim_t[locked_idx[0]] - sim_t[0]) if len(locked_idx) > 0 else float(sim_t[-1] - sim_t[0])

    t_end = sim_t[-1]
    tail_mask = sim_t >= (t_end - 1.0)
    tail_rms = (
        float(np.sqrt(np.mean(err_tot[tail_mask] ** 2)))
        if np.any(tail_mask)
        else float(np.sqrt(np.mean(err_tot ** 2)))
    )

    init_sign_p = float(np.sign(err_pan[0])) if abs(err_pan[0]) > 1.0 else 0.0
    over_p = float(np.max(np.maximum(0.0, -init_sign_p * err_pan))) if init_sign_p != 0.0 else 0.0
    init_sign_t = float(np.sign(err_tilt[0])) if abs(err_tilt[0]) > 1.0 else 0.0
    over_t = float(np.max(np.maximum(0.0, -init_sign_t * err_tilt))) if init_sign_t != 0.0 else 0.0
    overshoot_deg = max(over_p, over_t)

    diff_p = np.diff(cmd_pan)
    diff_t = np.diff(cmd_tilt)
    moves_p = diff_p[np.abs(diff_p) >= 0.05]
    moves_t = diff_t[np.abs(diff_t) >= 0.05]
    flip_p = float(np.mean(np.sign(moves_p[1:]) != np.sign(moves_p[:-1])) * 100.0) if len(moves_p) > 2 else 0.0
    flip_t = float(np.mean(np.sign(moves_t[1:]) != np.sign(moves_t[:-1])) * 100.0) if len(moves_t) > 2 else 0.0
    flip_rate = 0.5 * (flip_p + flip_t)

    tail_lock_pct = float(np.mean(is_locked[tail_mask]) * 100.0) if np.any(tail_mask) else 0.0

    cost = (
        6.0 * tail_rms
        + 0.80 * settling_time
        + 4.0 * overshoot_deg
        + 0.25 * flip_rate
        + 5.0 * (1.0 - tail_lock_pct / 100.0)
    ) * weight

    return float(cost), {
        "settling_time": round(settling_time, 3),
        "tail_rms": round(tail_rms, 3),
        "overshoot_deg": round(overshoot_deg, 3),
        "flip_rate": round(flip_rate, 2),
        "tail_lock_pct": round(tail_lock_pct, 1),
        "cost": round(cost, 3),
    }


def score_scenario_csv(csv_path: Path, weight: float = 1.0) -> tuple[float, dict]:
    """Senaryo telemetrisinden kararlilik, RMS ve kilitlenme metrigini cikarir."""
    if not csv_path.exists():
        return 999.0, {"error": "telemetry_missing"}

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    det_rows = [r for r in rows if int(r.get("target_detected", 0)) == 1]
    if len(det_rows) < 15:
        return 999.0, {"error": "insufficient_detections", "count": len(det_rows)}

    return _score_det_arrays(
        sim_t=np.array([float(r["sim_time_sec"]) for r in det_rows], dtype=float),
        err_pan=np.array([float(r["err_pan"]) for r in det_rows], dtype=float),
        err_tilt=np.array([float(r["err_tilt"]) for r in det_rows], dtype=float),
        is_locked=np.array([int(r["is_locked"]) for r in det_rows], dtype=int),
        cmd_pan=np.array([float(r["cmd_pan_deg"]) for r in det_rows], dtype=float),
        cmd_tilt=np.array([float(r["cmd_tilt_deg"]) for r in det_rows], dtype=float),
        weight=weight,
    )


def run_single_simulation(
    params: dict[str, float],
    target_y: float,
    target_x: float,
    sim_time: float,
    label: str,
    port: int = 1292,
) -> tuple[float, dict]:
    """Tek bir dart tahtasi senaryosu icin Webots'u headless kosturur (legacy cold-start helper)."""
    tmp_dir = Path(tempfile.gettempdir()) / "dart_tracker_optuna"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    dist_tag = f"{int(target_y * 100)}cm"
    tuning_file = tmp_dir / f"tune_{label}_{dist_tag}.json"
    tuning_file.write_text(json.dumps(params, indent=2), encoding="utf-8")

    csv_out = tmp_dir / f"tlm_{label}_{dist_tag}.csv"
    if csv_out.exists():
        csv_out.unlink()

    env = os.environ.copy()
    webots_bin = str(Path(WEBOTS_EXE).parent)
    env["PATH"] = f"{webots_bin}{os.pathsep}{env.get('PATH', '')}"
    env.update(
        {
            "PYTHONUTF8": "1",
            "DART_HEADLESS": "1",
            "DART_MAX_SIM_TIME": str(sim_time),
            "DART_TARGET_X": str(target_x),
            "DART_TARGET_Y": str(target_y),
            "DART_TUNING_JSON": str(tuning_file),
            "DART_TELEMETRY_CSV": str(csv_out),
        }
    )

    proc = subprocess.Popen(
        [
            WEBOTS_EXE,
            f"--port={port}",
            "--batch",
            "--minimize",
            "--no-rendering",
            "--mode=fast",
            "--stdout",
            "--stderr",
            str(WORLD_PATH),
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        proc.wait(timeout=max(25.0, sim_time * 4.0))
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(0.5)

    return score_scenario_csv(csv_out)


def _load_active_baseline() -> tuple[dict[str, float], dict[str, float]]:
    baseline_path = Path(__file__).resolve().parent / "models" / "dart_tracker_params.json"
    raw = {}
    if baseline_path.exists():
        try:
            raw = json.loads(baseline_path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}

    defaults_8d = {
        "deadband_pan_deg": 0.0656,
        "deadband_tilt_deg": 0.1440,
        "taper_pan_deg": 0.5169,
        "taper_tilt_deg": 2.5824,
        "in_flight_damping": 0.6752,
        "reversal_damping": 0.7168,
        "cmd_accel_pan_deg_s2": 192.8647,
        "cmd_accel_tilt_deg_s2": 158.4116,
    }
    base_8d = {}
    for k, (lo, hi) in SEARCH_SPACE.items():
        base_8d[k] = float(np.clip(float(raw.get(k, defaults_8d[k])), lo, hi))

    fixed = {
        "d_err_ema_alpha": float(raw.get("d_err_ema_alpha", 0.7309)),
        "aim_center_ratio": 0.50,
    }
    return base_8d, fixed


def _write_checkpoint_from_study(
    study: optuna.Study,
    total_trials: int,
    n_startup: int,
    baseline_8d: dict[str, float],
    fixed_params: dict[str, float],
) -> dict:
    trials = study.get_trials(deepcopy=False)
    history = []
    for t in trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        params_full = dict(fixed_params)
        params_full.update({k: float(v) for k, v in t.params.items()})
        history.append(
            {
                "trial": int(t.number),
                "cost": float(t.value),
                "avg_rms": float(t.user_attrs.get("avg_rms", 99.0)),
                "avg_over": float(t.user_attrs.get("avg_over", 99.0)),
                "avg_lock": float(t.user_attrs.get("avg_lock", 0.0)),
                "avg_flip": float(t.user_attrs.get("avg_flip", 99.0)),
                "avg_settling": float(t.user_attrs.get("avg_settling", 3.0)),
                "params": params_full,
                "metrics": t.user_attrs.get("metrics", {}),
                "wall_s": t.user_attrs.get("wall_s"),
                "worker_port": t.user_attrs.get("worker_port"),
            }
        )
    history.sort(key=lambda r: r["trial"])

    if history:
        base_rec = next((r for r in history if r["trial"] == 0), history[0])
        best_rec = min(history, key=lambda r: r["cost"])
        baseline_val = float(base_rec["cost"])
        best_val = float(best_rec["cost"])
        best_trial = int(best_rec["trial"])
        best_params = {k: float(best_rec["params"][k]) for k in SEARCH_SPACE}
    else:
        baseline_val = None
        best_val = None
        best_trial = None
        best_params = dict(baseline_8d)

    payload = {
        "best_trial": best_trial,
        "best_value": best_val,
        "baseline_value": baseline_val,
        "n_trials_target": int(total_trials),
        "n_complete": len(history),
        "n_startup_trials": int(n_startup),
        "baseline_params": baseline_8d,
        "best_params": best_params,
        "fixed_params": fixed_params,
        "trials": history,
    }
    atomic_write_json(RES_FILE, payload)
    return payload


def _run_persistent_worker(total_trials: int, port: int, worker_trials: int) -> None:
    setup_webots_python_env(PROJECT_ROOT)
    for extra in (str(PROJECT_ROOT / "turret_dart"),):
        if extra not in sys.path:
            sys.path.insert(0, extra)

    from controller import Supervisor  # noqa: E402
    from actuator_plant import WebotsActuatorPlant  # noqa: E402
    from turret_fcs.config import CONFIG as FCS_CONFIG  # noqa: E402
    from turret_dart.config import CONFIG  # noqa: E402
    from turret_dart.yolo.dart_detector import DartDetector  # noqa: E402
    from turret_dart.dart_tracker import DartTracker  # noqa: E402

    baseline_8d, fixed_params = _load_active_baseline()
    n_startup = recommended_startup_trials(len(SEARCH_SPACE), total_trials)

    tmp_world_dir = Path(tempfile.gettempdir()) / "turret_webots_extern_worlds"
    world_copy = create_extern_world(
        orig_world=WORLD_PATH,
        worlds_dir=PROJECT_ROOT / "webots" / "worlds",
        out_path=tmp_world_dir / f"turret_dart_{port}.wbt",
        asset_folders=("turret_cad_v10", "tf_luna", "logitech_c270", "textures"),
        extern_controller="webots_turret_dart",
    )

    tmp_params_file = Path(tempfile.gettempdir()) / f"dart_worker_params_{port}.json"
    proc = None
    robot = None
    try:
        proc, extern_url = launch_webots_extern(world_copy, port=port, robot_name="turret_fcs")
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
        board_trans = board_node.getField("translation") if board_node else None
        desk_trans = desk_node.getField("translation") if desk_node else None

        detector = DartDetector()
        detector.aim_center_ratio = 0.50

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

        def run_scenario(params_full: dict[str, float], target_y: float, target_x: float, sim_t: float) -> tuple[float, dict]:
            def _reposition_board() -> None:
                if desk_trans:
                    desk_trans.setSFVec3f([target_x, target_y, 0.0])
                if board_trans:
                    board_trans.setSFVec3f([target_x, target_y, 1.05])

            snap_motors_to_zero(
                robot=robot,
                step_fn=lambda: robot.step(timestep),
                pan_motor=pan_motor,
                tilt_motor=tilt_motor,
                get_pos_deg_fn=_get_pos_deg,
                restore_pan_vel=1.5,
                restore_tilt_vel=1.5,
                before_reset_cb=_reposition_board,
            )

            tmp_params_file.write_text(json.dumps(params_full), encoding="utf-8")
            detector.reset()
            tracker = DartTracker(params_path=str(tmp_params_file))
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
            is_locked = False
            last_valid_dist_m = CONFIG.board.nominal_distance_m
            dist_m = last_valid_dist_m
            lidar_window = []

            det_t, det_ep, det_et, det_lk, det_cp, det_ct = [], [], [], [], [], []
            t0 = robot.getTime()

            while (robot.getTime() - t0) < sim_t:
                if robot.step(timestep) == -1:
                    raise RuntimeError("Webots stopped unexpectedly during dart episode")
                ep_t = robot.getTime() - t0

                tilt_raw_deg = math.degrees(tilt_sensor.getValue()) if tilt_sensor else tilt_cmd_deg
                pan_raw_deg = -math.degrees(pan_sensor.getValue()) if pan_sensor else pan_cmd_deg
                raw_lidar_val = lidar.getValue() if lidar else None

                frame_raw = None
                if camera:
                    cam_data = camera.getImage()
                    if cam_data:
                        img_np = np.frombuffer(cam_data, np.uint8).reshape((cam_h, cam_w, 4))
                        import cv2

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

                is_locked = False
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

            return _score_det_arrays(
                sim_t=np.array(det_t, dtype=float),
                err_pan=np.array(det_ep, dtype=float),
                err_tilt=np.array(det_et, dtype=float),
                is_locked=np.array(det_lk, dtype=int),
                cmd_pan=np.array(det_cp, dtype=float),
                cmd_tilt=np.array(det_ct, dtype=float),
                weight=1.0,
            )

        storage = make_rdb_storage(DB_PATH)
        sampler = optuna.samplers.TPESampler(
            seed=42 + port,
            n_startup_trials=n_startup,
            multivariate=True,
        )
        study = optuna.load_study(study_name=STUDY_NAME, storage=storage, sampler=sampler)

        def _suggest(trial: optuna.Trial) -> dict[str, float]:
            params = {k: trial.suggest_float(k, *SEARCH_SPACE[k]) for k in SEARCH_SPACE}
            params_full = dict(fixed_params)
            params_full.update(params)
            return params_full

        def _evaluate(params_full: dict[str, float]) -> tuple[float, dict]:
            t_tr0 = time.perf_counter()
            scenario_costs = []
            scenario_metrics = {}
            for target_y, target_x, sim_t, weight in SCENARIOS:
                dist_tag = f"{int(target_y * 100)}cm"
                cost, m = run_scenario(params_full, target_y=target_y, target_x=target_x, sim_t=sim_t)
                scenario_costs.append(cost * weight)
                scenario_metrics[dist_tag] = m

            robust_cost = float(np.mean(scenario_costs) + 0.30 * np.max(scenario_costs))
            valid_m = [m for m in scenario_metrics.values() if "tail_rms" in m]
            attrs = {
                "avg_rms": float(np.mean([m["tail_rms"] for m in valid_m])) if valid_m else 99.0,
                "avg_over": float(np.mean([m["overshoot_deg"] for m in valid_m])) if valid_m else 99.0,
                "avg_lock": float(np.mean([m["tail_lock_pct"] for m in valid_m])) if valid_m else 0.0,
                "avg_flip": float(np.mean([m["flip_rate"] for m in valid_m])) if valid_m else 99.0,
                "avg_settling": float(np.mean([m["settling_time"] for m in valid_m])) if valid_m else 3.0,
                "metrics": scenario_metrics,
                "wall_s": round(time.perf_counter() - t_tr0, 3),
                "worker_port": port,
            }
            return robust_cost, attrs

        def _after_tell(st: optuna.Study) -> None:
            _write_checkpoint_from_study(st, total_trials, n_startup, baseline_8d, fixed_params)

        run_locked_ask_tell_optimize(
            study=study,
            lock_path=DB_PATH.with_suffix(".lock"),
            n_trials=worker_trials,
            suggest_fn=_suggest,
            eval_fn=_evaluate,
            after_tell_fn=_after_tell,
        )
        print(f"[Worker {port}] Finished {worker_trials} trials.", flush=True)
    finally:
        cleanup_webots(robot, proc)
        if tmp_params_file.exists():
            tmp_params_file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Webots Dart Tracker Optuna Optimization")
    parser.add_argument("--trials", type=int, default=160, help="Number of Optuna trials (default: 160)")
    parser.add_argument("--workers", type=int, default=3, help="Number of parallel Webots workers")
    parser.add_argument("--port", type=int, default=1340, help="Base Webots TCP/IPC port")
    parser.add_argument("--presweep-json", type=Path, default=None, help="Asama 1 Python presweep JSON yolu")
    parser.add_argument("--fresh", action="store_true", help="Reset existing SQLite study and start fresh")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-trials", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        _run_persistent_worker(total_trials=args.trials, port=args.port, worker_trials=args.worker_trials)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    baseline_8d, fixed_params = _load_active_baseline()
    n_startup = recommended_startup_trials(len(SEARCH_SPACE), args.trials)
    enqueued, presweep_meta = build_webots_enqueued_trials(
        "dart_tracker",
        baseline_8d,
        presweep_path=args.presweep_json,
    )

    print("=" * 78)
    print(f"  WEBOTS KALICI PARALEL OPTUNA: DART TRACKER (N={args.trials}, startup={n_startup}, workers={args.workers})")
    print(
        f"  Presweep Warm-Start: {presweep_meta['n_presweep_enqueued']} aday "
        f"(Kaynak: {presweep_meta['presweep_source'] or 'yok'})"
    )
    print(f"  Senaryolar: {[f'{int(s[0]*100)}cm' for s in SCENARIOS]}")
    print("=" * 78, flush=True)

    init_wal_study(
        db_path=DB_PATH,
        study_name=STUDY_NAME,
        enqueued_trials=enqueued,
        fresh=args.fresh,
        ckpt_path=RES_FILE,
    )
    ports = [args.port + i for i in range(args.workers)]
    run_parallel_worker_pool(
        python_exe=sys.executable,
        worker_script=Path(__file__).resolve(),
        common_args=["--trials", str(args.trials)],
        ports=ports,
        total_trials=args.trials,
        db_path=DB_PATH,
        study_name=STUDY_NAME,
        ckpt_path=RES_FILE,
        progress_label="Dart-Bullseye",
    )

    study = optuna.load_study(study_name=STUDY_NAME, storage=make_rdb_storage(DB_PATH))
    payload = _write_checkpoint_from_study(study, args.trials, n_startup, baseline_8d, fixed_params)
    payload["presweep_meta"] = presweep_meta
    atomic_write_json(RES_FILE, payload)

    print("\n" + "=" * 78)
    print(f"  DART OPTIMIZASYONU TAMAMLANDI! En Iyi: Trial #{payload['best_trial']}")
    print(f"  Maliyet: {payload['baseline_value']:.3f} -> {payload['best_value']:.3f}")
    print("=" * 78, flush=True)

    out_dir = Path(__file__).resolve().parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_params_out = dict(fixed_params)
    best_params_out.update(payload["best_params"])
    atomic_write_json(out_dir / "dart_tracker_params_webots.json", best_params_out)
    accepted = (
        payload["best_value"] is not None
        and payload["baseline_value"] is not None
        and float(payload["best_value"]) < float(payload["baseline_value"])
    )
    if accepted:
        atomic_write_json(out_dir / "dart_tracker_params.json", best_params_out)


if __name__ == "__main__":
    main()
