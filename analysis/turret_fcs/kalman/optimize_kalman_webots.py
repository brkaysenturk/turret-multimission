#!/usr/bin/env python3
"""
================================================================================
MODUL: WEBOTS COKLU MESAFE & PROFIL CV KALMAN OPTUNA TPE OPTIMIZASYONU
================================================================================
Gercek Webots + YOLOv8n + ByteTrack + 30 ms ZOH servo lag + 1.61 deg backlash
altinda CV Kalman filtresi ve ego-hareket gozlemcisi parametrelerini:
  - sigma_a
  - r_var
  - deadband_low
  - deadband_span  (deadband_high = deadband_low + deadband_span)
  - ego_tau_s
kalici Webots oturumlari ve paralel isci havuzu ile optimize eder.

Asama 1 Python on taramasi (`fcs_kalman_python_presweep.json`) varsa en iyi
adaylar otomatik olarak warm-start (Trial #1..K) olarak eklenir.
================================================================================
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "analysis" / "turret_fcs") not in sys.path:
    sys.path.insert(0, str(ROOT / "analysis" / "turret_fcs"))
if str(ROOT / "analysis" / "turret_fcs" / "controllers" / "p") not in sys.path:
    sys.path.insert(0, str(ROOT / "analysis" / "turret_fcs" / "controllers" / "p"))

from analysis.optuna_registry import build_webots_enqueued_trials, get_study_spec  # noqa: E402
from optuna_utils import recommended_startup_trials, recommended_webots_startup_trials  # noqa: E402
from turret_fcs.config import CONFIG  # noqa: E402
from webots_optuna_runtime import (  # noqa: E402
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
from optimize_p_controller_webots import (  # noqa: E402
    BALLOON_FIXED_Z,
    BALLOON_OFFSET_X,
    BALLOON_OFFSET_Y,
    BALLOON_OFFSET_Z,
    BALLOON_PROFILES,
    BALLOON_START_X,
    BALLOON_TREMOR_M,
    TUNING_SCENARIOS,
    TURRET_CAM_Y_M,
    TURRET_CAM_Z_M,
    _balloon_target_offsets,
    _reset_bytetrack,
    _set_balloon_pose,
)

WORLD = ROOT / "webots" / "worlds" / "turret_fcs.wbt"
SPEC = get_study_spec("fcs_kalman")
DB_PATH = SPEC.webots_db
OUT_PATH = SPEC.webots_json
STUDY_NAME = "fcs_webots_kalman"
KALMAN_SPACE = SPEC.search_space

KALMAN_BASELINE = {
    "sigma_a": float(CONFIG.kalman.sigma_a),
    "r_var": float(CONFIG.kalman.r_var),
    "deadband_low": float(CONFIG.kalman.velocity_deadband_low_px_s),
    "deadband_span": max(
        10.0, float(CONFIG.kalman.velocity_deadband_high_px_s - CONFIG.kalman.velocity_deadband_low_px_s)
    ),
    "ego_tau_s": float(CONFIG.control.ego_tau_s),
}

STATIC_GUARD_SCENARIO = (0, 2.0, 3.5)


def _resolve_params(params: dict[str, float]) -> dict[str, float]:
    low = float(params["deadband_low"])
    span = float(params["deadband_span"])
    return {
        "sigma_a": float(params["sigma_a"]),
        "r_var": float(params["r_var"]),
        "deadband_low": low,
        "deadband_span": span,
        "deadband_high": low + span,
        "ego_tau_s": float(params["ego_tau_s"]),
    }


def _balloon_world_az_el(prof: int, dist_m: float, t: float) -> tuple[float, float] | None:
    dx, dz = _balloon_target_offsets(prof, t, dist_m)
    if dx is None or dz is None:
        return None
    if BALLOON_PROFILES[prof]["kind"] != "static":
        dx += BALLOON_TREMOR_M * math.sin(5.3 * t)
        dz += BALLOON_TREMOR_M * math.sin(7.7 * t + 0.4)
    gx = BALLOON_START_X + dx + BALLOON_OFFSET_X
    gy = max(0.20, dist_m + BALLOON_OFFSET_Y - TURRET_CAM_Y_M)
    gz = (BALLOON_FIXED_Z + dz + BALLOON_OFFSET_Z) - TURRET_CAM_Z_M
    az = math.degrees(math.atan2(gx, gy))
    el = math.degrees(math.atan2(gz, math.hypot(gx, gy)))
    return az, el


def _balloon_world_vel_deg_s(prof: int, dist_m: float, t: float) -> tuple[float, float] | None:
    dt_fd = 0.01
    p_plus = _balloon_world_az_el(prof, dist_m, t + dt_fd)
    p_minus = _balloon_world_az_el(prof, dist_m, max(0.0, t - dt_fd))
    if p_plus is None or p_minus is None:
        return None
    dt_span = (t + dt_fd) - max(0.0, t - dt_fd)
    if dt_span <= 1e-6:
        return None
    return (p_plus[0] - p_minus[0]) / dt_span, (p_plus[1] - p_minus[1]) / dt_span


def _write_checkpoint_from_study(
    study: optuna.Study,
    n_trials_target: int,
    n_startup: int,
    presweep_meta: dict | None = None,
) -> dict:
    trials = study.get_trials(deepcopy=False)
    records = []
    for t in trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        records.append(
            {
                "trial": int(t.number),
                "cost": float(t.value),
                "robust_cost_9": t.user_attrs.get("robust_cost_9"),
                "params": {k: float(v) for k, v in t.params.items()},
                "resolved_params": t.user_attrs.get("resolved_params", _resolve_params(t.params)),
                "metrics": t.user_attrs.get("metrics", {}),
                "wall_s": t.user_attrs.get("wall_s"),
                "worker_port": t.user_attrs.get("worker_port"),
            }
        )
    records.sort(key=lambda r: r["trial"])

    if records:
        base_rec = next((r for r in records if r["trial"] == 0), records[0])
        best_rec = min(records, key=lambda r: r["cost"])
        baseline_cost = float(base_rec["cost"])
        baseline_robust_9 = base_rec.get("robust_cost_9")
        baseline_metrics = base_rec["metrics"]
        best_cost = float(best_rec["cost"])
        best_robust_9 = best_rec.get("robust_cost_9")
        best_trial = int(best_rec["trial"])
        best_params = dict(best_rec["resolved_params"])
        best_metrics = best_rec["metrics"]
        accepted = best_cost < baseline_cost
    else:
        baseline_cost = None
        baseline_robust_9 = None
        baseline_metrics = {}
        best_cost = None
        best_robust_9 = None
        best_trial = None
        best_params = _resolve_params(KALMAN_BASELINE)
        best_metrics = {}
        accepted = False

    summary = {
        "mode": "KALMAN",
        "accepted": accepted,
        "n_trials_target": int(n_trials_target),
        "n_complete": len(records),
        "n_startup_trials": int(n_startup),
        "baseline_cost": baseline_cost,
        "baseline_robust_cost_9": baseline_robust_9,
        "best_cost": best_cost,
        "best_robust_cost_9": best_robust_9,
        "best_trial": best_trial,
        "baseline_params": _resolve_params(KALMAN_BASELINE),
        "best_params": best_params,
        "baseline_metrics": baseline_metrics,
        "best_metrics": best_metrics,
        "trials": records,
    }
    if presweep_meta is not None:
        summary["presweep_meta"] = presweep_meta
    atomic_write_json(OUT_PATH, summary)
    return summary


def _run_persistent_worker(
    total_trials: int,
    port: int,
    worker_trials: int,
    startup_trials: int | None = None,
) -> None:
    setup_webots_python_env(ROOT)

    from ultralytics import YOLO  # noqa: E402
    from turret_fcs.fcs_manager import FCSManager  # noqa: E402
    from turret_fcs.target_selector import resolve_target_classes  # noqa: E402
    from webots_hardware_interface import WebotsHardwareInterface  # noqa: E402

    n_startup = (
        int(startup_trials)
        if startup_trials is not None
        else recommended_startup_trials(len(KALMAN_SPACE), total_trials)
    )
    tmp_world_dir = Path(tempfile.gettempdir()) / "turret_webots_extern_worlds"
    world_copy = create_extern_world(
        orig_world=WORLD,
        worlds_dir=ROOT / "webots" / "worlds",
        out_path=tmp_world_dir / f"turret_fcs_kalman_{port}.wbt",
        asset_folders=("turret_cad_v10", "tf_luna", "logitech_c270", "red_ballonn"),
        extern_controller="webots_turret_fcs",
        none_controllers=("balloon_mover",),
    )

    proc = None
    hw = None
    try:
        proc, extern_url = launch_webots_extern(world_copy, port=port, robot_name="turret_fcs")
        os.environ["WEBOTS_CONTROLLER_URL"] = extern_url
        hw = WebotsHardwareInterface()

        balloon_node = hw.robot.getFromDef("BALLOON")
        if balloon_node is None:
            raise RuntimeError("BALLOON DEF node not found in Webots world")
        trans_field = balloon_node.getField("translation")

        model_path = ROOT / CONFIG.paths.yolo_model
        if not model_path.exists():
            raise FileNotFoundError(f"YOLO model missing: {model_path}")
        engine_path = model_path.with_suffix(".engine")
        if engine_path.exists() and engine_path.stat().st_size > 1000:
            model_path = engine_path
        model = YOLO(str(model_path), task="detect")
        allowed_class_ids = resolve_target_classes(model.names) if getattr(model, "names", None) else None

        fx = CONFIG.optics.compute_fx(hw.w_cam)
        fy = CONFIG.optics.compute_fy(hw.h_cam)
        center_x, center_y = hw.w_cam // 2, hw.h_cam // 2
        jitter_px = float(os.environ.get("WEBOTS_BBOX_JITTER", "3.0"))

        def run_scenario(resolved: dict[str, float], prof: int, dist_m: float, sim_t: float) -> tuple[float, dict]:
            snap_motors_to_zero(
                robot=hw.robot,
                step_fn=hw.step,
                pan_motor=hw.pan_motor,
                tilt_motor=hw.tilt_motor,
                get_pos_deg_fn=hw.get_motor_positions_deg,
                restore_pan_vel=hw.max_pan_velocity,
                restore_tilt_vel=hw.max_tilt_velocity,
                before_reset_cb=lambda: _set_balloon_pose(trans_field, prof, dist_m, 0.0),
            )
            hw.set_neutral()
            hw.observation_queue.clear()
            hw.has_obs = False
            hw.last_obs_sim_t = 0.0
            hw.last_obs_pan_deg = 0.0
            hw.last_obs_tilt_deg = 0.0
            hw.last_obs_dist_cm = 0
            hw.last_obs_strength = 0

            fcs = FCSManager(control_mode="P", patrol_enabled=False)
            fcs.tracker.sigma_a = resolved["sigma_a"]
            fcs.tracker.r_var = resolved["r_var"]
            fcs.tracker.R = np.eye(2, dtype=float) * resolved["r_var"]
            fcs.tracker.velocity_deadband_low_px_s = resolved["deadband_low"]
            fcs.tracker.velocity_deadband_high_px_s = resolved["deadband_high"]
            fcs.ego_tau_s = resolved["ego_tau_s"]
            _reset_bytetrack(model)

            vel_errs, sign_mismatches, innovs = [], [], []
            est_vps, est_vts = [], []
            static_speeds = []
            t0 = hw.get_time()

            while True:
                cur_ep_t = hw.get_time() - t0
                if cur_ep_t >= sim_t:
                    break
                _set_balloon_pose(trans_field, prof, dist_m, cur_ep_t + hw.dt)
                if hw.step() == -1:
                    raise RuntimeError("Webots stopped unexpectedly during episode")

                ep_t = hw.get_time() - t0
                frame, curr_pan_deg, curr_tilt_deg, dist_cm, _ = hw.get_observation()
                if frame is None:
                    continue

                fcs.sync_turret_pose(curr_pan_deg, curr_tilt_deg)
                results = model.track(
                    frame,
                    imgsz=CONFIG.selector.yolo_imgsz,
                    conf=fcs.selector.min_conf,
                    persist=True,
                    tracker=CONFIG.selector.tracker_config,
                    verbose=False,
                )
                boxes = results[0].boxes if len(results) > 0 else []
                best_box = fcs.select_best_target(
                    boxes, center_x, center_y, dt=hw.dt, allowed_class_ids=allowed_class_ids
                )
                if best_box is not None and jitter_px > 0.0:
                    jx = jitter_px * (0.65 * math.sin(7.3 * ep_t) + 0.35 * math.sin(17.1 * ep_t))
                    jy = jitter_px * (0.60 * math.sin(9.7 * ep_t + 0.7) + 0.40 * math.sin(21.3 * ep_t))
                    b = list(best_box)
                    b[0] = min(max(0.0, float(hw.w_cam - 2)), max(0.0, b[0] + jx))
                    b[1] = min(max(0.0, float(hw.h_cam - 2)), max(0.0, b[1] + jy))
                    b[2] = min(float(hw.w_cam), max(b[0] + 2.0, b[2] + jx))
                    b[3] = min(float(hw.h_cam), max(b[1] + 2.0, b[3] + jy))
                    best_box = b

                pan_cmd, tilt_cmd = fcs.update(
                    best_box,
                    center_x,
                    center_y,
                    fx,
                    fy,
                    hw.dt,
                    is_firing=False,
                    dist_cm=dist_cm,
                    slew_factor=0.0,
                    fire_phase=None,
                )
                hw.apply_delta_commands(pan_cmd, tilt_cmd, is_firing=False)

                if best_box is not None and ep_t >= 0.45:
                    obs_t = max(0.0, float(hw.last_obs_sim_t) - t0)
                    true_vel = _balloon_world_vel_deg_s(prof, dist_m, obs_t)
                    est_vp = math.degrees(float(fcs.target_velocity[0]) / fx)
                    est_vt = math.degrees(-float(fcs.target_velocity[1]) / fy)
                    if fcs.tracker.measurement_status == "accepted":
                        innovs.append(float(fcs.tracker.last_residual))
                    if prof == 0:
                        if ep_t >= 1.00:
                            static_speeds.append(math.hypot(est_vp, est_vt))
                    elif true_vel is not None:
                        true_vp, true_vt = true_vel
                        vel_errs.append(math.hypot(est_vp - true_vp, est_vt - true_vt))
                        if abs(true_vp) > 3.0 and abs(est_vp) > 0.5:
                            sign_mismatches.append(1.0 if (est_vp * true_vp < 0.0) else 0.0)
                        if abs(true_vt) > 2.0 and abs(est_vt) > 0.5:
                            sign_mismatches.append(1.0 if (est_vt * true_vt < 0.0) else 0.0)
                    est_vps.append(est_vp)
                    est_vts.append(est_vt)

            if prof == 0:
                sp = np.asarray(static_speeds, dtype=float)
                leak = float(np.sqrt(np.mean(sp**2))) if sp.size else 0.0
                nonzero_pct = float(np.mean(sp > 0.05) * 100.0) if sp.size else 0.0
                return 0.0, {
                    "profile": prof,
                    "dist_m": dist_m,
                    "frames": int(sp.size),
                    "static_leak_deg_s": round(leak, 3),
                    "static_nonzero_pct": round(nonzero_pct, 2),
                }

            if len(vel_errs) < 15:
                raise ValueError(f"Insufficient velocity samples ({len(vel_errs)})")

            vel_rmse = float(np.sqrt(np.mean(np.square(vel_errs))))
            sign_mis_pct = float(np.mean(sign_mismatches) * 100.0) if sign_mismatches else 0.0
            innov_rmse = float(np.sqrt(np.mean(np.square(innovs)))) if innovs else 0.0
            vp_arr = np.asarray(est_vps, dtype=float)
            vt_arr = np.asarray(est_vts, dtype=float)
            jitter = (
                0.5 * (float(np.mean(np.abs(np.diff(vp_arr)))) + float(np.mean(np.abs(np.diff(vt_arr)))))
                if vp_arr.size >= 3
                else 0.0
            )
            cost = float(vel_rmse + 0.12 * sign_mis_pct + 0.08 * innov_rmse + 0.25 * jitter)
            return cost, {
                "profile": prof,
                "dist_m": dist_m,
                "frames": int(len(vel_errs)),
                "vel_rmse_deg_s": round(vel_rmse, 3),
                "sign_mismatch_pct": round(sign_mis_pct, 2),
                "pos_innov_rmse_px": round(innov_rmse, 3),
                "vel_jitter_deg_s": round(jitter, 3),
                "cost": round(cost, 3),
            }

        storage = make_rdb_storage(DB_PATH)
        existing_trials = len(optuna.load_study(study_name=STUDY_NAME, storage=storage).trials)
        sampler = optuna.samplers.TPESampler(
            seed=751 + port + 17 * existing_trials,
            n_startup_trials=n_startup,
            multivariate=True,
        )
        study = optuna.load_study(study_name=STUDY_NAME, storage=storage, sampler=sampler)

        def _suggest(trial: optuna.Trial) -> dict[str, float]:
            return {k: trial.suggest_float(k, *KALMAN_SPACE[k]) for k in KALMAN_SPACE}

        def _evaluate(params: dict[str, float]) -> tuple[float, dict]:
            t_tr0 = time.perf_counter()
            resolved = _resolve_params(params)
            scenario_costs = []
            scenario_metrics = {}
            failed = False
            for prof, dist_m, sim_t, weight in TUNING_SCENARIOS:
                try:
                    c, m = run_scenario(resolved, prof=prof, dist_m=dist_m, sim_t=sim_t)
                    scenario_costs.append(c * weight)
                    scenario_metrics[f"p{prof}_{int(dist_m * 100)}cm"] = m
                except Exception as exc:
                    scenario_costs = [1e6]
                    scenario_metrics = {"failure": str(exc), "prof": prof, "dist_m": dist_m}
                    failed = True
                    break

            if failed:
                robust_cost_9 = 1e6
                total_cost = 1e6
            else:
                robust_cost_9 = float(np.mean(scenario_costs) + 0.30 * np.max(scenario_costs))
                try:
                    p0_prof, p0_dist, p0_t = STATIC_GUARD_SCENARIO
                    _, p0_m = run_scenario(resolved, prof=p0_prof, dist_m=p0_dist, sim_t=p0_t)
                    scenario_metrics["p0_200cm"] = p0_m
                    static_pen = (
                        8.0 * float(p0_m["static_leak_deg_s"])
                        + 0.40 * float(p0_m["static_nonzero_pct"])
                    )
                    total_cost = float(robust_cost_9 + static_pen)
                except Exception as exc:
                    scenario_metrics["failure_p0"] = str(exc)
                    total_cost = 1e6

            attrs = {
                "metrics": scenario_metrics,
                "robust_cost_9": round(robust_cost_9, 4),
                "resolved_params": resolved,
                "wall_s": round(time.perf_counter() - t_tr0, 3),
                "worker_port": port,
            }
            return total_cost, attrs

        def _after_tell(st: optuna.Study) -> None:
            _write_checkpoint_from_study(st, total_trials, n_startup)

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
        cleanup_webots(hw.robot if hw is not None else None, proc)


def optimize_kalman_webots(
    n_trials: int | None = None,
    workers: int = 2,
    port: int = 1330,
    fresh: bool = False,
    presweep_path: Path | None = None,
) -> dict:
    if n_trials is None:
        n_trials = SPEC.default_webots_trials
    enqueued, presweep_meta = build_webots_enqueued_trials(
        "fcs_kalman",
        KALMAN_BASELINE,
        presweep_path=presweep_path,
    )
    n_startup = recommended_webots_startup_trials(len(KALMAN_SPACE), n_trials, n_enqueued=len(enqueued))

    print("=" * 85, flush=True)
    print(
        f"  WEBOTS KALICI PARALEL OPTUNA // MOD: KALMAN | "
        f"N={n_trials} (startup={n_startup}, dim={len(KALMAN_SPACE)}, workers={workers})",
        flush=True,
    )
    print(
        f"  Presweep Warm-Start: {presweep_meta['n_presweep_enqueued']} aday "
        f"(Kaynak: {presweep_meta['presweep_source'] or 'yok'})",
        flush=True,
    )
    print("=" * 85, flush=True)

    init_wal_study(
        db_path=DB_PATH,
        study_name=STUDY_NAME,
        enqueued_trials=enqueued,
        fresh=fresh,
        ckpt_path=OUT_PATH,
    )
    ports = [port + i for i in range(workers)]
    run_parallel_worker_pool(
        python_exe=sys.executable,
        worker_script=Path(__file__).resolve(),
        common_args=["--trials", str(n_trials), "--startup-trials", str(n_startup)],
        ports=ports,
        total_trials=n_trials,
        db_path=DB_PATH,
        study_name=STUDY_NAME,
        ckpt_path=OUT_PATH,
        progress_label="FCS-KALMAN",
    )

    study = optuna.load_study(study_name=STUDY_NAME, storage=make_rdb_storage(DB_PATH))
    summary = _write_checkpoint_from_study(study, n_trials, n_startup, presweep_meta=presweep_meta)
    print(
        f"\n[OK] FCS-KALMAN Tamamlandi ({summary['n_complete']} trial) | "
        f"Baseline={summary['baseline_cost']:.3f} -> Best={summary['best_cost']:.3f} "
        f"(Trial #{summary['best_trial']})",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Webots Optuna TPE optimization for CV Kalman Filter")
    parser.add_argument("--trials", type=int, default=SPEC.default_webots_trials)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--port", type=int, default=SPEC.default_port)
    parser.add_argument("--presweep-json", type=Path, default=None, help="Asama 1 Python presweep JSON yolu")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-trials", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--startup-trials", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        _run_persistent_worker(
            total_trials=args.trials,
            port=args.port,
            worker_trials=args.worker_trials,
            startup_trials=args.startup_trials,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    optimize_kalman_webots(
        n_trials=args.trials,
        workers=args.workers,
        port=args.port,
        fresh=args.fresh,
        presweep_path=args.presweep_json,
    )


if __name__ == "__main__":
    main()
