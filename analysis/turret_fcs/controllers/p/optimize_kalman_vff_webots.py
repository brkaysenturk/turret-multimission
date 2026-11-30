#!/usr/bin/env python3
"""
================================================================================
MODUL: WEBOTS COKLU MESAFE & PROFIL KALMAN VFF OPTUNA TPE OPTIMIZASYONU
================================================================================
Gercek Webots + YOLOv8n + ByteTrack + 30 ms ZOH servo lag + 1.61 deg backlash
altinda Kalman Velocity Feedforward (VFF) parametrelerini:
  - vff_gain
  - vff_deadband_low_deg_s
  - vff_deadband_span_deg_s (high = low + span)
  - vff_max_speed_deg_s
kalici Webots oturumlari ve paralel isci havuzu ile optimize eder.

Amac fonksiyonu:
  cost = robust_cost_9 + compute_static_guard_penalty(p0_200cm)
Boylece 9-senaryo coklu mesafe/profil maliyeti (DOB calismasiyla birebir ayni olcek)
korunurken oturmus statik pencerede (t >= 1.0 s) titreme/kilit kaybi cezalandirilir.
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

ROOT = Path(__file__).resolve().parents[4]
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
    TUNING_SCENARIOS,
    _reset_bytetrack,
    _score_det_arrays,
    _set_balloon_pose,
    compute_static_guard_penalty,
)

WORLD = ROOT / "webots" / "worlds" / "turret_fcs.wbt"
OUT_DIR = Path(__file__).resolve().parent
SPEC = get_study_spec("fcs_vff")
DB_PATH = SPEC.webots_db
OUT_PATH = SPEC.webots_json
STUDY_NAME = "fcs_webots_kalman_vff"

VFF_SPACE = SPEC.search_space

VFF_BASELINE = {
    "vff_gain": float(CONFIG.control.vff_gain),
    "vff_deadband_low_deg_s": float(CONFIG.control.vff_deadband_low_deg_s),
    "vff_deadband_span_deg_s": max(
        0.50, float(CONFIG.control.vff_deadband_high_deg_s - CONFIG.control.vff_deadband_low_deg_s)
    ),
    "vff_max_speed_deg_s": float(CONFIG.control.max_vff_speed_deg_s),
}

VFF_MID_ANCHOR = {
    "vff_gain": 0.65,
    "vff_deadband_low_deg_s": 2.00,
    "vff_deadband_span_deg_s": 2.00,
    "vff_max_speed_deg_s": 26.0,
}

STATIC_GUARD_SCENARIO = (0, 2.0, 3.5)


def _resolve_params(params: dict[str, float]) -> dict[str, float]:
    low = float(params["vff_deadband_low_deg_s"])
    span = float(params["vff_deadband_span_deg_s"])
    return {
        "vff_gain": float(params["vff_gain"]),
        "vff_deadband_low_deg_s": low,
        "vff_deadband_span_deg_s": span,
        "vff_deadband_high_deg_s": low + span,
        "vff_max_speed_deg_s": float(params["vff_max_speed_deg_s"]),
    }


def _write_checkpoint_from_study(
    study: optuna.Study,
    n_trials_target: int,
    n_startup: int,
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
        best_params = _resolve_params(VFF_BASELINE)
        best_metrics = {}
        accepted = False

    summary = {
        "mode": "KALMAN_VFF",
        "accepted": accepted,
        "n_trials_target": int(n_trials_target),
        "n_complete": len(records),
        "n_startup_trials": int(n_startup),
        "baseline_cost": baseline_cost,
        "baseline_robust_cost_9": baseline_robust_9,
        "best_cost": best_cost,
        "best_robust_cost_9": best_robust_9,
        "best_trial": best_trial,
        "baseline_params": _resolve_params(VFF_BASELINE),
        "best_params": best_params,
        "baseline_metrics": baseline_metrics,
        "best_metrics": best_metrics,
        "trials": records,
    }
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
        else recommended_startup_trials(len(VFF_SPACE), total_trials)
    )
    tmp_world_dir = Path(tempfile.gettempdir()) / "turret_webots_extern_worlds"
    world_copy = create_extern_world(
        orig_world=WORLD,
        worlds_dir=ROOT / "webots" / "worlds",
        out_path=tmp_world_dir / f"turret_fcs_{port}.wbt",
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
            fcs.vff.enabled = True
            fcs.vff.gain = resolved["vff_gain"]
            fcs.vff.deadband_low_deg_s = resolved["vff_deadband_low_deg_s"]
            fcs.vff.deadband_high_deg_s = resolved["vff_deadband_high_deg_s"]
            fcs.vff.max_speed_deg_s = resolved["vff_max_speed_deg_s"]
            _reset_bytetrack(model)

            det_t, det_ep, det_et, det_cp, det_ct, det_lk = [], [], [], [], [], []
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

                if best_box is not None:
                    det_t.append(ep_t)
                    det_ep.append(float(getattr(fcs, "last_pan_err_deg", 0.0)))
                    det_et.append(float(getattr(fcs, "last_tilt_err_deg", 0.0)))
                    det_cp.append(float(hw.cmd_pan_deg))
                    det_ct.append(float(hw.cmd_tilt_deg))
                    det_lk.append(1 if fcs.is_locked else 0)

            return _score_det_arrays(
                sim_t=np.array(det_t, dtype=float),
                err_p=np.array(det_ep, dtype=float),
                err_t=np.array(det_et, dtype=float),
                cmd_p=np.array(det_cp, dtype=float),
                cmd_t=np.array(det_ct, dtype=float),
                locked=np.array(det_lk, dtype=int),
                profile=prof,
                distance_m=dist_m,
                sim_time_sec=sim_t,
            )

        storage = make_rdb_storage(DB_PATH)
        existing_trials = len(optuna.load_study(study_name=STUDY_NAME, storage=storage).trials)
        sampler = optuna.samplers.TPESampler(
            seed=741 + port + 17 * existing_trials,
            n_startup_trials=n_startup,
            multivariate=True,
        )
        study = optuna.load_study(study_name=STUDY_NAME, storage=storage, sampler=sampler)

        def _suggest(trial: optuna.Trial) -> dict[str, float]:
            return {k: trial.suggest_float(k, *VFF_SPACE[k]) for k in VFF_SPACE}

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
                    static_flip_pen = compute_static_guard_penalty(p0_m)
                    total_cost = float(robust_cost_9 + static_flip_pen)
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


def optimize_kalman_vff(
    n_trials: int = 80,
    workers: int = 2,
    port: int = 1360,
    fresh: bool = False,
    presweep_path: Path | None = None,
) -> dict:
    enqueued, presweep_meta = build_webots_enqueued_trials(
        "fcs_vff",
        VFF_BASELINE,
        extra_anchors=[VFF_MID_ANCHOR],
        presweep_path=presweep_path,
    )
    n_startup = recommended_webots_startup_trials(len(VFF_SPACE), n_trials, n_enqueued=len(enqueued))

    print("=" * 85, flush=True)
    print(
        f"  WEBOTS KALICI PARALEL OPTUNA // MOD: KALMAN_VFF | "
        f"N={n_trials} (startup={n_startup}, dim={len(VFF_SPACE)}, workers={workers})",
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
        progress_label="FCS-KALMAN-VFF",
    )

    study = optuna.load_study(study_name=STUDY_NAME, storage=make_rdb_storage(DB_PATH))
    summary = _write_checkpoint_from_study(study, n_trials, n_startup)
    summary["presweep_meta"] = presweep_meta
    atomic_write_json(OUT_PATH, summary)
    print(
        f"\n[OK] FCS-KALMAN-VFF Tamamlandi ({summary['n_complete']} trial) | "
        f"Baseline={summary['baseline_cost']:.3f} -> Best={summary['best_cost']:.3f} "
        f"(Trial #{summary['best_trial']})",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Webots Optuna TPE optimization for Kalman VFF")
    parser.add_argument("--trials", type=int, default=80)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--port", type=int, default=1360)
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

    optimize_kalman_vff(
        n_trials=args.trials,
        workers=args.workers,
        port=args.port,
        fresh=args.fresh,
        presweep_path=args.presweep_json,
    )


if __name__ == "__main__":
    main()
