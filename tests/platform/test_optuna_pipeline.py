"""SSOT 2-asamali Optuna boru hatti (Python on taramasi -> Webots Optuna) testleri."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

from analysis.optuna_registry import (
    STUDY_ORDER,
    STUDY_SPECS,
    build_webots_enqueued_trials,
    get_study_spec,
    load_presweep_candidates,
    normalize_params,
    save_presweep_result,
)
from turret_fcs.config import CONFIG


def _active_baseline_for(key: str) -> dict[str, float]:
    if key == "fcs_p":
        return {
            "kp_pan": CONFIG.control.kp_pan,
            "kp_tilt": CONFIG.control.kp_tilt,
            "in_flight_damping": CONFIG.control.in_flight_damping,
            "deadband_pan_deg": CONFIG.control.deadband_pan_deg,
            "deadband_tilt_deg": CONFIG.control.deadband_tilt_deg,
            "cmd_accel_pan_deg_s2": CONFIG.control.cmd_accel_pan_deg_s2,
            "cmd_accel_tilt_deg_s2": CONFIG.control.cmd_accel_tilt_deg_s2,
            "alpha_filter": CONFIG.control.alpha_filter,
        }
    if key == "fcs_rl":
        return {
            "rl_deadband_pan_deg": CONFIG.rl.deadband_pan_deg,
            "rl_deadband_tilt_deg": CONFIG.rl.deadband_tilt_deg,
            "taper_pan_deg": CONFIG.rl.taper_pan_deg,
            "taper_tilt_deg": CONFIG.rl.taper_tilt_deg,
            "reversal_damping": CONFIG.rl.reversal_damping,
            "rl_in_flight_damping": CONFIG.rl.in_flight_damping,
        }
    if key == "fcs_kalman":
        return {
            "sigma_a": CONFIG.kalman.sigma_a,
            "r_var": CONFIG.kalman.r_var,
            "deadband_low": CONFIG.kalman.velocity_deadband_low_px_s,
            "deadband_span": CONFIG.kalman.velocity_deadband_high_px_s - CONFIG.kalman.velocity_deadband_low_px_s,
            "ego_tau_s": CONFIG.control.ego_tau_s,
        }
    if key == "fcs_vff":
        return {
            "vff_gain": CONFIG.control.vff_gain,
            "vff_deadband_low_deg_s": CONFIG.control.vff_deadband_low_deg_s,
            "vff_deadband_span_deg_s": CONFIG.control.vff_deadband_high_deg_s - CONFIG.control.vff_deadband_low_deg_s,
            "vff_max_speed_deg_s": CONFIG.control.max_vff_speed_deg_s,
        }
    if key == "basket_cup":
        raw = json.loads((ROOT / "turret_basket" / "rl" / "models" / "cup_tracker_params.json").read_text(encoding="utf-8"))
        return {k: float(raw[k]) for k in STUDY_SPECS[key].search_space}
    if key == "dart_tracker":
        raw = json.loads((ROOT / "turret_dart" / "rl" / "models" / "dart_tracker_params.json").read_text(encoding="utf-8"))
        return {k: float(raw[k]) for k in STUDY_SPECS[key].search_space}
    raise AssertionError(f"Unhandled study key: {key}")


def test_registry_specs_and_legacy_cleanup():
    assert STUDY_ORDER == ("fcs_p", "fcs_rl", "fcs_kalman", "fcs_vff", "basket_cup", "dart_tracker")
    assert not (ROOT / "analysis" / "turret_fcs" / "comparison" / "optimize_webots_corner_lock.py").exists()
    assert not (ROOT / "analysis" / "run_all_webots_optuna.py").exists()
    assert not (ROOT / "analysis" / "turret_fcs" / "comparison" / "webots_multiprofile_p_results.json").exists()
    assert not (ROOT / "analysis" / "turret_fcs" / "comparison" / "webots_multiprofile_rl_results.json").exists()

    for key in STUDY_ORDER:
        spec = get_study_spec(key)
        assert spec.presweep_script.exists(), f"Missing presweep script for {key}: {spec.presweep_script}"
        assert spec.webots_script.exists(), f"Missing webots script for {key}: {spec.webots_script}"
        assert len(spec.search_space) >= 4
        for pname, (lo, hi) in spec.search_space.items():
            assert lo < hi, f"Invalid bounds for {key}.{pname}: {(lo, hi)}"


def test_active_baselines_within_canonical_search_space():
    for key in STUDY_ORDER:
        spec = get_study_spec(key)
        baseline = _active_baseline_for(key)
        for k, (lo, hi) in spec.search_space.items():
            assert lo <= baseline[k] <= hi, f"{key}.{k}={baseline[k]} outside [{lo}, {hi}]"


def test_presweep_roundtrip_and_legacy_aliases(tmp_path: Path):
    for key in STUDY_ORDER:
        spec = get_study_spec(key)
        baseline = _active_baseline_for(key)
        shifted = {k: (lo + 0.8 * (hi - lo)) for k, (lo, hi) in spec.search_space.items()}
        second = {k: (lo + 0.2 * (hi - lo)) for k, (lo, hi) in spec.search_space.items()}

        out_file = tmp_path / f"{key}_presweep.json"
        save_presweep_result(
            key,
            n_trials=10,
            best_trial_number=7,
            baseline_cost=100.0,
            best_cost=50.0,
            baseline_params=baseline,
            best_params=shifted,
            top_k_params=[shifted, second, shifted],
            out_path=out_file,
        )
        cands, src = load_presweep_candidates(key, max_candidates=3, presweep_path=out_file)
        assert src == out_file
        assert len(cands) == 2

        enqueued, meta = build_webots_enqueued_trials(key, baseline, presweep_path=out_file)
        assert enqueued[0] == pytest.approx(baseline)
        assert enqueued[1] == pytest.approx(shifted)
        assert meta["n_presweep_enqueued"] == 2

    # Legacy alias mapping for fcs_rl
    rl_legacy = {
        "deadband_pan_deg": 0.40,
        "deadband_tilt_deg": 0.35,
        "taper_pan_deg": 0.50,
        "taper_tilt_deg": 0.55,
        "reversal_damping": 0.80,
        "in_flight_damping": 0.25,
    }
    norm_rl = normalize_params(rl_legacy, STUDY_SPECS["fcs_rl"].search_space, STUDY_SPECS["fcs_rl"].param_aliases)
    assert norm_rl is not None
    assert norm_rl["rl_deadband_pan_deg"] == pytest.approx(0.40)
    assert norm_rl["rl_in_flight_damping"] == pytest.approx(0.25)

    # Legacy span derivation for fcs_kalman
    kalman_legacy = {
        "sigma_a": 400.0,
        "r_var": 50.0,
        "deadband_low": 25.0,
        "deadband_high": 55.0,
        "ego_tau_s": 0.035,
    }
    norm_kf = normalize_params(kalman_legacy, STUDY_SPECS["fcs_kalman"].search_space)
    assert norm_kf is not None
    assert norm_kf["deadband_span"] == pytest.approx(30.0)


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize(
    "study_key",
    ["fcs_p", "fcs_rl", "fcs_kalman", "fcs_vff", "basket_cup", "dart_tracker"],
)
def test_stage1_presweep_smoke_isolated(study_key: str, tmp_path: Path):
    spec = get_study_spec(study_key)
    cup_prod = ROOT / "turret_basket" / "rl" / "models" / "cup_tracker_params.json"
    dart_prod = ROOT / "turret_dart" / "rl" / "models" / "dart_tracker_params.json"
    cup_before = cup_prod.read_bytes()
    dart_before = dart_prod.read_bytes()

    out_json = tmp_path / f"{study_key}_smoke.json"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    res = subprocess.run(
        [sys.executable, "-B", str(spec.presweep_script), "--trials", "2", "--out", str(out_json)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"{study_key} failed:\n{res.stdout}\n{res.stderr}"
    assert out_json.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["stage"] == "python_presweep"
    assert payload["study_key"] == study_key
    assert set(payload["best_params"].keys()) == set(spec.search_space.keys())
    assert len(payload["top_k_params"]) >= 1

    # Verify production tracker files were NOT overwritten
    assert cup_prod.read_bytes() == cup_before
    assert dart_prod.read_bytes() == dart_before


@pytest.mark.integration
def test_master_pipeline_dry_run():
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    res = subprocess.run(
        [sys.executable, "-B", str(ROOT / "analysis" / "run_optuna_pipeline.py"), "--dry-run"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    for key in STUDY_ORDER:
        assert key in res.stdout


def test_webots_optuna_geometry_scoring_and_startup_fixes(monkeypatch: pytest.MonkeyPatch):
    import numpy as np

    opt_paths = [
        str(ROOT / "analysis" / "turret_fcs"),
        str(ROOT / "analysis" / "turret_fcs" / "controllers" / "p"),
        str(ROOT / "analysis" / "turret_fcs" / "kalman"),
    ]
    for p in opt_paths:
        monkeypatch.syspath_prepend(p)

    import optimize_kalman_webots as kf_webots
    import optimize_p_controller_webots as p_webots
    from optuna_utils import recommended_startup_trials, recommended_webots_startup_trials

    # 1. No broken 1.0 m scenario; P3 present at 2.0/3.0 m; p8_300cm duration == 7.0 s
    min_dist_m = min(d for _, d, _, _ in p_webots.TUNING_SCENARIOS)
    assert min_dist_m >= 1.5
    assert (3, 2.0, 6.0, 1.0) in p_webots.TUNING_SCENARIOS
    assert (3, 3.0, 6.0, 0.9) in p_webots.TUNING_SCENARIOS
    assert (8, 3.0, 7.0, 1.0) in p_webots.TUNING_SCENARIOS
    cam_dist_m = min_dist_m + p_webots.BALLOON_OFFSET_Y - p_webots.TURRET_CAM_Y_M
    fx = CONFIG.optics.compute_fx(CONFIG.optics.default_width)
    fy = CONFIG.optics.compute_fy(CONFIG.optics.default_height)
    proj_area = (2.0 * fx * (0.15 / cam_dist_m)) * (2.0 * fy * (0.15 / cam_dist_m))
    assert proj_area < CONFIG.selector.max_area

    # 1b. P0_200cm post-settle static guard allows a 1-frame settle correction before t=1.0 s
    #     while strictly penalizing sustained post-settle oscillation (t >= 1.0 s).
    p0_t = np.arange(0.0, 3.5, 0.032)
    p0_ep = np.where(p0_t < 1.0, 1.5 * np.maximum(0.0, 1.0 - p0_t), 0.1)
    p0_et = np.where(p0_t < 1.0, 6.3 * np.maximum(0.0, 1.0 - p0_t), 0.1)
    p0_lk = np.where(p0_t < 1.0, 0, 1)
    p0_cp = np.where(p0_t < 0.8, 1.0 * np.minimum(p0_t / 0.032, 25), 25.0)
    # Single settling reversal at k=10 (t < 1.0 s), zero moves after t >= 1.0 s
    p0_cp[10:12] += np.array([0.2, -0.2])
    p0_ct = np.where(p0_t < 0.8, 0.25 * np.minimum(p0_t / 0.032, 25), 6.25)
    _, p0_clean = p_webots._score_det_arrays(
        p0_t, p0_ep, p0_et, p0_cp, p0_ct, p0_lk, profile=0, distance_m=2.0, sim_time_sec=3.5
    )
    assert p0_clean["settle_flip_pct"] == 0.0
    assert p0_clean["settle_lock_pct"] == 100.0
    assert p_webots.compute_static_guard_penalty(p0_clean) == pytest.approx(0.0)

    p0_cp_osc = p0_cp.copy()
    mask_settle = p0_t >= 1.0
    p0_cp_osc[mask_settle] += 0.3 * np.where(np.arange(np.sum(mask_settle)) % 2 == 0, 1.0, -1.0)
    _, p0_osc = p_webots._score_det_arrays(
        p0_t, p0_ep, p0_et, p0_cp_osc, p0_ct, p0_lk, profile=0, distance_m=2.0, sim_time_sec=3.5
    )
    assert p0_osc["settle_flip_pct"] > 5.0
    assert p_webots.compute_static_guard_penalty(p0_osc) > 50.0

    # 2. _score_det_arrays on Profile 8 has no 14-vs-15 settle frame cliff and ignores stale t < 5.16 s
    t_base = np.concatenate([np.arange(0.16, 1.45, 0.032), np.arange(5.00, 5.20, 0.032)])
    ep_base = np.where(t_base < 5.0, 1.0, 15.0)
    et_base = np.zeros_like(t_base)
    cp_base = np.zeros_like(t_base)
    ct_base = np.zeros_like(t_base)
    lk_base = np.ones_like(t_base, dtype=int)

    _, m14 = p_webots._score_det_arrays(t_base, ep_base, et_base, cp_base, ct_base, lk_base, profile=8, distance_m=2.0)
    t_15 = np.insert(t_base, 40, 1.448)
    ep_15 = np.insert(ep_base, 40, 1.0)
    et_15 = np.zeros_like(t_15)
    cp_15 = np.zeros_like(t_15)
    ct_15 = np.zeros_like(t_15)
    lk_15 = np.ones_like(t_15, dtype=int)
    _, m15 = p_webots._score_det_arrays(t_15, ep_15, et_15, cp_15, ct_15, lk_15, profile=8, distance_m=2.0)

    assert abs(m14["rms_deg"] - m15["rms_deg"]) < 0.05
    assert m14["overshoot_deg"] == 0.0
    assert m15["overshoot_deg"] == 0.0

    # 3. _balloon_world_az_el uses true camera-relative distance (dist_m - 0.440 = 1.560 m, not raw 2.0 m)
    cam_rel_dist_m = 2.0 + p_webots.BALLOON_OFFSET_Y - p_webots.TURRET_CAM_Y_M
    assert cam_rel_dist_m == pytest.approx(1.560, abs=1e-3)
    az_el = kf_webots._balloon_world_az_el(2, 2.0, 0.5)
    assert az_el is not None
    assert az_el[0] == pytest.approx(2.9964, abs=1e-3)
    assert az_el[1] == pytest.approx(7.4083, abs=1e-3)
    assert abs(az_el[0]) > 2.80  # hatali gy=2.0 m degeri (~2.338 deg) uzerinde olmali

    # 4. Warm-start startup budget is substantially lower than cold-start budget
    assert recommended_webots_startup_trials(8, 160, n_enqueued=7) < recommended_startup_trials(8, 160)
    assert recommended_webots_startup_trials(6, 120, n_enqueued=7) < recommended_startup_trials(6, 120)


def test_unified_policy_and_static_tracker_scoring():
    """Basket ve Dart ayri 0-wrapper politikalari (cup/dart_tracker_policy.npz), FCS ise v2-1 kullanir."""
    import hashlib
    import numpy as np
    from analysis.static_tracker_scoring import score_static_tracker_arrays
    from turret_core.models import DEFAULT_TRACKER_POLICY_PATH
    from turret_basket.rl_tracker import DEFAULT_CUP_TRACKER_POLICY_PATH, RLTracker as BasketTracker
    from turret_dart.rl_tracker import DEFAULT_DART_TRACKER_POLICY_PATH, RLTracker as DartTracker
    from turret_fcs.rl_controller import RLController

    canonical_bytes = DEFAULT_TRACKER_POLICY_PATH.read_bytes()
    assert hashlib.sha256(canonical_bytes).hexdigest().startswith("f4e285a64a28e82f")
    assert RLController(auto_load=False).model_path == DEFAULT_TRACKER_POLICY_PATH

    basket_tr = BasketTracker()
    dart_tr = DartTracker()
    assert basket_tr.zero_wrapper is True
    assert dart_tr.zero_wrapper is True
    assert Path(basket_tr.rl.model_path) == DEFAULT_CUP_TRACKER_POLICY_PATH
    assert Path(dart_tr.rl.model_path) == DEFAULT_DART_TRACKER_POLICY_PATH
    assert DEFAULT_CUP_TRACKER_POLICY_PATH.exists()
    assert DEFAULT_DART_TRACKER_POLICY_PATH.exists()
    assert dart_tr.has_standalone_fire is True
    assert not (ROOT / "turret_fcs" / "rl" / "models" / "rl_v2-1_policy.npz").exists()

    # Legacy wrapper parametreleri acikca verildiginde geriye donuk uyumluluk korunmali
    basket_legacy = BasketTracker(
        params_path=str(ROOT / "turret_basket" / "rl" / "models" / "cup_tracker_params.json")
    )
    dart_legacy = DartTracker(
        params_path=str(ROOT / "turret_dart" / "rl" / "models" / "dart_tracker_params.json")
    )
    assert basket_legacy.zero_wrapper is False
    assert dart_legacy.zero_wrapper is False
    assert Path(basket_legacy.rl.model_path) == DEFAULT_TRACKER_POLICY_PATH
    assert Path(dart_legacy.rl.model_path) == DEFAULT_TRACKER_POLICY_PATH

    assert STUDY_SPECS["basket_cup"].search_space == STUDY_SPECS["dart_tracker"].search_space

    # Last-unlocked settling time test: [0, 1, 1, 0, 1, 1, ...] must settle at index 4 (t = 0.4), not index 1
    sim_t = np.arange(0, 20, dtype=float) * 0.1
    err_pan = np.zeros_like(sim_t)
    err_tilt = np.zeros_like(sim_t)
    is_locked = np.ones(20, dtype=int)
    is_locked[0] = 0
    is_locked[3] = 0
    cmd_smooth = np.linspace(0.0, 1.0, 20)
    cmd_zeros = np.zeros(20)
    c_smooth, m_smooth = score_static_tracker_arrays(
        sim_t, err_pan, err_tilt, is_locked, cmd_smooth, cmd_zeros
    )
    assert m_smooth["settling_time"] == pytest.approx(0.4, abs=1e-6)

    # Smooth trajectory must beat high-jerk jitter trajectory and overshoot trajectory
    cmd_jerky = cmd_smooth + np.where(np.arange(20) % 2 == 0, 0.2, -0.2)
    c_jerky, m_jerky = score_static_tracker_arrays(
        sim_t, err_pan, err_tilt, is_locked, cmd_jerky, cmd_zeros
    )
    assert m_jerky["cmd_jerk"] > m_smooth["cmd_jerk"]
    assert c_jerky > c_smooth

    err_over = np.concatenate([[5.0, 2.0, -1.5, -0.5], np.zeros(16)])
    c_over, m_over = score_static_tracker_arrays(
        sim_t, err_over, err_tilt, is_locked, cmd_smooth, cmd_zeros
    )
    assert m_over["overshoot_deg"] == pytest.approx(1.5, abs=1e-6)
    assert c_over > c_smooth


def test_webots_optuna_runtime_and_telemetry_analysis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """webots_optuna_runtime kilit/atomik JSON/WAL/motor-snap ve consolidate_telemetry_logs analizini dogrular."""
    import sys
    import types
    import optuna

    monkeypatch.syspath_prepend(str(ROOT / "analysis" / "turret_fcs"))
    import webots_optuna_runtime as wrt

    # 1. create_extern_world varlik yollarini ve <extern>/<none> denetleyicilerini donusturmeli
    wbt_in = tmp_path / "world.wbt"
    wbt_in.write_text(
        'EXTERNPROTO "protos/Cup.proto"\ncontroller "webots_turret_fcs"\ncontroller "balloon_mover"\n',
        encoding="utf-8",
    )
    wbt_out = tmp_path / "out" / "extern.wbt"
    wrt.create_extern_world(
        orig_world=wbt_in,
        worlds_dir=tmp_path / "worlds",
        out_path=wbt_out,
        asset_folders=("protos",),
        extern_controller="webots_turret_fcs",
        none_controllers=("balloon_mover",),
    )
    txt = wbt_out.read_text(encoding="utf-8")
    assert 'controller "<extern>"' in txt
    assert 'controller "<none>"' in txt
    assert f'"{(tmp_path / "worlds").as_posix()}/protos/' in txt

    # 2. atomic_write_json + CrossProcessFileLock (acma, zaman asimi, bayat kilit temizligi)
    jpath = tmp_path / "nested" / "ckpt.json"
    wrt.atomic_write_json(jpath, {"best": 1.25})
    assert json.loads(jpath.read_text(encoding="utf-8")) == {"best": 1.25}

    lock_path = tmp_path / "study.lock"
    with wrt.CrossProcessFileLock(lock_path, timeout_s=0.2):
        assert lock_path.is_file()
        with pytest.raises(TimeoutError):
            with wrt.CrossProcessFileLock(lock_path, timeout_s=0.05):
                pass
    assert not lock_path.exists()

    # Bayat kilit (mtime gecmiste) temizlenip yeni kilit alinabilmeli
    lock_path.write_text("999999\n", encoding="utf-8")
    os.utime(lock_path, (0, 0))
    with wrt.CrossProcessFileLock(lock_path, timeout_s=0.5):
        assert lock_path.is_file()

    # 3. init_wal_study, count_complete_trials ve run_locked_ask_tell_optimize
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db_path = tmp_path / "test_study.db"
    study, _ = wrt.init_wal_study(db_path, "unit_study", enqueued_trials=[{"x": 0.5}], fresh=True)
    assert len(study.trials) == 1
    assert wrt.count_complete_trials(db_path, "unit_study") == 0

    callbacks = []
    wrt.run_locked_ask_tell_optimize(
        study=study,
        lock_path=tmp_path / "opt.lock",
        n_trials=2,
        suggest_fn=lambda tr: {"x": tr.suggest_float("x", 0.0, 2.0)},
        eval_fn=lambda p: ((p["x"] - 1.0) ** 2, {"tag": "ok"}),
        after_tell_fn=lambda s: callbacks.append(len(s.trials)),
    )
    assert wrt.count_complete_trials(db_path, "unit_study") == 2
    assert len(callbacks) == 2

    # 4. snap_motors_to_zero motor hizlarini geri yuklemeli ve simulationResetPhysics cagirmali
    reset_calls = []

    class _M:
        def __init__(self):
            self.vel = None
            self.pos = None

        def setVelocity(self, v):
            self.vel = v

        def setPosition(self, p):
            self.pos = p

    pm, tm = _M(), _M()
    cb_calls = []
    pos_out = wrt.snap_motors_to_zero(
        robot=types.SimpleNamespace(simulationResetPhysics=lambda: reset_calls.append(True)),
        step_fn=lambda: 0,
        pan_motor=pm,
        tilt_motor=tm,
        get_pos_deg_fn=lambda: (0.0, 0.0),
        restore_pan_vel=1.5,
        restore_tilt_vel=0.9,
        before_reset_cb=lambda: cb_calls.append(True),
    )
    assert pos_out == (0.0, 0.0)
    assert len(reset_calls) == 1 and len(cb_calls) == 2
    assert pm.vel == 1.5 and tm.vel == 0.9

    # 5. consolidate_telemetry_logs.analyze_single_log gercek TelemetryLogger CSV ciktisini cozmeli
    from turret_fcs.fcs_manager import FCSManager
    from turret_fcs.telemetry import TelemetryLogger

    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.rcParams = {}
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)
    from analysis.turret_fcs.logs.consolidate_telemetry_logs import analyze_single_log

    fcs = FCSManager(control_mode="P")
    tlog = TelemetryLogger(output_dir=str(tmp_path / "fcs_logs"), filename_prefix="consolidate")
    for k in range(5):
        fcs.lock_mgr.is_locked = k >= 2
        tlog.log_frame(
            dt=0.033,
            fps=30,
            target_detected=True,
            best_box=[635, 355, 645, 365],
            fcs=fcs,
            pan_cmd=0.1,
            tilt_cmd=0.05,
            dist_cm=200,
            strength=1000,
            fcs_state=0,
            frame_id=k + 1,
        )
    tlog.close()

    kpi = analyze_single_log(str(tlog.csv_path))
    assert kpi is not None
    assert kpi["samples"] == 5
    assert kpi["detected_count"] == 5
    assert kpi["locked_count"] == 3
    assert kpi["max_lock_streak_frames"] == 3
