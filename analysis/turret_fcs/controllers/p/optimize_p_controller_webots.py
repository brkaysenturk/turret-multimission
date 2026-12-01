#!/usr/bin/env python3
"""
================================================================================
MODUL: WEBOTS COKLU MESAFE & COKLU PROFIL P / RL / DOB OPTUNA TPE OPTIMIZASYONU
================================================================================
3 farkli mesafede (1.5 m, 2.0 m, 3.0 m) ve tamamlayici profillerde
(8-Kose Giris, 7-Figure-8, 2-Standart Sinus, 3-Cevik Sinus + P0 Statik Koruma)
gercek Webots + YOLOv8n + ByteTrack + 30 ms ZOH servo lag + 1.61 deg backlash
altinda P, RL ve DOB parametrelerini kalici Webots oturumlari ve paralel isci
havuzu ile optimize eder:

    Robust Cost = Ortalama(Senaryo Maliyetleri) + 0.30 * En_Kotu_Senaryo_Maliyeti

Her tamamlanan trial anlik olarak SQLite (WAL) veritabanina ve atomik JSON
dosyasina kaydedilir; yarida kalan kosular --resume ile kaldigi yerden devam eder.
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

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "analysis" / "turret_fcs") not in sys.path:
    sys.path.insert(0, str(ROOT / "analysis" / "turret_fcs"))

from analysis.optuna_registry import build_webots_enqueued_trials, get_study_spec  # noqa: E402
from optuna_utils import recommended_startup_trials, recommended_webots_startup_trials  # noqa: E402
from turret_fcs.config import CONFIG  # noqa: E402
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

WORLD = ROOT / "webots" / "worlds" / "turret_fcs.wbt"
OUT_DIR = Path(__file__).resolve().parent

DEFAULT_TRIALS_BY_MODE = {
    "P": 160,
    "RL": 120,
}

# Arama senaryolari: (Profil ID, Mesafe metre, Sure saniye, Senaryo Agirligi)
# Not: Webots dunyasinda balon kure merkezi (fixed_y - 0.385), c270 kamerasi (y = +0.055) konumundadir.
# fixed_y = 1.5 m -> gercek kamera mesafesi 1.060 m (399x400 px, alan 159,609 <= max_area 400,000).
TUNING_SCENARIOS = [
    # 1.5 Metre (~1.06 m gercek kamera mesafesi: yakin mesafe, standart hiz)
    (8, 1.5, 7.0, 1.3),
    (7, 1.5, 6.0, 1.2),
    (2, 1.5, 5.0, 1.0),
    # 2.0 Metre (~1.56 m gercek kamera mesafesi: nominal mesafe + hizli cevik hedef)
    (8, 2.0, 7.0, 1.2),
    (7, 2.0, 6.0, 1.0),
    (3, 2.0, 6.0, 1.0),
    # 3.0 Metre (~2.56 m gercek kamera mesafesi: uzak mesafe + hizli cevik hedef)
    (8, 3.0, 7.0, 1.0),
    (7, 3.0, 5.0, 0.9),
    (3, 3.0, 6.0, 0.9),
]
STATIC_GUARD_SCENARIO = (0, 2.0, 3.5)

P_BASELINE = {
    "kp_pan": CONFIG.control.kp_pan,
    "kp_tilt": CONFIG.control.kp_tilt,
    "in_flight_damping": CONFIG.control.in_flight_damping,
    "deadband_pan_deg": CONFIG.control.deadband_pan_deg,
    "deadband_tilt_deg": CONFIG.control.deadband_tilt_deg,
    "cmd_accel_pan_deg_s2": CONFIG.control.cmd_accel_pan_deg_s2,
    "cmd_accel_tilt_deg_s2": CONFIG.control.cmd_accel_tilt_deg_s2,
    "alpha_filter": CONFIG.control.alpha_filter,
}

P_SPACE = get_study_spec("fcs_p").search_space

RL_BASELINE = {
    "rl_in_flight_damping": CONFIG.rl.in_flight_damping,
    "reversal_damping": CONFIG.rl.reversal_damping,
    "taper_pan_deg": CONFIG.rl.taper_pan_deg,
    "taper_tilt_deg": CONFIG.rl.taper_tilt_deg,
    "rl_deadband_pan_deg": CONFIG.rl.deadband_pan_deg,
    "rl_deadband_tilt_deg": CONFIG.rl.deadband_tilt_deg,
}

RL_SPACE = get_study_spec("fcs_rl").search_space

# Balon hareket profilleri (webots/controllers/balloon_mover/balloon_mover.py SSOT)
BALLOON_PROFILES = {
    0: {"name": "STATIK", "kind": "static", "ax": 0.00, "az": 0.00, "wx": 1.0, "wz": 1.0},
    1: {"name": "YAVAS SINUS", "kind": "sine", "ax": 0.20, "az": 0.06, "wx": 0.50, "wz": 0.60},
    2: {"name": "STANDART SINUS", "kind": "sine", "ax": 0.38, "az": 0.10, "wx": 0.60, "wz": 0.70},
    3: {"name": "CEVIK SINUS", "kind": "sine", "ax": 0.55, "az": 0.16, "wx": 0.75, "wz": 0.90},
    4: {"name": "STEP / HOLD", "kind": "step", "ax": 0.45, "az": 0.10, "wx": 0.35, "wz": 0.35},
    5: {"name": "ZIGZAG", "kind": "zigzag", "ax": 0.45, "az": 0.08, "wx": 0.55, "wz": 0.55},
    6: {"name": "TILT-ONLY", "kind": "tilt", "ax": 0.00, "az": 0.20, "wx": 1.0, "wz": 0.70},
    7: {"name": "FIGURE-8", "kind": "figure8", "ax": 0.40, "az": 0.14, "wx": 0.60, "wz": 1.20},
    8: {"name": "KOSE GIRIS / ILK KILIT", "kind": "corner_entry", "ax": 0.60, "az": 0.20, "wx": 0.05, "wz": 0.02},
}
CORNER_SEQUENCE = ((1.0, 1.0), (-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0))
BALLOON_START_X = 0.0
BALLOON_FIXED_Z = 0.9
BALLOON_TREMOR_M = 0.005
BALLOON_OFFSET_X = -0.033
BALLOON_OFFSET_Y = -0.385
BALLOON_OFFSET_Z = 0.255
TURRET_CAM_Y_M = 0.055
TURRET_CAM_Z_M = 0.9817


def _triangle(phase: float) -> float:
    phase = phase % 1.0
    if phase < 0.5:
        return -1.0 + 4.0 * phase
    return 3.0 - 4.0 * phase


def _balloon_target_offsets(profile_id: int, t: float, fixed_y: float) -> tuple[float | None, float | None]:
    p = BALLOON_PROFILES[profile_id]
    kind = p["kind"]
    eff_dist = max(0.30, fixed_y - 0.385)
    ref_dist = 2.0 - 0.385
    dist_scale = eff_dist / ref_dist if fixed_y > 0 else 1.0
    ax, az, wx, wz = p["ax"] * dist_scale, p["az"] * dist_scale, p["wx"], p["wz"]
    if kind == "static":
        return 0.0, 0.0
    if kind == "sine":
        return ax * math.sin(wx * t), az * math.sin(wz * t)
    if kind == "step":
        period = 8.0
        phase = (t % period) / period
        if phase < 0.45:
            x = ax
        elif phase < 0.50:
            x = ax * (1.0 - (phase - 0.45) / 0.05 * 2.0)
        elif phase < 0.95:
            x = -ax
        else:
            x = -ax * (1.0 - (phase - 0.95) / 0.05 * 2.0)
        return x, az * math.sin(wz * t)
    if kind == "zigzag":
        return ax * _triangle(wx * t / (2.0 * math.pi)), az * math.sin(wz * t)
    if kind == "tilt":
        return 0.0, az * math.sin(wz * t)
    if kind == "figure8":
        return ax * math.sin(wx * t), az * math.sin(2.0 * wx * t)
    if kind == "corner_entry":
        cycle_s = 5.0
        idx = int(t // cycle_s) % len(CORNER_SEQUENCE)
        local_t = t % cycle_s
        sx, sz = CORNER_SEQUENCE[idx]
        if local_t < 3.40:
            return sx * (ax - wx * local_t), sz * (az - wz * local_t)
        if local_t < 4.40:
            ratio = 1.0 - (local_t - 3.40) / 1.00
            end_x = sx * (ax - wx * 3.40)
            end_z = sz * (az - wz * 3.40)
            return end_x * ratio, end_z * ratio
        return None, None
    return 0.0, 0.0


def _set_balloon_pose(trans_field, profile_id: int, fixed_y: float, episode_t: float) -> None:
    dx, dz = _balloon_target_offsets(profile_id, episode_t, fixed_y)
    if dx is None or dz is None:
        trans_field.setSFVec3f([0.0, 0.0, -20.0])
        return
    if BALLOON_PROFILES[profile_id]["kind"] != "static":
        dx += BALLOON_TREMOR_M * math.sin(5.3 * episode_t)
        dz += BALLOON_TREMOR_M * math.sin(7.7 * episode_t + 0.4)
    trans_field.setSFVec3f([BALLOON_START_X + dx, fixed_y, BALLOON_FIXED_Z + dz])


def _sign_flip_rate(arr: np.ndarray, thresh: float = 0.05) -> float:
    """Fiziksel motor esigi (STM32 0.10 deg yarim adimi = 0.05 deg) ustundeki gercek yon degisimi (%)."""
    moves = arr[np.abs(arr) >= thresh]
    if moves.size < 3:
        return 0.0
    return float(np.mean(np.sign(moves[1:]) != np.sign(moves[:-1])) * 100.0)


def _expected_visible_duration_s(profile: int, sim_time_sec: float) -> float:
    """Profil 8'in 0.60 s gizli fazini hesaba katarak beklenen gorunur hedef suresini dondurur."""
    total_s = max(0.0, float(sim_time_sec))
    if profile != 8:
        return total_s
    full_cycles = int(total_s // 5.0)
    rem = total_s - full_cycles * 5.0
    return full_cycles * 4.40 + min(4.40, rem)


def _score_det_arrays(
    sim_t: np.ndarray,
    err_p: np.ndarray,
    err_t: np.ndarray,
    cmd_p: np.ndarray,
    cmd_t: np.ndarray,
    locked: np.ndarray,
    profile: int,
    distance_m: float,
    sim_time_sec: float | None = None,
) -> tuple[float, dict]:
    if len(sim_t) < 25:
        raise ValueError(f"Insufficient detected frames ({len(sim_t)})")

    err_tot = np.hypot(err_p, err_t)
    step_p = np.diff(cmd_p, prepend=cmd_p[0])
    step_t = np.diff(cmd_t, prepend=cmd_t[0])

    coverage_pct = 100.0
    coverage_pen = 0.0
    if sim_time_sec is not None and profile in (2, 3, 7, 8):
        visible_s = _expected_visible_duration_s(profile, sim_time_sec)
        expected_frames = max(1.0, visible_s / 0.032 - 4.0)
        coverage = min(1.0, float(len(sim_t)) / expected_frames)
        coverage_pct = coverage * 100.0
        coverage_pen = 120.0 * max(0.0, 0.85 - coverage)

    settle_metrics: dict[str, float] = {}
    if profile == 8:
        local_t = np.mod(sim_t, 5.0)
        # Ilk 5 kare (~0.16 s) gozlem kuyrugundaki eski/sifir pencere artiklarini disla
        active_mask = (local_t >= 0.16) & (local_t <= 3.40)
        if np.sum(active_mask) < 3:
            active_mask = np.ones_like(sim_t, dtype=bool)
        settle_mask = (local_t >= 1.00) & (local_t <= 3.40)
        if np.sum(settle_mask) < 3:
            settle_mask = active_mask

        overshoots = []
        n_windows = max(1, int(np.max(sim_t) // 5.0) + 1)
        for w_idx in range(n_windows):
            w_start = w_idx * 5.0 + 0.16
            w_end = w_idx * 5.0 + 3.40
            w_mask = (sim_t >= w_start) & (sim_t < w_end)
            if np.sum(w_mask) < 5 or float(sim_t[w_mask][-1] - sim_t[w_mask][0]) < 0.60:
                continue
            w_err_p = err_p[w_mask]
            init_err = float(np.median(w_err_p[: min(3, len(w_err_p))]))
            init_sign = float(np.sign(init_err)) if abs(init_err) > 2.0 else 0.0
            if init_sign != 0.0:
                opp_excursion = np.maximum(0.0, -init_sign * w_err_p - 0.70)
                overshoots.append(float(np.max(opp_excursion)))

        max_overshoot_deg = float(np.max(overshoots)) if overshoots else 0.0
        tail_rms_deg = float(np.sqrt(np.mean(err_tot[settle_mask] ** 2)))
        overall_rms_deg = float(np.sqrt(np.mean(err_tot[active_mask] ** 2)))
        lock_pct = float(np.mean(locked[settle_mask]) * 100.0)
        flip_pct = 0.5 * (_sign_flip_rate(step_p[settle_mask]) + _sign_flip_rate(step_t[settle_mask]))
        settling_jerk_deg = float(
            0.5 * (np.mean(np.abs(np.diff(step_p[settle_mask]))) + np.mean(np.abs(np.diff(step_t[settle_mask]))))
        ) if np.sum(settle_mask) >= 2 else 0.0

        cost = (
            10.0 * tail_rms_deg
            + 3.0 * overall_rms_deg
            + 20.0 * max_overshoot_deg
            + 1.8 * flip_pct
            + 25.0 * settling_jerk_deg
            + coverage_pen
            - 1.20 * lock_pct
        )
    else:
        tail_rms_deg = float(np.sqrt(np.mean(err_tot ** 2)))
        max_overshoot_deg = 0.0
        lock_pct = float(np.mean(locked) * 100.0)
        flip_pct = 0.5 * (_sign_flip_rate(step_p) + _sign_flip_rate(step_t))
        settling_jerk_deg = float(0.5 * (np.mean(np.abs(np.diff(step_p))) + np.mean(np.abs(np.diff(step_t)))))

        cost = (
            18.0 * tail_rms_deg
            + 1.5 * flip_pct
            + 20.0 * settling_jerk_deg
            + coverage_pen
            - 1.50 * lock_pct
        )
        if profile == 0:
            p0_settle_mask = sim_t >= 1.00
            if np.sum(p0_settle_mask) < 5:
                p0_settle_mask = np.ones_like(sim_t, dtype=bool)
            s_rms = float(np.sqrt(np.mean(err_tot[p0_settle_mask] ** 2)))
            s_lock = float(np.mean(locked[p0_settle_mask]) * 100.0)
            s_flip = 0.5 * (_sign_flip_rate(step_p[p0_settle_mask]) + _sign_flip_rate(step_t[p0_settle_mask]))
            s_jerk = (
                float(
                    0.5
                    * (
                        np.mean(np.abs(np.diff(step_p[p0_settle_mask])))
                        + np.mean(np.abs(np.diff(step_t[p0_settle_mask])))
                    )
                )
                if np.sum(p0_settle_mask) >= 2
                else 0.0
            )
            settle_metrics = {
                "settle_rms_deg": round(s_rms, 3),
                "settle_lock_pct": round(s_lock, 2),
                "settle_flip_pct": round(s_flip, 2),
                "settle_jerk_deg": round(s_jerk, 4),
            }

    metrics = {
        "profile": profile,
        "dist_m": distance_m,
        "frames": int(len(sim_t)),
        "coverage_pct": round(coverage_pct, 2),
        "rms_deg": round(tail_rms_deg, 3),
        "overshoot_deg": round(max_overshoot_deg, 3),
        "lock_pct": round(lock_pct, 2),
        "flip_pct": round(flip_pct, 2),
        "jerk_deg": round(settling_jerk_deg, 4),
        "cost": round(float(cost), 3),
        **settle_metrics,
    }
    return float(cost), metrics


def compute_static_guard_penalty(p0_m: dict) -> float:
    """
    P0 statik koruma cezasi:
    Webots dunyasinda balon kameraya gore +6.3 deg yuksekte basladigi icin
    t < 1.0 s kismi basamak tirmanisidir; 1-2 kucuk oturma duzeltmesine izin
    verilir. t >= 1.0 s oturmus pencerede ise sifir osilasyon ve tam kilit istenir.
    """
    settle_flip = float(p0_m.get("settle_flip_pct", p0_m.get("flip_pct", 0.0)))
    settle_rms = float(p0_m.get("settle_rms_deg", p0_m.get("rms_deg", 0.0)))
    settle_lock = float(p0_m.get("settle_lock_pct", p0_m.get("lock_pct", 100.0)))
    full_flip = float(p0_m.get("flip_pct", 0.0))
    return float(
        25.0 * settle_flip
        + 12.0 * max(0.0, settle_rms - 0.65)
        + 1.5 * max(0.0, 95.0 - settle_lock)
        + 10.0 * max(0.0, full_flip - 3.0)
    )


def score_profile_trace(csv_path: Path, profile: int, distance_m: float = 2.0) -> tuple[float, dict]:
    """Her profilin ve mesafenin dinamigine gore maliyet ve metriklerini hesaplar."""
    if not csv_path.exists():
        raise ValueError(f"Telemetry file missing: {csv_path}")

    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    det_rows = [r for r in rows if int(float(r.get("target_detected") or 0)) == 1]
    if len(det_rows) < 25:
        raise ValueError(f"Insufficient detected frames ({len(det_rows)})")

    return _score_det_arrays(
        sim_t=np.array([float(r["sim_time_sec"]) for r in det_rows], dtype=float),
        err_p=np.array([float(r["angular_err_pan"]) for r in det_rows], dtype=float),
        err_t=np.array([float(r["angular_err_tilt"]) for r in det_rows], dtype=float),
        cmd_p=np.array([float(r["cmd_pan_deg"]) for r in det_rows], dtype=float),
        cmd_t=np.array([float(r["cmd_tilt_deg"]) for r in det_rows], dtype=float),
        locked=np.array([int(float(r["is_locked"])) for r in det_rows], dtype=int),
        profile=profile,
        distance_m=distance_m,
    )


def run_single_sim(
    mode: str,
    params: dict[str, float],
    label: str,
    profile: int,
    distance_m: float,
    sim_time_sec: float,
    port: int,
) -> tuple[float, dict]:
    """Tek bir profil ve mesafe icin Webots simulasyonunu calistirir (legacy cold-start helper)."""
    tmp_dir = Path(tempfile.gettempdir()) / "turret_webots_multiprof"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    d_tag = f"{int(distance_m * 100)}cm"
    tuning_file = tmp_dir / f"tune_{mode}_{label}_p{profile}_{d_tag}.json"
    payload = dict(params)
    payload["label"] = label
    tuning_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_out = tmp_dir / f"tlm_{mode}_{label}_p{profile}_{d_tag}.csv"
    if csv_out.exists():
        csv_out.unlink()

    env = os.environ.copy()
    webots_bin = str(Path(WEBOTS_EXE).parent)
    env["PATH"] = f"{webots_bin}{os.pathsep}{env.get('PATH', '')}"
    env.update(
        PYTHONUTF8="1",
        WEBOTS_CONTROL_MODE=mode,
        WEBOTS_BALLOON_PROFILE=str(profile),
        WEBOTS_BALLOON_DISTANCE=str(distance_m),
        WEBOTS_TUNING_JSON=str(tuning_file),
        WEBOTS_TELEMETRY_PATH=str(csv_out),
        WEBOTS_HEADLESS="1",
        WEBOTS_MAX_SIM_TIME=str(sim_time_sec),
        WEBOTS_IGNORE_PROFILE_LIMITS="1",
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
            str(WORLD),
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        proc.wait(timeout=max(50.0, sim_time_sec * 6.0))
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(1.0)

    return score_profile_trace(csv_out, profile=profile, distance_m=distance_m)


def evaluate_multi_scenario(
    mode: str,
    params: dict[str, float],
    label: str,
    port: int = 1295,
) -> tuple[float, dict]:
    """Tum profillerde ve mesafelerde calistirip agirlikli ortalama + en kotu senaryo maliyetini doner."""
    scenario_costs = []
    scenario_metrics = {}

    for prof, dist_m, sim_t, weight in TUNING_SCENARIOS:
        try:
            c, m = run_single_sim(
                mode, params, label, profile=prof, distance_m=dist_m, sim_time_sec=sim_t, port=port
            )
            scenario_costs.append(c * weight)
            scenario_metrics[f"p{prof}_{int(dist_m * 100)}cm"] = m
        except Exception as exc:
            return 1e6, {"failure": str(exc), "prof": prof, "dist_m": dist_m}

    robust_cost = float(np.mean(scenario_costs) + 0.30 * np.max(scenario_costs))
    return robust_cost, scenario_metrics


def _mode_specs(mode: str):
    ctrl_mode = "P" if mode == "P" else "RL"
    baseline = dict(P_BASELINE if mode == "P" else RL_BASELINE)
    space = P_SPACE if mode == "P" else RL_SPACE
    return ctrl_mode, baseline, space


def _pack_params(mode: str, params: dict[str, float]) -> dict[str, float]:
    return dict(params)


def _study_paths(mode: str) -> tuple[Path, Path, str]:
    tag = mode.lower()
    db_path = OUT_DIR / f"p_webots_optuna_{tag}.db"
    out_path = OUT_DIR / f"p_webots_optuna_{tag}_results.json"
    study_name = f"fcs_webots_{tag}"
    return db_path, out_path, study_name


def _write_checkpoint_from_study(
    study: optuna.Study,
    mode: str,
    n_trials_target: int,
    n_startup: int,
    baseline: dict[str, float],
    out_path: Path,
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
        best_params = dict(best_rec["params"])
        best_metrics = best_rec["metrics"]
        accepted = best_cost < baseline_cost
    else:
        baseline_cost = None
        baseline_robust_9 = None
        baseline_metrics = {}
        best_cost = None
        best_robust_9 = None
        best_trial = None
        best_params = dict(baseline)
        best_metrics = {}
        accepted = False

    summary = {
        "mode": mode,
        "accepted": accepted,
        "n_trials_target": int(n_trials_target),
        "n_complete": len(records),
        "n_startup_trials": int(n_startup),
        "baseline_cost": baseline_cost,
        "baseline_robust_cost_9": baseline_robust_9,
        "best_cost": best_cost,
        "best_robust_cost_9": best_robust_9,
        "best_trial": best_trial,
        "baseline_params": baseline,
        "best_params": best_params,
        "baseline_metrics": baseline_metrics,
        "best_metrics": best_metrics,
        "trials": records,
    }
    atomic_write_json(out_path, summary)
    return summary


def _reset_bytetrack(model) -> None:
    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        trackers = getattr(predictor, "trackers", None)
        if trackers:
            for trk in trackers:
                if hasattr(trk, "reset"):
                    trk.reset()
        if hasattr(predictor, "trackers"):
            delattr(predictor, "trackers")


def _run_persistent_worker(
    mode: str,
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
    from webots_tuning import DEFAULTS as TUNING_DEFAULTS, LIMITS as TUNING_LIMITS, apply_tuning  # noqa: E402

    ctrl_mode, baseline, space = _mode_specs(mode)
    n_startup = (
        int(startup_trials)
        if startup_trials is not None
        else recommended_startup_trials(len(space), total_trials)
    )
    db_path, out_path, study_name = _study_paths(mode)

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

        def run_scenario(packed_params: dict[str, float], prof: int, dist_m: float, sim_t: float) -> tuple[float, dict]:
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

            fcs = FCSManager(control_mode=ctrl_mode, patrol_enabled=False)
            tuning = dict(TUNING_DEFAULTS)
            for k, v in packed_params.items():
                if k in TUNING_LIMITS:
                    lo, hi = TUNING_LIMITS[k]
                    tuning[k] = max(lo, min(hi, float(v)))
                else:
                    tuning[k] = float(v)
            apply_tuning(fcs, tuning)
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

        storage = make_rdb_storage(db_path)
        existing_trials = len(optuna.load_study(study_name=study_name, storage=storage).trials)
        sampler = optuna.samplers.TPESampler(
            seed=731 + port + 17 * existing_trials,
            n_startup_trials=n_startup,
            multivariate=True,
        )
        study = optuna.load_study(study_name=study_name, storage=storage, sampler=sampler)

        def _suggest(trial: optuna.Trial) -> dict[str, float]:
            return {k: trial.suggest_float(k, *space[k]) for k in space}

        def _evaluate(params: dict[str, float]) -> tuple[float, dict]:
            t_tr0 = time.perf_counter()
            packed = _pack_params(mode, params)
            scenario_costs = []
            scenario_metrics = {}
            failed = False
            for prof, dist_m, sim_t, weight in TUNING_SCENARIOS:
                try:
                    c, m = run_scenario(packed, prof=prof, dist_m=dist_m, sim_t=sim_t)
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
                    _, p0_m = run_scenario(packed, prof=p0_prof, dist_m=p0_dist, sim_t=p0_t)
                    scenario_metrics["p0_200cm"] = p0_m
                    static_pen = compute_static_guard_penalty(p0_m)
                    total_cost = float(robust_cost_9 + static_pen)
                except Exception as exc:
                    scenario_metrics["failure_p0"] = str(exc)
                    total_cost = 1e6

            attrs = {
                "metrics": scenario_metrics,
                "robust_cost_9": round(robust_cost_9, 4),
                "wall_s": round(time.perf_counter() - t_tr0, 3),
                "worker_port": port,
            }
            return total_cost, attrs

        def _after_tell(st: optuna.Study) -> None:
            _write_checkpoint_from_study(st, mode, total_trials, n_startup, baseline, out_path)

        run_locked_ask_tell_optimize(
            study=study,
            lock_path=db_path.with_suffix(".lock"),
            n_trials=worker_trials,
            suggest_fn=_suggest,
            eval_fn=_evaluate,
            after_tell_fn=_after_tell,
        )
        print(f"[Worker {port}] Finished {worker_trials} trials.", flush=True)
    finally:
        cleanup_webots(hw.robot if hw is not None else None, proc)


def optimize_multi_profile(
    mode: str = "P",
    n_trials: int | None = None,
    workers: int = 3,
    port: int = 1320,
    fresh: bool = False,
    presweep_path: Path | None = None,
) -> dict:
    if n_trials is None:
        n_trials = DEFAULT_TRIALS_BY_MODE[mode]
    _, baseline, space = _mode_specs(mode)
    study_key = "fcs_p" if mode == "P" else "fcs_rl"
    enqueued, presweep_meta = build_webots_enqueued_trials(
        study_key,
        baseline,
        presweep_path=presweep_path,
    )
    n_startup = recommended_webots_startup_trials(len(space), n_trials, n_enqueued=len(enqueued))

    db_path, out_path, study_name = _study_paths(mode)
    print("=" * 85, flush=True)
    print(
        f"  WEBOTS KALICI PARALEL OPTUNA // MOD: {mode} | "
        f"N={n_trials} (startup={n_startup}, dim={len(space)}, workers={workers})",
        flush=True,
    )
    print(
        f"  Presweep Warm-Start: {presweep_meta['n_presweep_enqueued']} aday "
        f"(Kaynak: {presweep_meta['presweep_source'] or 'yok'})",
        flush=True,
    )
    print("=" * 85, flush=True)

    study, _ = init_wal_study(
        db_path=db_path,
        study_name=study_name,
        enqueued_trials=enqueued,
        fresh=fresh,
        ckpt_path=out_path,
    )
    ports = [port + i for i in range(workers)]
    run_parallel_worker_pool(
        python_exe=sys.executable,
        worker_script=Path(__file__).resolve(),
        common_args=[
            "--mode", mode,
            "--trials", str(n_trials),
            "--startup-trials", str(n_startup),
        ],
        ports=ports,
        total_trials=n_trials,
        db_path=db_path,
        study_name=study_name,
        ckpt_path=out_path,
        progress_label=f"FCS-{mode}",
    )

    study = optuna.load_study(study_name=study_name, storage=make_rdb_storage(db_path))
    summary = _write_checkpoint_from_study(study, mode, n_trials, n_startup, baseline, out_path)
    summary["presweep_meta"] = presweep_meta
    atomic_write_json(out_path, summary)
    print(
        f"\n[OK] FCS-{mode} Tamamlandi ({summary['n_complete']} trial) | "
        f"Baseline={summary['baseline_cost']:.3f} -> Best={summary['best_cost']:.3f} (Trial #{summary['best_trial']})",
        flush=True,
    )

    if summary["accepted"]:
        tuning_target = ROOT / "webots" / "tuning_params.json"
        try:
            curr_tune = json.loads(tuning_target.read_text(encoding="utf-8")) if tuning_target.exists() else {}
        except Exception:
            curr_tune = {}
        effective_best = dict(summary["best_params"])
        curr_tune.update(effective_best)
        curr_tune["label"] = f"webots_optuna_{mode.lower()}"
        atomic_write_json(tuning_target, curr_tune)
        print(f"[GUNCELLEME] webots/tuning_params.json guncellendi ({mode}).", flush=True)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["P", "RL", "BOTH"], default="P")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--port", type=int, default=1320)
    parser.add_argument("--presweep-json", type=Path, default=None, help="Asama 1 Python presweep JSON yolu")
    parser.add_argument("--fresh", action="store_true", help="Mevcut SQLite veritabanini sifirlayip bastan basla")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-trials", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--startup-trials", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        if args.mode not in ("P", "RL"):
            raise ValueError("--worker tek mod (P veya RL) gerektirir")
        total = args.trials if args.trials is not None else DEFAULT_TRIALS_BY_MODE[args.mode]
        _run_persistent_worker(
            mode=args.mode,
            total_trials=total,
            port=args.port,
            worker_trials=args.worker_trials,
            startup_trials=args.startup_trials,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    if args.mode == "BOTH":
        modes = ("P", "RL")
    else:
        modes = (args.mode,)

    for idx, m in enumerate(modes):
        optimize_multi_profile(
            mode=m,
            n_trials=args.trials,
            workers=args.workers,
            port=args.port + idx * 10,
            fresh=args.fresh,
            presweep_path=args.presweep_json,
        )


if __name__ == "__main__":
    main()
