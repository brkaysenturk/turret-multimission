#!/usr/bin/env python3
"""
================================================================================
MODUL: OPTUNA CALISMALARI ICIN SSOT KAYIT DEFTERI VE 2-ASAMALI AKTARIM YARDIMCILARI
================================================================================
`STUDY_ORDER` icindeki her calisma ayni 2-asamali is akisini izler:
  1. Asama 1 (Python Presweep): Hizli Python Optuna TPE kanonik `search_space`
     uzayini tarar ve uretim yapilandirmalarini veya takipci JSON dosyalarini
     degistirmeden izole `*_python_presweep.json` ciktisi yazar.
  2. Asama 2 (Webots Optuna): Aktif taban adayini (Trial #0) ve Asama 1 on
     taramasindan secilen en iyi adaylari (Trial #1..K) sicak baslangic
     (warm-start) olarak yukler; tam kanonik arama uzayini korur.
================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STUDY_ORDER: tuple[str, ...] = (
    "fcs_p",
    "fcs_rl",
    "fcs_kalman",
    "fcs_vff",
    "basket_cup",
    "dart_tracker",
)


@dataclass(frozen=True)
class StudySpec:
    """Canonical specification for a 2-stage (Python presweep -> Webots) Optuna study."""

    key: str
    label: str
    search_space: dict[str, tuple[float, float]]
    param_aliases: dict[str, str]
    presweep_script: Path
    presweep_json: Path
    legacy_presweep_json: Path | None
    webots_script: Path
    webots_extra_args: tuple[str, ...]
    webots_db: Path
    webots_json: Path
    default_presweep_trials: int
    default_webots_trials: int
    default_port: int


STUDY_SPECS: dict[str, StudySpec] = {
    "fcs_p": StudySpec(
        key="fcs_p",
        label="FCS P Controller (8D)",
        search_space={
            "kp_pan": (0.13, 0.32),
            "kp_tilt": (0.08, 0.24),
            "in_flight_damping": (0.00, 0.90),
            "deadband_pan_deg": (0.25, 0.85),
            "deadband_tilt_deg": (0.25, 0.85),
            "cmd_accel_pan_deg_s2": (250.0, 750.0),
            "cmd_accel_tilt_deg_s2": (140.0, 450.0),
            "alpha_filter": (0.65, 0.98),
        },
        param_aliases={},
        presweep_script=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "optimize_p_controller.py",
        presweep_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "fcs_p_python_presweep.json",
        legacy_presweep_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "p_optuna_results.json",
        webots_script=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "optimize_p_controller_webots.py",
        webots_extra_args=("--mode", "P"),
        webots_db=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_p.db",
        webots_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_p_results.json",
        default_presweep_trials=240,
        default_webots_trials=160,
        default_port=1320,
    ),
    "fcs_rl": StudySpec(
        key="fcs_rl",
        label="FCS RL Wrapper (6D)",
        search_space={
            "rl_deadband_pan_deg": (0.00, 0.95),
            "rl_deadband_tilt_deg": (0.00, 0.95),
            "taper_pan_deg": (0.00, 1.80),
            "taper_tilt_deg": (0.00, 1.80),
            "reversal_damping": (0.25, 1.00),
            "rl_in_flight_damping": (0.00, 0.70),
        },
        param_aliases={
            "deadband_pan_deg": "rl_deadband_pan_deg",
            "deadband_tilt_deg": "rl_deadband_tilt_deg",
            "in_flight_damping": "rl_in_flight_damping",
        },
        presweep_script=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "rl" / "optimize_rl_wrapper.py",
        presweep_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "rl" / "fcs_rl_python_presweep.json",
        legacy_presweep_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "rl" / "best_rl_wrapper_params.json",
        webots_script=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "optimize_p_controller_webots.py",
        webots_extra_args=("--mode", "RL"),
        webots_db=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_rl.db",
        webots_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_rl_results.json",
        default_presweep_trials=200,
        default_webots_trials=120,
        default_port=1325,
    ),
    "fcs_kalman": StudySpec(
        key="fcs_kalman",
        label="FCS CV Kalman Filter (5D)",
        search_space={
            "sigma_a": (150.0, 600.0),
            "r_var": (4.0, 100.0),
            "deadband_low": (15.0, 45.0),
            "deadband_span": (10.0, 50.0),
            "ego_tau_s": (0.030, 0.075),
        },
        param_aliases={},
        presweep_script=PROJECT_ROOT / "analysis" / "turret_fcs" / "kalman" / "optimize_kalman.py",
        presweep_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "kalman" / "fcs_kalman_python_presweep.json",
        legacy_presweep_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "kalman" / "best_kalman_params.json",
        webots_script=PROJECT_ROOT / "analysis" / "turret_fcs" / "kalman" / "optimize_kalman_webots.py",
        webots_extra_args=(),
        webots_db=PROJECT_ROOT / "analysis" / "turret_fcs" / "kalman" / "kalman_webots_optuna.db",
        webots_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "kalman" / "kalman_webots_optuna_results.json",
        default_presweep_trials=160,
        default_webots_trials=100,
        default_port=1330,
    ),
    "fcs_vff": StudySpec(
        key="fcs_vff",
        label="FCS Kalman VFF (4D)",
        search_space={
            "vff_gain": (0.15, 1.00),
            "vff_deadband_low_deg_s": (0.50, 5.50),
            "vff_deadband_span_deg_s": (0.50, 6.00),
            "vff_max_speed_deg_s": (8.0, 35.0),
        },
        param_aliases={},
        presweep_script=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "optimize_kalman_vff.py",
        presweep_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "fcs_vff_python_presweep.json",
        legacy_presweep_json=None,
        webots_script=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "optimize_kalman_vff_webots.py",
        webots_extra_args=(),
        webots_db=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_vff.db",
        webots_json=PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_vff_results.json",
        default_presweep_trials=150,
        default_webots_trials=80,
        default_port=1335,
    ),
    "basket_cup": StudySpec(
        key="basket_cup",
        label="Basket Cup Tracker (8D)",
        search_space={
            "deadband_pan_deg": (0.04, 0.35),
            "deadband_tilt_deg": (0.04, 0.35),
            "taper_pan_deg": (0.0, 3.50),
            "taper_tilt_deg": (0.0, 3.00),
            "in_flight_damping": (0.0, 1.75),
            "reversal_damping": (0.20, 1.00),
            "cmd_accel_pan_deg_s2": (80.0, 420.0),
            "cmd_accel_tilt_deg_s2": (60.0, 240.0),
        },
        param_aliases={},
        presweep_script=PROJECT_ROOT / "turret_basket" / "rl" / "optimize_cup_tracker.py",
        presweep_json=PROJECT_ROOT / "analysis" / "turret_basket" / "basket_cup_python_presweep.json",
        legacy_presweep_json=None,
        webots_script=PROJECT_ROOT / "turret_basket" / "rl" / "optimize_cup_tracker_webots.py",
        webots_extra_args=(),
        webots_db=PROJECT_ROOT / "analysis" / "turret_basket" / "webots_cup_tracker.db",
        webots_json=PROJECT_ROOT / "analysis" / "turret_basket" / "webots_cup_tracker_trials.json",
        default_presweep_trials=240,
        default_webots_trials=160,
        default_port=1340,
    ),
    "dart_tracker": StudySpec(
        key="dart_tracker",
        label="Dart Bullseye Tracker (8D)",
        search_space={
            "deadband_pan_deg": (0.04, 0.35),
            "deadband_tilt_deg": (0.04, 0.35),
            "taper_pan_deg": (0.0, 3.50),
            "taper_tilt_deg": (0.0, 3.00),
            "in_flight_damping": (0.0, 1.75),
            "reversal_damping": (0.20, 1.00),
            "cmd_accel_pan_deg_s2": (80.0, 420.0),
            "cmd_accel_tilt_deg_s2": (60.0, 240.0),
        },
        param_aliases={},
        presweep_script=PROJECT_ROOT / "turret_dart" / "rl" / "optimize_dart_tracker.py",
        presweep_json=PROJECT_ROOT / "analysis" / "turret_dart" / "dart_tracker_python_presweep.json",
        legacy_presweep_json=None,
        webots_script=PROJECT_ROOT / "turret_dart" / "rl" / "optimize_dart_tracker_webots.py",
        webots_extra_args=(),
        webots_db=PROJECT_ROOT / "analysis" / "turret_dart" / "webots_dart_tracker.db",
        webots_json=PROJECT_ROOT / "analysis" / "turret_dart" / "webots_dart_tracker_trials.json",
        default_presweep_trials=240,
        default_webots_trials=160,
        default_port=1345,
    ),
}


def get_study_spec(key: str) -> StudySpec:
    """Returns canonical StudySpec for `key`, raising KeyError with valid options if unknown."""
    if key not in STUDY_SPECS:
        raise KeyError(f"Unknown Optuna study '{key}'. Valid keys: {', '.join(STUDY_ORDER)}")
    return STUDY_SPECS[key]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp.{os.getpid()}.{threading.get_ident()}{path.suffix}")
    text = json.dumps(payload, indent=2)
    tmp_path.write_text(text, encoding="utf-8")
    for attempt in range(12):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    path.write_text(text, encoding="utf-8")
    if tmp_path.exists():
        tmp_path.unlink(missing_ok=True)


def normalize_params(
    raw: dict[str, Any],
    space: dict[str, tuple[float, float]],
    aliases: dict[str, str] | None = None,
) -> dict[str, float] | None:
    """Normalizes a parameter dictionary onto `space` (applying aliases, span derivations, and bounds)."""
    if not isinstance(raw, dict):
        return None
    mapped: dict[str, Any] = dict(raw)
    if aliases:
        for legacy_k, canonical_k in aliases.items():
            if canonical_k not in mapped and legacy_k in mapped:
                mapped[canonical_k] = mapped[legacy_k]

    if "deadband_span" in space and "deadband_span" not in mapped:
        if "deadband_high" in mapped and "deadband_low" in mapped:
            try:
                mapped["deadband_span"] = float(mapped["deadband_high"]) - float(mapped["deadband_low"])
            except (TypeError, ValueError):
                return None

    if "vff_deadband_span_deg_s" in space and "vff_deadband_span_deg_s" not in mapped:
        if "vff_deadband_high_deg_s" in mapped and "vff_deadband_low_deg_s" in mapped:
            try:
                mapped["vff_deadband_span_deg_s"] = (
                    float(mapped["vff_deadband_high_deg_s"]) - float(mapped["vff_deadband_low_deg_s"])
                )
            except (TypeError, ValueError):
                return None

    out: dict[str, float] = {}
    for k, (lo, hi) in space.items():
        if k not in mapped:
            return None
        try:
            val = float(mapped[k])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        out[k] = float(np.clip(val, lo, hi))
    return out


def is_distinct_candidate(
    cand: dict[str, float],
    existing_list: list[dict[str, float]],
    space: dict[str, tuple[float, float]],
    min_norm_dist: float = 0.02,
) -> bool:
    """Checks whether `cand` is at least `min_norm_dist` (normalized L-inf) away from all existing entries."""
    for prev in existing_list:
        max_diff = 0.0
        for k, (lo, hi) in space.items():
            span = max(1e-9, float(hi) - float(lo))
            diff = abs(float(cand[k]) - float(prev[k])) / span
            if diff > max_diff:
                max_diff = diff
        if max_diff < min_norm_dist:
            return False
    return True


def extract_top_k_distinct(
    study: Any,
    space: dict[str, tuple[float, float]],
    k: int = 6,
    min_norm_dist: float = 0.18,
) -> list[dict[str, float]]:
    """Extracts up to `k` best, diverse complete trials from an Optuna study across distinct regions."""
    complete = [
        t for t in study.get_trials(deepcopy=False)
        if getattr(t.state, "name", "") == "COMPLETE" and t.value is not None
    ]
    complete.sort(key=lambda t: float(t.value))
    target_k = max(1, int(k))
    selected: list[dict[str, float]] = []
    thresholds = (
        float(min_norm_dist),
        max(0.08, 0.6 * float(min_norm_dist)),
        0.04,
        0.015,
    )
    for thresh in thresholds:
        for t in complete:
            normed = normalize_params(dict(t.params), space)
            if normed is None:
                continue
            if not selected or is_distinct_candidate(normed, selected, space, min_norm_dist=thresh):
                selected.append(normed)
                if len(selected) >= target_k:
                    return selected
    return selected


def save_presweep_result(
    study_key: str,
    *,
    n_trials: int,
    best_trial_number: int,
    baseline_cost: float,
    best_cost: float,
    baseline_params: dict[str, Any],
    best_params: dict[str, Any],
    top_k_params: list[dict[str, Any]] | None = None,
    metrics_comparison: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> Path:
    """Writes a standardized Stage-1 Python presweep JSON artifact."""
    spec = get_study_spec(study_key)
    target_path = Path(out_path) if out_path is not None else spec.presweep_json

    norm_base = normalize_params(baseline_params, spec.search_space, spec.param_aliases)
    norm_best = normalize_params(best_params, spec.search_space, spec.param_aliases)
    norm_top: list[dict[str, float]] = []
    if norm_best is not None:
        norm_top.append(norm_best)
    for cand in top_k_params or []:
        nc = normalize_params(cand, spec.search_space, spec.param_aliases)
        if nc is not None and is_distinct_candidate(nc, norm_top, spec.search_space, min_norm_dist=0.02):
            norm_top.append(nc)

    payload: dict[str, Any] = {
        "schema_version": "2.0",
        "stage": "python_presweep",
        "study_key": spec.key,
        "label": spec.label,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "search_space": {k: [float(lo), float(hi)] for k, (lo, hi) in spec.search_space.items()},
        "n_trials": int(n_trials),
        "best_trial_number": int(best_trial_number),
        "baseline_cost": float(baseline_cost),
        "best_cost": float(best_cost),
        "accepted": bool(float(best_cost) < float(baseline_cost)),
        "baseline_params": norm_base if norm_base is not None else dict(baseline_params),
        "best_params": norm_best if norm_best is not None else dict(best_params),
        "top_k_params": norm_top,
    }
    if metrics_comparison is not None:
        payload["metrics_comparison"] = metrics_comparison
    if extra:
        payload["extra"] = extra

    _atomic_write_json(target_path, payload)
    return target_path


def load_presweep_candidates(
    study_key: str,
    max_candidates: int = 6,
    presweep_path: Path | str | None = None,
) -> tuple[list[dict[str, float]], Path | None]:
    """Loads up to `max_candidates` normalized warm-start parameter dicts from Stage-1 JSON."""
    spec = get_study_spec(study_key)
    candidates_paths: list[Path] = []
    if presweep_path is not None:
        candidates_paths.append(Path(presweep_path))
    else:
        candidates_paths.append(spec.presweep_json)
        if spec.legacy_presweep_json is not None:
            candidates_paths.append(spec.legacy_presweep_json)

    for path in candidates_paths:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue

        raw_list: list[dict[str, Any]] = []
        if isinstance(data.get("best_params"), dict):
            raw_list.append(data["best_params"])
        if isinstance(data.get("top_k_params"), list):
            for item in data["top_k_params"]:
                if isinstance(item, dict):
                    raw_list.append(item)

        out: list[dict[str, float]] = []
        for raw in raw_list:
            normed = normalize_params(raw, spec.search_space, spec.param_aliases)
            if normed is None:
                continue
            if not out or is_distinct_candidate(normed, out, spec.search_space, min_norm_dist=0.04):
                out.append(normed)
                if len(out) >= max(1, int(max_candidates)):
                    break
        if out:
            return out, path
    return [], None


def build_webots_enqueued_trials(
    study_key: str,
    active_baseline: dict[str, Any],
    extra_anchors: list[dict[str, Any]] | None = None,
    max_presweep: int = 6,
    presweep_path: Path | str | None = None,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Builds the Webots enqueue list: Trial #0 = active baseline, Trial #1..K = Stage-1 presweep, then anchors."""
    spec = get_study_spec(study_key)
    norm_base = normalize_params(active_baseline, spec.search_space, spec.param_aliases)
    if norm_base is None:
        raise ValueError(f"Active baseline for '{study_key}' is missing canonical keys or has non-finite values.")

    enqueued: list[dict[str, float]] = [norm_base]
    presweep_cands, source_path = load_presweep_candidates(
        study_key,
        max_candidates=max_presweep,
        presweep_path=presweep_path,
    )
    n_presweep_added = 0
    for cand in presweep_cands:
        if is_distinct_candidate(cand, enqueued, spec.search_space, min_norm_dist=0.03):
            enqueued.append(cand)
            n_presweep_added += 1

    for anchor in extra_anchors or []:
        norm_anchor = normalize_params(anchor, spec.search_space, spec.param_aliases)
        if norm_anchor is not None and is_distinct_candidate(norm_anchor, enqueued, spec.search_space, min_norm_dist=0.03):
            enqueued.append(norm_anchor)

    meta = {
        "presweep_source": str(source_path) if source_path is not None else None,
        "n_presweep_candidates": len(presweep_cands),
        "n_presweep_enqueued": n_presweep_added,
        "total_enqueued": len(enqueued),
    }
    return enqueued, meta
