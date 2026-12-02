#!/usr/bin/env python3
"""
================================================================================
MODUL: ANA 2-ASAMALI OPTUNA BORU HATTI ORKESTRATORU (PYTHON PRESWEEP -> WEBOTS)
================================================================================
6 calismanin tamami `analysis/optuna_registry.py` icindeki 2-asamali akisi izler:
  1. Asama 1 (`presweep`): Hizli Python Optuna TPE kanonik arama uzayini tarar
     ve uretim yapilandirmalarina veya takipci JSON'larina dokunmadan izole
     `*_python_presweep.json` ciktisi yazar.
  2. Asama 2 (`webots`): Kalici paralel Webots Optuna TPE aktif tabani (Trial #0)
     ve Asama 1 on taramasinin en iyi adaylarini (Trial #1..K) sicak baslangic
     olarak yukler; tam fiziksel arama uzayini korur.

Kullanim:
  python -B analysis/run_optuna_pipeline.py --dry-run
  python -B analysis/run_optuna_pipeline.py --stage all --study fcs_p,fcs_vff --workers 3
  python -B analysis/run_optuna_pipeline.py --stage presweep --study all
  python -B analysis/run_optuna_pipeline.py --stage webots --study all --workers 3
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.optuna_registry import STUDY_ORDER, StudySpec, get_study_spec


def resolve_study_keys(raw_studies: list[str] | None) -> list[str]:
    """Parses `--study` arguments (supports 'all', comma-separated, or repeated flags)."""
    if not raw_studies:
        return list(STUDY_ORDER)
    tokens: list[str] = []
    for item in raw_studies:
        for part in item.split(","):
            tok = part.strip()
            if tok:
                tokens.append(tok)
    if not tokens or "all" in tokens:
        return list(STUDY_ORDER)
    ordered: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        get_study_spec(tok)  # validate
        if tok not in seen:
            ordered.append(tok)
            seen.add(tok)
    return ordered


def build_stage_commands(
    spec: StudySpec,
    *,
    stage: str,
    workers: int,
    presweep_trials: int | None,
    webots_trials: int | None,
    fresh: bool,
) -> list[tuple[str, list[str]]]:
    """Builds ordered (stage_label, command_argv) steps for a single StudySpec."""
    cmds: list[tuple[str, list[str]]] = []
    p_trials = presweep_trials if presweep_trials is not None else spec.default_presweep_trials
    w_trials = webots_trials if webots_trials is not None else spec.default_webots_trials

    if stage in ("presweep", "all"):
        cmds.append(
            (
                "presweep",
                [
                    sys.executable,
                    "-B",
                    str(spec.presweep_script),
                    "--trials",
                    str(p_trials),
                    "--out",
                    str(spec.presweep_json),
                ],
            )
        )

    if stage in ("webots", "all"):
        w_cmd = [
            sys.executable,
            "-B",
            str(spec.webots_script),
            *spec.webots_extra_args,
            "--trials",
            str(w_trials),
            "--workers",
            str(workers),
            "--port",
            str(spec.default_port),
            "--presweep-json",
            str(spec.presweep_json),
        ]
        if fresh:
            w_cmd.append("--fresh")
        cmds.append(("webots", w_cmd))

    return cmds


def _read_cost_summary(path: Path) -> tuple[float | None, float | None]:
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    base = data.get("baseline_cost", data.get("baseline_value"))
    best = data.get("best_cost", data.get("best_value"))
    return (float(base) if base is not None else None), (float(best) if best is not None else None)


def print_dry_run_plan(
    specs: list[StudySpec],
    *,
    stage: str,
    workers: int,
    presweep_trials: int | None,
    webots_trials: int | None,
    fresh: bool,
) -> None:
    print("=" * 92)
    print(
        f"  OPTUNA 2-ASAMALI BORU HATTI PLANI (DRY-RUN) | STAGE={stage.upper()} | "
        f"CALISMA={len(specs)} | WORKERS={workers}"
    )
    print("=" * 92)
    for idx, spec in enumerate(specs, start=1):
        p_trials = presweep_trials if presweep_trials is not None else spec.default_presweep_trials
        w_trials = webots_trials if webots_trials is not None else spec.default_webots_trials
        dim = len(spec.search_space)
        print(f"\n[{idx}/{len(specs)}] {spec.key} — {spec.label} (dim={dim})")
        if stage in ("presweep", "all"):
            print(f"  Stage 1 (Python Presweep, N={p_trials}): {spec.presweep_script.relative_to(PROJECT_ROOT)}")
            print(f"    -> Output JSON: {spec.presweep_json.relative_to(PROJECT_ROOT)}")
        if stage in ("webots", "all"):
            print(f"  Stage 2 (Webots Optuna, N={w_trials}, port={spec.default_port}): {spec.webots_script.relative_to(PROJECT_ROOT)}")
            print(f"    <- Warm-Start : {spec.presweep_json.relative_to(PROJECT_ROOT)}")
            print(f"    -> Output JSON: {spec.webots_json.relative_to(PROJECT_ROOT)}")
        cmds = build_stage_commands(
            spec,
            stage=stage,
            workers=workers,
            presweep_trials=presweep_trials,
            webots_trials=webots_trials,
            fresh=fresh,
        )
        for st_name, cmd in cmds:
            print(f"    cmd[{st_name}]: {' '.join(cmd)}")
    print("\n" + "=" * 92)


def run_pipeline(
    *,
    stage: str = "all",
    studies: list[str] | None = None,
    workers: int = 3,
    presweep_trials: int | None = None,
    webots_trials: int | None = None,
    fresh: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    study_keys = resolve_study_keys(studies)
    specs = [get_study_spec(k) for k in study_keys]

    if dry_run:
        print_dry_run_plan(
            specs,
            stage=stage,
            workers=workers,
            presweep_trials=presweep_trials,
            webots_trials=webots_trials,
            fresh=fresh,
        )
        return []

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"

    t_all0 = time.perf_counter()
    summary_rows: list[dict] = []

    print("=" * 92)
    print(f"  SISTEMATIK 2-ASAMALI OPTUNA BORU HATTI | STAGE={stage.upper()} | CALISMA={len(specs)}")
    print("=" * 92, flush=True)

    for idx, spec in enumerate(specs, start=1):
        print(f"\n>>> [{idx}/{len(specs)}] {spec.key} ({spec.label}) baslatiliyor...", flush=True)
        cmds = build_stage_commands(
            spec,
            stage=stage,
            workers=workers,
            presweep_trials=presweep_trials,
            webots_trials=webots_trials,
            fresh=fresh,
        )
        for st_name, cmd in cmds:
            t0 = time.perf_counter()
            print(f"  -> [{spec.key}::{st_name}] calistiriliyor...", flush=True)
            res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Study '{spec.key}' stage '{st_name}' failed with exit code {res.returncode}"
                )
            if st_name == "presweep" and not spec.presweep_json.exists():
                raise FileNotFoundError(
                    f"Stage 1 presweep completed without writing expected file: {spec.presweep_json}"
                )
            dur_min = (time.perf_counter() - t0) / 60.0
            print(f"  <- [{spec.key}::{st_name}] tamamlandi ({dur_min:.2f} dk)", flush=True)

        p_base, p_best = _read_cost_summary(spec.presweep_json)
        w_base, w_best = _read_cost_summary(spec.webots_json)
        summary_rows.append(
            {
                "key": spec.key,
                "presweep_base": p_base,
                "presweep_best": p_best,
                "webots_base": w_base,
                "webots_best": w_best,
            }
        )

    total_min = (time.perf_counter() - t_all0) / 60.0
    print("\n" + "=" * 92)
    print(f"  BORU HATTI TAMAMLANDI! Toplam Sure: {total_min:.2f} dk")
    print("-" * 92)
    print(f"  {'Calisma':14s} | {'Presweep Base -> Best':26s} | {'Webots Base -> Best':26s}")
    print("-" * 92)
    for row in summary_rows:
        p_str = (
            f"{row['presweep_base']:.3f} -> {row['presweep_best']:.3f}"
            if row["presweep_base"] is not None and row["presweep_best"] is not None
            else "-"
        )
        w_str = (
            f"{row['webots_base']:.3f} -> {row['webots_best']:.3f}"
            if row["webots_base"] is not None and row["webots_best"] is not None
            else "-"
        )
        print(f"  {row['key']:14s} | {p_str:26s} | {w_str:26s}")
    print("=" * 92, flush=True)
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Systematic 2-stage Optuna pipeline (Python presweep -> Webots Optuna)"
    )
    parser.add_argument(
        "--stage",
        choices=["presweep", "webots", "all"],
        default="all",
        help="Pipeline stage(s) to execute (default: all)",
    )
    parser.add_argument(
        "--study",
        action="append",
        default=None,
        help="Study key(s) (comma-separated or repeated), or 'all' (default: all)",
    )
    parser.add_argument("--workers", type=int, default=3, help="Parallel Webots workers per study (default: 3)")
    parser.add_argument("--presweep-trials", type=int, default=None, help="Override Stage-1 trial count")
    parser.add_argument("--webots-trials", type=int, default=None, help="Override Stage-2 Webots trial count")
    parser.add_argument("--fresh", action="store_true", help="Reset Webots SQLite DBs and start fresh")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands and handoff paths only")
    args = parser.parse_args()

    run_pipeline(
        stage=args.stage,
        studies=args.study,
        workers=args.workers,
        presweep_trials=args.presweep_trials,
        webots_trials=args.webots_trials,
        fresh=args.fresh,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
