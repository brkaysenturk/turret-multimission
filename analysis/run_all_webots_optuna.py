#!/usr/bin/env python3
"""
Master runner for all 5 Webots Optuna TPE studies (persistent parallel workers,
dimension-scaled startup trials, SQLite WAL + per-trial atomic JSON checkpoints).

Studies:
  1. FCS P Controller    (d=8, N=160, startup=48)
  2. FCS RL Wrapper      (d=6, N=120, startup=36)
  3. FCS Kalman VFF      (d=4, N=80,  startup=24)
  4. Basket Cup Tracker  (d=8, N=160, startup=48)
  5. Dart Tracker        (d=6, N=120, startup=36)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STUDIES = [
    (
        "FCS P (d=8, N=160, startup=48)",
        ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "optimize_p_controller_webots.py",
        ["--mode", "P", "--trials", "160", "--port", "1320"],
    ),
    (
        "FCS RL (d=6, N=120, startup=36)",
        ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "optimize_p_controller_webots.py",
        ["--mode", "RL", "--trials", "120", "--port", "1325"],
    ),
    (
        "FCS Kalman VFF (d=4, N=80, startup=24)",
        ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "optimize_kalman_vff_webots.py",
        ["--trials", "80", "--port", "1330"],
    ),
    (
        "Basket Cup Tracker (d=8, N=160, startup=48)",
        ROOT / "turret_basket" / "rl" / "optimize_cup_tracker_webots.py",
        ["--trials", "160", "--port", "1335", "--no-sync-dart"],
    ),
    (
        "Dart Tracker (d=6, N=120, startup=36)",
        ROOT / "turret_dart" / "rl" / "optimize_dart_tracker_webots.py",
        ["--trials", "120", "--port", "1340"],
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 5 Webots Optuna studies sequentially")
    parser.add_argument("--workers", type=int, default=3, help="Parallel Webots workers per study (default: 3)")
    parser.add_argument("--fresh", action="store_true", help="Start all 5 studies from scratch")
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    print("=" * 85)
    print(f"  MASTER WEBOTS OPTUNA SUITE (5 STUDIES, 640 TOTAL TRIALS, WORKERS={args.workers})")
    print("=" * 85, flush=True)

    for idx, (label, script, extra_args) in enumerate(STUDIES, start=1):
        t_s0 = time.perf_counter()
        print(f"\n>>> [{idx}/{len(STUDIES)}] Baslatiliyor: {label}", flush=True)
        cmd = [sys.executable, str(script), *extra_args, "--workers", str(args.workers)]
        if args.fresh:
            cmd.append("--fresh")
        res = subprocess.run(cmd, cwd=str(ROOT))
        if res.returncode != 0:
            raise RuntimeError(f"Study '{label}' failed with exit code {res.returncode}")
        print(f"<<< [{idx}/{len(STUDIES)}] Tamamlandi: {label} ({(time.perf_counter() - t_s0)/60.0:.2f} dk)", flush=True)

    print("\n" + "=" * 85)
    print(f"  TUM 5 WEBOTS OPTUNA CALISMASI TAMAMLANDI! Toplam Sure: {(time.perf_counter() - t_all0)/60.0:.2f} dk")
    print("=" * 85, flush=True)


if __name__ == "__main__":
    main()
