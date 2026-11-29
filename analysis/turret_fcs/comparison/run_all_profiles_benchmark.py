#!/usr/bin/env python3
"""
Mevcut Baseline ve Webots Optuna parametrelerini tum balon profillerinde
(0: Statik, 1: Yavas Sinus, 2: Standart Sinus, 3: Cevik Sinus, 4: Step/Hold, 5: Zigzag, 7: Figure-8, 8: Kose Giris)
calistirip karsilastirma matrisini cikaran benchmark betigi.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "analysis" / "turret_fcs" / "controllers" / "p") not in sys.path:
    sys.path.insert(0, str(ROOT / "analysis" / "turret_fcs" / "controllers" / "p"))

from analysis.optuna_registry import get_study_spec
import optimize_p_controller_webots as opt

PROFILES = [0, 1, 2, 3, 4, 5, 7, 8]
SIM_TIME = 12.0


def benchmark_all() -> None:
    p_spec = get_study_spec("fcs_p")
    rl_spec = get_study_spec("fcs_rl")

    p_res = json.loads(p_spec.webots_json.read_text(encoding="utf-8"))
    rl_res = json.loads(rl_spec.webots_json.read_text(encoding="utf-8"))

    p_base = p_res["baseline_params"]
    p_opt = p_res["best_params"]
    rl_base = rl_res["baseline_params"]
    rl_opt = rl_res["best_params"]

    print("=" * 80)
    print("  TURRET FCS // TUM PROFILLERDE DETAYLI KARSILASTIRMA TESTI (WEBOTS)")
    print("=" * 80)

    results = []
    configs = [
        ("P", "Baseline", p_base),
        ("P", "Optuna", p_opt),
        ("RL", "Baseline", rl_base),
        ("RL", "Optuna", rl_opt),
    ]

    for mode, tag, params in configs:
        print(f"\n---> Test Ediliyor: Mod={mode} | Versiyon={tag}")
        for prof in PROFILES:
            t0 = time.time()
            try:
                cost, m = opt.run_single_sim(
                    mode=mode,
                    params=params,
                    label=f"all_{mode.lower()}_{tag.lower()}_p{prof}",
                    profile=prof,
                    distance_m=2.0,
                    sim_time_sec=SIM_TIME,
                    port=1298,
                )
            except Exception as exc:
                cost, m = 999.0, {"error": str(exc)}
            dur = time.time() - t0
            row = {
                "Mode": mode,
                "Version": tag,
                "Profile": prof,
                "Cost": round(float(cost), 3),
                "RMS_deg": m.get("rms_deg", 99.0),
                "Lock_Pct": m.get("lock_pct", 0.0),
                "Flip_Pct": m.get("flip_pct", 0.0),
                "Overshoot_deg": m.get("overshoot_deg", 0.0),
                "Duration_s": round(dur, 1),
            }
            results.append(row)
            print(
                f"  [Profil {prof}] ({dur:.1f}s) Cost: {row['Cost']:<6.2f} | "
                f"RMS: {row['RMS_deg']:<5.3f} deg | Lock: %{row['Lock_Pct']:<5.1f} | Flip: %{row['Flip_Pct']:<5.2f}"
            )

    out_csv = ROOT / "analysis" / "turret_fcs" / "comparison" / "all_profiles_benchmark.csv"
    if results:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
    print("\n" + "=" * 80)
    print(f"[+] Tum testler tamamlandi ve kaydedildi: {out_csv}")
    print("=" * 80)


if __name__ == "__main__":
    benchmark_all()
