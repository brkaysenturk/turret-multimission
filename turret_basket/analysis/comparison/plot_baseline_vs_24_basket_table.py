#!/usr/bin/env python3
"""
================================================================================
MODUL: BASELINE VS OPTUNA KARSILASTIRMA TABLOSU (TURRET BASKET)
================================================================================
webots_cup_tracker_trials.json icindeki Baseline (Trial 0) vs Optimal Trial
parametrelerinin tum metriklerdeki karsilastirmali bar grafik tablosunu uretir.
================================================================================
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = PROJECT_ROOT / "turret_basket" / "analysis" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = PROJECT_ROOT / "turret_basket" / "analysis" / "webots_cup_tracker_trials.json"

OUT_IMG_FIG = FIG_DIR / "python_fig7_baseline_vs_24_table.png"

data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
trials = data["trials"]
n_trials = len(trials)
best_idx = int(data["best_trial"])
t0 = trials[0]
tb = next(t for t in trials if t["trial"] == best_idx)


def _mean_settle(trial_rec):
    vals = [float(m["settling_time"]) for m in trial_rec["metrics"].values() if "settling_time" in m]
    return float(np.mean(vals)) if vals else 0.0


def _pct_rel(base_v, opt_v):
    pct = ((opt_v - base_v) / max(1e-9, abs(base_v))) * 100.0
    return f"{pct:+.1f}%"


def _pct_pp(base_v, opt_v):
    return f"{opt_v - base_v:+.1f} pp"


s0 = _mean_settle(t0)
sb = _mean_settle(tb)

metrics_data = [
    {
        "title": "Toplam Robust Cost",
        "unit": "Puan [Dusuk = Iyi]",
        "base": float(t0["cost"]),
        "optuna": float(tb["cost"]),
        "diff": _pct_rel(t0["cost"], tb["cost"]),
        "fmt": "{:.2f}",
    },
    {
        "title": "Ortalama Kilitlenme RMS Hatasi",
        "unit": "Derece [Dusuk = Iyi]",
        "base": float(t0["avg_rms"]),
        "optuna": float(tb["avg_rms"]),
        "diff": _pct_rel(t0["avg_rms"], tb["avg_rms"]),
        "fmt": "{:.3f}°",
    },
    {
        "title": "Genel Kilitli Kalma Orani",
        "unit": "Yuzde [Yuksek = Iyi]",
        "base": float(t0["avg_lock"]),
        "optuna": float(tb["avg_lock"]),
        "diff": _pct_pp(t0["avg_lock"], tb["avg_lock"]),
        "fmt": "%{:.1f}",
    },
    {
        "title": "2.6 m Zorlu Mesafe RMS Hatasi",
        "unit": "Derece [Dusuk = Iyi]",
        "base": float(t0["metrics"]["260cm"]["tail_rms"]),
        "optuna": float(tb["metrics"]["260cm"]["tail_rms"]),
        "diff": _pct_rel(t0["metrics"]["260cm"]["tail_rms"], tb["metrics"]["260cm"]["tail_rms"]),
        "fmt": "{:.3f}°",
    },
    {
        "title": "2.6 m Mesafe Kilit Orani",
        "unit": "Yuzde [Yuksek = Iyi]",
        "base": float(t0["metrics"]["260cm"]["tail_lock_pct"]),
        "optuna": float(tb["metrics"]["260cm"]["tail_lock_pct"]),
        "diff": _pct_pp(t0["metrics"]["260cm"]["tail_lock_pct"], tb["metrics"]["260cm"]["tail_lock_pct"]),
        "fmt": "%{:.1f}",
    },
    {
        "title": "1.4 m Ideal Mesafe RMS Hatasi",
        "unit": "Derece [Dusuk = Iyi]",
        "base": float(t0["metrics"]["140cm"]["tail_rms"]),
        "optuna": float(tb["metrics"]["140cm"]["tail_rms"]),
        "diff": _pct_rel(t0["metrics"]["140cm"]["tail_rms"], tb["metrics"]["140cm"]["tail_rms"]),
        "fmt": "{:.3f}°",
    },
    {
        "title": "1.8 m Orta Mesafe RMS Hatasi",
        "unit": "Derece [Dusuk = Iyi]",
        "base": float(t0["metrics"]["180cm"]["tail_rms"]),
        "optuna": float(tb["metrics"]["180cm"]["tail_rms"]),
        "diff": _pct_rel(t0["metrics"]["180cm"]["tail_rms"], tb["metrics"]["180cm"]["tail_rms"]),
        "fmt": "{:.3f}°",
    },
    {
        "title": "Ortalama Yerlesme Suresi (Settling)",
        "unit": "Saniye [Dusuk = Iyi]",
        "base": s0,
        "optuna": sb,
        "diff": _pct_rel(s0, sb),
        "fmt": "{:.3f} s",
    },
]

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, axes = plt.subplots(4, 2, figsize=(15, 16))
fig.suptitle(
    f"Turret Basket - Cup Tracker (1. Model): Baseline (Trial 0) vs. {n_trials}-Trial Optuna (Trial {best_idx})\n"
    f"Simülatör Priors (Trial 0) vs. Webots CAD Taretine Ozel Optimal (Trial {best_idx})",
    fontsize=14,
    fontweight="bold",
)

axes_flat = axes.flatten()

for idx, item in enumerate(metrics_data):
    ax = axes_flat[idx]
    bars = ax.bar(
        ["Baseline (Trial 0)", f"Optuna Best (Trial {best_idx})"],
        [item["base"], item["optuna"]],
        color=["#e74c3c", "#16a085"],
        width=0.45,
        alpha=0.88,
        edgecolor=["#c0392b", "#117a65"],
        linewidth=1.2
    )
    ax.set_title(item["title"], fontsize=12, fontweight="bold", pad=8)
    ax.set_ylabel(item["unit"], fontsize=10)

    # Değerleri ve etiketleri barların üzerine yazma
    for bar, val in zip(bars, [item["base"], item["optuna"]], strict=False):
        y_val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_val / 2.0,
            item["fmt"].format(val),
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="white"
        )

    # Fark / İyileşme Rozeti (Badge)
    ax.text(
        0.5, 0.88,
        f"Degisim: {item['diff']}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f1f2f6", edgecolor="#bdc3c7", linewidth=1.2)
    )

plt.tight_layout(rect=[0, 0.03, 1, 0.96])
plt.savefig(OUT_IMG_FIG, dpi=300)
plt.close()
print(f"[TABLO OK] Kaydedildi: {OUT_IMG_FIG}")
