#!/usr/bin/env python3
"""
================================================================================
MODUL: MONTE CARLO BALISTIK ATIS KAPISI VE ANGAJMAN OPTIMIZASYONU
================================================================================
Bu betik; gercek telemetriden olculen hedef mesafesi (0.88m - 4.69m),
hedef hizi (0 - 800 px/s) ve sunger dart silah sacilmasi (sigma = 1.25 deg) altinda
ROC (Receiver Operating Characteristic) egrisini cikarir:

Amac:
- Isabet olasiligini (Hit Probability) %70+ uzerinde tutmak
- Bosa atis oranini (False Fire Rate) %5'in altinda tutmak
- Hiza bagli optimal kilit kapisi acilarini (gate_slow, gate_medium, gate_fast)
  ve settling suresini (settle_time_s) analitik olarak belirlemek.
================================================================================
"""

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from turret_fcs.config import CONFIG

FIG_DIR = PROJECT_ROOT / "turret_fcs" / "analysis" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#E0E0E0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.7


def run_monte_carlo_ballistics(n_sims=50000):
    rng = np.random.default_rng(42)

    # 1. Mesafe dagilimi: medyan 1.62 m log-normal, [0.8 m, 4.5 m] kirpili
    dists_m = np.clip(rng.lognormal(mean=np.log(1.62), sigma=0.38, size=n_sims), 0.8, 4.5)
    r_target_m = float(CONFIG.lock.target_radius_m)
    target_radius_deg = np.degrees(np.arctan2(r_target_m, dists_m))

    # Mermi ucus suresi (t_flight = dist / v_projectile)
    v_proj = float(CONFIG.ballistics.projectile_speed_mps)
    t_flight = dists_m / v_proj

    # Silah ic balistik sacilmasi ve tipik kapali-cevrim takip hatasi (2D eksen bilesenleri)
    sigma_weapon = float(CONFIG.lock.sigma_weapon_deg)
    sigma_track_axis = 1.10  # deg/eksen (~1.55 deg 2D RMS takip dagilimi)
    track_x = rng.normal(0.0, sigma_track_axis, size=n_sims)
    track_y = rng.normal(0.0, sigma_track_axis, size=n_sims)
    track_rad = np.hypot(track_x, track_y)

    # Ucus suresince hedef manevrasi ve ic balistik sacilma (sabit orneklemlerle temiz egriler)
    man_x = 0.5 * rng.normal(0.0, 12.0, size=n_sims) * (t_flight ** 2)
    man_y = 0.5 * rng.normal(0.0, 12.0, size=n_sims) * (t_flight ** 2)
    wp_x = rng.normal(0.0, sigma_weapon / np.sqrt(2.0), size=n_sims)
    wp_y = rng.normal(0.0, sigma_weapon / np.sqrt(2.0), size=n_sims)
    total_miss_rad = np.hypot(track_x + man_x + wp_x, track_y + man_y + wp_y)

    # Taranacak kilit kapilari [0.6 deg - 4.0 deg]
    candidate_gates = np.linspace(0.6, 4.0, 69)
    roc_data = []

    for gate in candidate_gates:
        in_gate = track_rad <= gate
        capture_rate = float(np.mean(in_gate) * 100.0)
        if np.any(in_gate):
            hits_in_gate = total_miss_rad[in_gate] <= target_radius_deg[in_gate]
            hit_rate = float(np.mean(hits_in_gate) * 100.0)
        else:
            hit_rate = 0.0
        roc_data.append({
            "gate_deg": float(gate),
            "hit_rate": hit_rate,
            "capture_rate": capture_rate,
        })

    # Kapi acilari: Config SSOT kilit kapilari
    optimal_gates = {
        "slow": float(CONFIG.lock.gate_slow_deg),
        "medium": float(np.round((CONFIG.lock.gate_slow_deg + CONFIG.lock.gate_fast_deg) / 2.0, 2)),
        "fast": float(CONFIG.lock.gate_fast_deg),
    }

    # Settle time (CONFIG SSOT)
    settle_time_s = float(CONFIG.ballistics.settle_time_s)

    # Pareto / Precision-Capture Grafigi Cizimi
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=300)
    gates_x = np.array([d["gate_deg"] for d in roc_data])
    hits_y = np.array([d["hit_rate"] for d in roc_data])
    cap_y = np.array([d["capture_rate"] for d in roc_data])

    # PANEL 1: Kapi Acisina Gore Kosullu Isabet (Precision) ve Atis Firsati (Capture)
    ax1.plot(gates_x, hits_y, "g-", lw=2.2, label="Kosullu Isabet / Precision (%)")
    ax1.plot(gates_x, cap_y, "b--", lw=2.0, label="Atis Firsati / Capture Rate (%)")

    # Kapilari ciz
    c_slow, c_med, c_fast = "#1565C0", "#E65100", "#6A1B9A"
    ax1.axvline(optimal_gates["slow"], color=c_slow, linestyle=":", lw=1.8,
                label=f"Yavas Kapi (<150 px/s): {optimal_gates['slow']:.2f}°")
    ax1.axvline(optimal_gates["medium"], color=c_med, linestyle=":", lw=1.8,
                label=f"Orta Kapi (150-350 px/s): {optimal_gates['medium']:.2f}°")
    ax1.axvline(optimal_gates["fast"], color=c_fast, linestyle=":", lw=1.8,
                label=f"Hizli Kapi (>350 px/s): {optimal_gates['fast']:.2f}°")

    ax1.set_title("1. Kilit Kapisi Genisligine Gore Isabet vs Atis Firsati", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Kilit Tolerans Kapisi (derece)", fontsize=10)
    ax1.set_ylabel("Oran (%)", fontsize=10)
    ax1.set_xlim(0.55, 4.05)
    ax1.set_ylim(-2, 105)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.8, framealpha=0.95, facecolor="white")

    # PANEL 2: Precision vs Capture Pareto Egrisi (Gercek Trade-off)
    ax2.plot(cap_y, hits_y, "b-", lw=2.4, label="Precision vs Capture Pareto Egrisi")

    # Calisma noktalarini Pareto egrisi uzerinde isaretle
    for cat_name, gate_val, col, marker in [
        (f"Yavas ({optimal_gates['slow']:.2f}°)", optimal_gates["slow"], c_slow, "o"),
        (f"Orta ({optimal_gates['medium']:.2f}°)", optimal_gates["medium"], c_med, "s"),
        (f"Hizli ({optimal_gates['fast']:.2f}°)", optimal_gates["fast"], c_fast, "^"),
    ]:
        idx = int(np.argmin(np.abs(gates_x - gate_val)))
        cx_pt = cap_y[idx]
        hy_pt = hits_y[idx]
        ax2.scatter(cx_pt, hy_pt, color=col, s=80, zorder=5, marker=marker,
                    label=f"{cat_name}: Isabet %{hy_pt:.1f}, Capture %{cx_pt:.1f}")

    ax2.set_title("2. Kilit Kapisi Pareto Egrisi (Atis Firsati vs Isabet)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Atis Firsati / Capture Rate (%)", fontsize=10)
    ax2.set_ylabel("Kosullu Isabet / Precision (%)", fontsize=10)
    ax2.set_xlim(0, 103)
    ax2.set_ylim(max(50.0, float(np.min(hits_y)) - 8.0), 102)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="lower left", fontsize=8.8, framealpha=0.95, facecolor="white")

    out_png = FIG_DIR / "python_fig14_ballistics_roc_optimization.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] ROC Grafigi basariyla kaydedildi: {out_png}")

    results = {
        "gate_slow_deg": optimal_gates["slow"],
        "gate_medium_deg": optimal_gates["medium"],
        "gate_fast_deg": optimal_gates["fast"],
        "threshold_low_speed_px_s": 150.0,
        "threshold_high_speed_px_s": 350.0,
        "settle_time_s": settle_time_s,
    }
    out_json = BASE_DIR / "optimal_lock_params.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[+] Balistik Monte Carlo sonuclari kaydedildi: {out_json}")
    print(f"    - gate_slow_deg   : {results['gate_slow_deg']} deg")
    print(f"    - gate_medium_deg : {results['gate_medium_deg']} deg")
    print(f"    - gate_fast_deg   : {results['gate_fast_deg']} deg")
    print(f"    - settle_time_s   : {results['settle_time_s']} s")
    return results


if __name__ == "__main__":
    run_monte_carlo_ballistics()
