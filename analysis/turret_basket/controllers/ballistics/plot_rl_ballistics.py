#!/usr/bin/env python3
"""
================================================================================
MODUL: TURRET BASKET 2. MODEL RL BALISTIK POLITIKA KARAR MOTORU ANALIZI
================================================================================
Bu betik; cup_ballistic_policy.npz modelini calistirarak ToF LiDAR menziline
(0.8m - 3.2m) ve hedef dikey kot farkina (delta_z) gore:
  1. python_fig2_rl_ballistics_policy_decision.png:
     - Super-elevasyon Aci Egrisi (derece) vs Mesafe
     - Volan Firlatma Hiz Egrisi (m/s) vs Mesafe
     - STM32 TB6612FNG PWM Devir Haritasi (0-255) vs Mesafe
     - Tepe Noktasi (Apex) ve Kinetik Inis Enerjisi Analizi
================================================================================
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Font ve stil ayarlari (Akademik yayin formati)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIG_DIR = PROJECT_ROOT / "turret_basket" / "analysis" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)

from turret_basket.config import CONFIG
from turret_basket.rl_ballistics import RLBallistics
from turret_basket.basket_manager import BasketManager


def _rk4_apex_cm(v0: float, theta_deg: float, k_drag: float, gravity: float) -> float:
    """Karesel hava direnci altinda RK4 ile gercek tepe yuksekligini (cm) hesaplar."""
    th_rad = np.radians(theta_deg)
    vx = float(v0 * np.cos(th_rad))
    vy = float(v0 * np.sin(th_rad))
    y = 0.0
    max_y = 0.0
    dt = 0.0005
    t = 0.0

    def _deriv(svx, svy):
        spd = float(np.hypot(svx, svy))
        return -k_drag * spd * svx, -gravity - k_drag * spd * svy

    while vy > 0.0 and t < 1.5:
        ax1, ay1 = _deriv(vx, vy)
        ax2, ay2 = _deriv(vx + 0.5 * dt * ax1, vy + 0.5 * dt * ay1)
        ax3, ay3 = _deriv(vx + 0.5 * dt * ax2, vy + 0.5 * dt * ay2)
        ax4, ay4 = _deriv(vx + dt * ax3, vy + dt * ay3)
        vy_mid = vy + (dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
        y += 0.5 * (vy + vy_mid) * dt
        vx += (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vy = vy_mid
        t += dt
        if y > max_y:
            max_y = y
    return max_y * 100.0


def plot_fig2_ballistics_policy():
    """Figure 2: 2. Model Balistik Politika Karar Motoru & Kestirim Analizi."""
    ballistics_ai = RLBallistics()
    mgr = BasketManager(comm=None)
    webots_ai = RLBallistics(model_name="webots_ballistic_policy.npz")

    distances = np.linspace(0.8, 3.2, 80)
    delta_z_nominal = -0.2222  # CAD v10 nominal masa-bardak kotu

    # 3 farkli kot seviyesi icin analiz (Nominal, +10cm yuksek masa, -10cm alcak masa) + Webots 3B Namlu Ucu
    scenarios = [
        {"ai": ballistics_ai, "dz": delta_z_nominal + 0.10, "label": "Yuksek Kupa (delta_z = -0.12m)", "col": "#2563eb", "ls": "--"},
        {"ai": ballistics_ai, "dz": delta_z_nominal, "label": "Donanim Karesel RK4 + Reziduel PPO (delta_z = -0.22m)", "col": "#16a34a", "ls": "-"},
        {"ai": webots_ai, "dz": delta_z_nominal, "label": "Webots 3B Namlu Ucu Modeli (delta_z = -0.22m)", "col": "#9333ea", "ls": ":"},
        {"ai": ballistics_ai, "dz": delta_z_nominal - 0.10, "label": "Alcak Kupa (delta_z = -0.32m)", "col": "#ea580c", "ls": "-."},
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle("Turret Basket: 2. Model Karesel RK4 + Reziduel PPO Balistik Karar Motoru\n"
                 "ToF LiDAR Yatay Menzili ve Sin/Cos Kot Farkina Gore Super-elevasyon Acisi & Volan Hiz Optimizasyonu",
                 fontsize=13, fontweight="bold", y=0.98, color="#0f172a")

    # 1. Super-elevasyon Aci Egrisi (Sol Ust)
    ax1 = axes[0, 0]
    ax1.set_facecolor("#fcfcfc")
    ax1.grid(True, linestyle="--", alpha=0.5, color="#cbd5e1")

    for sc in scenarios:
        angles = [sc["ai"].compute_launch_parameters(d, sc["dz"]).tilt_offset_deg for d in distances]
        ax1.plot(distances, angles, color=sc["col"], linestyle=sc["ls"], linewidth=2.2, label=sc["label"])

    ax1.set_title("Super-elevasyon Tilt Atis Acisi vs Mesafe (15° - 30° Zarfi)", fontsize=11, fontweight="bold", pad=8)
    ax1.set_xlabel("LiDAR Hedef Mesafesi [metre]", fontsize=9.5)
    ax1.set_ylabel("Atis Aci Ofseti [derece]", fontsize=9.5)
    ax1.set_ylim(10.0, 32.0)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92, edgecolor="#cbd5e1")

    # 2. Volan Firlatma Hizi (Sag Ust)
    ax2 = axes[0, 1]
    ax2.set_facecolor("#fcfcfc")
    ax2.grid(True, linestyle="--", alpha=0.5, color="#cbd5e1")

    for sc in scenarios:
        speeds = [sc["ai"].compute_launch_parameters(d, sc["dz"]).speed_mps for d in distances]
        ax2.plot(distances, speeds, color=sc["col"], linestyle=sc["ls"], linewidth=2.2, label=sc["label"])

    ax2.set_title("Volan Cikis Hizi (Muzzle Velocity) vs Mesafe", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("LiDAR Hedef Mesafesi [metre]", fontsize=9.5)
    ax2.set_ylabel("Dart Cikis Hizi [m/s]", fontsize=9.5)
    ax2.set_ylim(2.5, 9.5)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.92, edgecolor="#cbd5e1")

    # 3. STM32 TB6612FNG PWM Haritasi (Sol Alt)
    ax3 = axes[1, 0]
    ax3.set_facecolor("#fcfcfc")
    ax3.grid(True, linestyle="--", alpha=0.5, color="#cbd5e1")

    # BasketManager.compute_flywheel_pwm: [2.0 m/s -> 80 PWM, 12.0 m/s -> 255 PWM]
    nominal_speeds = [ballistics_ai.compute_launch_parameters(d, delta_z_nominal).speed_mps for d in distances]
    pwms = [mgr.compute_flywheel_pwm(s) for s in nominal_speeds]
    pwm_180 = mgr.compute_flywheel_pwm(ballistics_ai.compute_launch_parameters(1.8, delta_z_nominal).speed_mps)

    ax3.plot(distances, pwms, color="#9333ea", linewidth=2.4, label="STM32 Motor PWM Komutu (80-255 Duty)")
    ax3.axhline(pwm_180, color="#64748b", linestyle=":", label=f"1.8m Nominal PWM Eslenigi ({pwm_180:.0f} Duty)")
    ax3.set_title("Aktuator Surucu: TB6612FNG Volan PWM vs Mesafe", fontsize=11, fontweight="bold", pad=8)
    ax3.set_xlabel("LiDAR Hedef Mesafesi [metre]", fontsize=9.5)
    ax3.set_ylabel("PWM Duty Degeri [8-bit Ticks: 80 - 255]", fontsize=9.5)
    ax3.set_ylim(min(75.0, min(pwms) - 10.0), max(210.0, max(pwms) + 20.0))
    ax3.legend(loc="upper left", fontsize=8.5, framealpha=0.92, edgecolor="#cbd5e1")

    # 4. Tepe Noktasi (Apex) Yuksekligi - Gercek Karesel Hava Direncli RK4 (Sag Alt)
    ax4 = axes[1, 1]
    ax4.set_facecolor("#fcfcfc")
    ax4.grid(True, linestyle="--", alpha=0.5, color="#cbd5e1")

    k_drag = float(CONFIG.ballistics.drag_k)
    g_val = float(CONFIG.ballistics.gravity)
    apexes = [
        _rk4_apex_cm(s, ballistics_ai.compute_launch_parameters(d, delta_z_nominal).tilt_offset_deg, k_drag, g_val)
        for d, s in zip(distances, nominal_speeds, strict=False)
    ]

    ax4.plot(distances, apexes, color="#0284c7", linewidth=2.4, label=f"RK4 Tepe Noktasi (Apex, k={k_drag:.4f})")
    ax4.fill_between(distances, 0, apexes, color="#38bdf8", alpha=0.2)
    ax4.set_title("Dart Tepe Noktasi (Apex) vs Mesafe (RK4 Suruklemeli)", fontsize=11, fontweight="bold", pad=8)
    ax4.set_xlabel("LiDAR Hedef Mesafesi [metre]", fontsize=9.5)
    ax4.set_ylabel("Namlu Ustu Maksimum Yukselis [cm]", fontsize=9.5)
    ax4.set_ylim(0, max(35.0, max(apexes) * 1.18))
    ax4.legend(loc="upper left", fontsize=8.5, framealpha=0.92, edgecolor="#cbd5e1")

    plt.tight_layout()
    out_path = FIG_DIR / "python_fig2_rl_ballistics_policy_decision.png"
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close()
    print(f"[FIG 2 OK] Kaydedildi: {out_path}")


if __name__ == "__main__":
    plot_fig2_ballistics_policy()
