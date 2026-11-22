#!/usr/bin/env python3
"""
================================================================================
MODUL: P CONTROLLER VS P+DOB VS RL CONTROLLER BENCHMARK GRAFIK MOTORU
================================================================================
Bu betik; 90 ms (3 kare @ 30 FPS) tasiyici gecikmesi ve dinamik eyleyici lag'i
altinda calisan Tip-1 P, Tip-1 P+DOB ve PPO Derin Pekistirmeli Ogrenme (RL)
kontrolculerini birebir ayni benzetim ortaminda (TurretEnv) ve ayni hedef
manevra tohumlarinda karsilastirir. Tum kontrolculer gecikmeli kamera gozlemi
(obs[0], obs[1]) ile surulur; performans ise gercek hedef hatasi uzerinden olculur.
Hicbir fiziksel log dosyasina bagimli degildir; %100 benzetim tabanlidir.
================================================================================
"""

import math
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Font ve stil ayarlari (Akademik format)
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_fcs.config import CONFIG
from turret_fcs.dob import DisturbanceObserver
from turret_fcs.p_controller import PController
from turret_fcs.rl_controller import RLController
from turret_fcs.rl.turret_env import TurretEnv

FIG_DIR = PROJECT_ROOT / "turret_fcs" / "analysis" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def simulate_controllers():
    """TurretEnv uzerinde P, P+DOB ve PPO RL kontrolculerini ayni hedef tohumlariyla calistirir."""
    models_dir = PROJECT_ROOT / "turret_fcs" / "rl" / "models"
    has_model = (models_dir / "rl_v2-1_policy.npz").exists() or (models_dir / "rl_v2-1.zip").exists()
    rl_out = RLController() if has_model else None

    def run_path(seed, which):
        env = TurretEnv()
        obs, _ = env.reset(seed=seed)
        p_ctrl = PController() if which in ("P", "P+DOB") else None
        dob = (
            DisturbanceObserver(
                enabled=True,
                gain=CONFIG.control.dob_gain,
                tau_s=CONFIG.control.dob_tau_s,
                max_speed_deg_s=CONFIG.control.max_dob_speed_deg_s,
                delay_frames=CONFIG.control.dob_delay_frames,
                deadband_low_deg_s=CONFIG.control.dob_deadband_low_deg_s,
                deadband_high_deg_s=CONFIG.control.dob_deadband_high_deg_s,
            )
            if which == "P+DOB"
            else None
        )
        if rl_out is not None and which == "RL":
            rl_out.reset()

        err_pan, err_tilt, cmd_pan, cmd_tilt, locked = [], [], [], [], []
        for _ in range(env.max_steps):
            # Gercek hedef acisal hatasi (sadece KPI degerlendirmesi icin, env.step oncesi)
            true_px, true_py = env.last_pixel_pos
            true_pan_deg = math.degrees(math.atan((true_px - env.center_x) / env.fx))
            true_tilt_deg = math.degrees(math.atan(-(true_py - env.center_y) / env.fy))

            # Kontrolcu yalnizca gecikmeli + YOLO-gurultulu kamera gozlemini (obs) gorur
            px_obs = env.center_x + float(obs[0]) * (env.screen_w / 2.0)
            py_obs = env.center_y + float(obs[1]) * (env.screen_h / 2.0)
            obs_pan_deg = math.degrees(math.atan((px_obs - env.center_x) / env.fx))
            obs_tilt_deg = math.degrees(math.atan(-(py_obs - env.center_y) / env.fy))

            if which in ("P", "P+DOB"):
                p_pan, p_tilt = p_ctrl.compute_angles(
                    px_obs, py_obs, env.center_x, env.center_y, env.fx, env.fy, dt=env.dt
                )
                u_pan_deg, u_tilt_deg = p_ctrl.compute_p(p_pan, p_tilt, dt=env.dt, record_history=False)
                if dob is not None:
                    d_pan, d_tilt = dob.estimate(p_pan, p_tilt, env.dt)
                    u_pan_deg = float(np.clip(u_pan_deg + d_pan, -CONFIG.control.max_output_deg, CONFIG.control.max_output_deg))
                    u_tilt_deg = float(np.clip(u_tilt_deg + d_tilt, -CONFIG.control.max_output_deg, CONFIG.control.max_output_deg))
                action = np.array([
                    np.clip(u_pan_deg / max(1e-4, env.max_step_pan_deg), -1.0, 1.0),
                    np.clip(u_tilt_deg / max(1e-4, env.max_step_tilt_deg), -1.0, 1.0),
                ], dtype=np.float32)
                applied_pan = float(action[0]) * env.max_step_pan_deg
                applied_tilt = float(action[1]) * env.max_step_tilt_deg
                p_ctrl.record_applied(applied_pan, applied_tilt, env.dt)
                if dob is not None:
                    dob.record_applied(applied_pan, applied_tilt, env.dt)
            else:
                if rl_out is not None and rl_out.is_loaded:
                    d_pan, d_tilt = rl_out.predict_angles(
                        px_obs, py_obs, env.center_x, env.center_y, env.screen_w, env.screen_h,
                        0.0, 0.0, CONFIG.ballistics.default_distance_m,
                        obs_pan_deg, obs_tilt_deg, env.dt, record_history=False,
                    )
                    action = np.array([
                        np.clip(d_pan / max(1e-4, env.max_step_pan_deg), -1.0, 1.0),
                        np.clip(d_tilt / max(1e-4, env.max_step_tilt_deg), -1.0, 1.0),
                    ], dtype=np.float32)
                    applied_pan = float(action[0]) * env.max_step_pan_deg
                    applied_tilt = float(action[1]) * env.max_step_tilt_deg
                    rl_out.record_applied(applied_pan, applied_tilt, env.dt)
                else:
                    action = np.array([
                        np.clip(obs_pan_deg * 0.18 / env.max_step_pan_deg, -1.0, 1.0),
                        np.clip(obs_tilt_deg * 0.12 / env.max_step_tilt_deg, -1.0, 1.0),
                    ], dtype=np.float32)
                    applied_pan = float(action[0]) * env.max_step_pan_deg
                    applied_tilt = float(action[1]) * env.max_step_tilt_deg

            obs, _, done, truncated, _ = env.step(action)
            err_pan.append(true_pan_deg)
            err_tilt.append(true_tilt_deg)
            cmd_pan.append(applied_pan)
            cmd_tilt.append(applied_tilt)
            tot_e = math.hypot(true_pan_deg, true_tilt_deg)
            locked.append(1 if tot_e <= CONFIG.lock.gate_slow_deg else 0)
            if done or truncated:
                break
        return {
            "time": np.arange(len(err_pan)) * env.dt,
            "err_p": np.array(err_pan),
            "err_t": np.array(err_tilt),
            "cmd_p": np.array(cmd_pan),
            "cmd_t": np.array(cmd_tilt),
            "locked": np.array(locked),
            "tot_err": np.sqrt(np.array(err_pan) ** 2 + np.array(err_tilt) ** 2),
        }

    seeds = [42, 101, 2026, 777]

    parts_p = [run_path(s, "P") for s in seeds]
    parts_dob = [run_path(s, "P+DOB") for s in seeds]
    parts_rl = [run_path(s, "RL") for s in seeds]

    def concat(parts, key):
        out, t_off = [], 0.0
        for p in parts:
            seg = p[key].astype(float).copy()
            if key == "time":
                seg = seg + t_off
                t_off += seg.max() + (seg[1] - seg[0] if len(seg) > 1 else 0.0)
            out.append(seg)
        return np.concatenate(out)

    data_p = {k: concat(parts_p, k) for k in parts_p[0]}
    data_dob = {k: concat(parts_dob, k) for k in parts_dob[0]}
    data_rl = {k: concat(parts_rl, k) for k in parts_rl[0]}
    return data_p, data_dob, data_rl


def generate_plots():
    print("[1/3] Benzetim tabanli karsilastirma verisi uretiliyor (TurretEnv)...")
    data_p, data_dob, data_rl = simulate_controllers()

    print(f"  P Modu Benzetim Karesi    : {len(data_p['time'])}")
    print(f"  P+DOB Modu Benzetim Karesi: {len(data_dob['time'])}")
    print(f"  RL Modu Benzetim Karesi   : {len(data_rl['time'])}")

    fig = plt.figure(figsize=(16, 12), dpi=300)
    gs = fig.add_gridspec(3, 2, hspace=0.38, wspace=0.25)

    c_p = "#1f77b4"      # Mavi (Saf P Controller)
    c_dob = "#2ca02c"    # Yesil (P + DOB)
    c_rl = "#d62728"     # Kirmizi (RL Controller)
    c_lock = "#1b7837"   # Koyu yesil (Kilit Esigi)

    # PANEL 1: Temsili Zaman Serisi - Bileske Acisal Takip Hatasi
    ax1 = fig.add_subplot(gs[0, :])
    t_len = min(22.0, data_p["time"][-1], data_dob["time"][-1], data_rl["time"][-1])
    idx_p = np.where(data_p["time"] <= t_len)[0]
    idx_dob = np.where(data_dob["time"] <= t_len)[0]
    idx_rl = np.where(data_rl["time"] <= t_len)[0]

    ax1.plot(data_p["time"][idx_p], data_p["tot_err"][idx_p], color=c_p, lw=1.5, alpha=0.85, label="Saf P Kontrolcu")
    ax1.plot(data_dob["time"][idx_dob], data_dob["tot_err"][idx_dob], color=c_dob, lw=1.5, alpha=0.85, label="P + DOB Kontrolcu")
    ax1.plot(data_rl["time"][idx_rl], data_rl["tot_err"][idx_rl], color=c_rl, lw=1.6, alpha=0.85, label="PPO RL Kontrolcu")
    ax1.axhline(CONFIG.lock.gate_slow_deg, color=c_lock, ls="--", lw=1.2,
                label=f"FCS Kilit Kapisi ({CONFIG.lock.gate_slow_deg:.2f} deg)")
    ax1.axhline(CONFIG.control.deadband_pan_deg, color="gray", ls=":", lw=1.0,
                label=f"Pan P Olu Bolgesi ({CONFIG.control.deadband_pan_deg:.3f} deg)")
    ax1.fill_between([0, t_len], 0, CONFIG.lock.gate_slow_deg, color=c_lock, alpha=0.08)

    ax1.set_title("Zaman Duzleminde Bileske Acisal Takip Hatasi (Gecikmeli Gozlemle Kapali Cevrim)", fontsize=12, fontweight="bold", pad=8)
    ax1.set_xlabel("Zaman (saniye)", fontsize=10)
    ax1.set_ylabel("Bileske Acisal Hata (derece)", fontsize=10)
    ax1.set_xlim(0, t_len)
    ax1.set_ylim(0, max(6.5, float(np.percentile(data_p["tot_err"][idx_p], 98)) * 1.15))
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", framealpha=0.92, fontsize=9, ncol=2)

    # PANEL 2: Eksenel Hata Dagilimi (Boxplot)
    ax2 = fig.add_subplot(gs[1, 0])
    plot_data = [
        np.abs(data_p["err_p"]),
        np.abs(data_dob["err_p"]),
        np.abs(data_rl["err_p"]),
        np.abs(data_p["err_t"]),
        np.abs(data_dob["err_t"]),
        np.abs(data_rl["err_t"]),
    ]
    labels = ["P Pan", "DOB Pan", "RL Pan", "P Tilt", "DOB Tilt", "RL Tilt"]
    box = ax2.boxplot(plot_data, tick_labels=labels, patch_artist=True, showmeans=True, meanline=True,
                      showfliers=False, widths=0.45)
    colors = [c_p, c_dob, c_rl, c_p, c_dob, c_rl]
    for patch, color in zip(box['boxes'], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for median in box['medians']:
        median.set(color='black', linewidth=1.5)
    for mean_line in box['means']:
        mean_line.set(color='yellow', linewidth=1.5, ls='--')

    ax2.set_title("Eksenel Mutlak Hata Dagilimi (|Error|)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Acisal Sapma (derece)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.set_ylim(0, 4.5)

    # PANEL 3: Eyleyici Caba ve Komut Dagilimi
    ax3 = fig.add_subplot(gs[1, 1])
    hist_lim = float(max(0.75, CONFIG.actuator.max_step_tilt_deg))
    ax3.hist(data_p["cmd_t"], bins=50, range=(-hist_lim, hist_lim), density=True, color=c_p, alpha=0.45, label="Saf P Cmd Tilt")
    ax3.hist(data_dob["cmd_t"], bins=50, range=(-hist_lim, hist_lim), density=True, color=c_dob, alpha=0.45, label="P+DOB Cmd Tilt")
    ax3.hist(data_rl["cmd_t"], bins=50, range=(-hist_lim, hist_lim), density=True, color=c_rl, alpha=0.45, label="RL Cmd Tilt")
    ax3.set_title(f"Dikey Eksen (Tilt) Motor Komut Yogunlugu (+/-{hist_lim:.2f} deg)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Motor Adim Komutu (derece/kare)", fontsize=10)
    ax3.set_ylabel("Olasilik Yogunlugu", fontsize=10)
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=8.8)

    # PANEL 4: Temel Basarim Gostergeleri (KPI)
    ax4 = fig.add_subplot(gs[2, 0])
    kpis = ["Kilit Orani (%)", "Takip Basarisi (%)", "Pan RMS Kazanci (%)"]

    p_lock_pct = float(np.mean(data_p["locked"]) * 100.0)
    dob_lock_pct = float(np.mean(data_dob["locked"]) * 100.0)
    rl_lock_pct = float(np.mean(data_rl["locked"]) * 100.0)

    p_pan_rms = float(np.sqrt(np.mean(data_p["err_p"] ** 2)))
    dob_pan_rms = float(np.sqrt(np.mean(data_dob["err_p"] ** 2)))
    rl_pan_rms = float(np.sqrt(np.mean(data_rl["err_p"] ** 2)))
    p_tilt_rms = float(np.sqrt(np.mean(data_p["err_t"] ** 2)))
    dob_tilt_rms = float(np.sqrt(np.mean(data_dob["err_t"] ** 2)))
    rl_tilt_rms = float(np.sqrt(np.mean(data_rl["err_t"] ** 2)))

    p_success_pct = float(np.mean(data_p["tot_err"] <= CONFIG.lock.gate_fast_deg) * 100.0)
    dob_success_pct = float(np.mean(data_dob["tot_err"] <= CONFIG.lock.gate_fast_deg) * 100.0)
    rl_success_pct = float(np.mean(data_rl["tot_err"] <= CONFIG.lock.gate_fast_deg) * 100.0)

    dob_pan_impr = ((p_pan_rms - dob_pan_rms) / max(1e-9, p_pan_rms)) * 100.0
    rl_pan_impr = ((p_pan_rms - rl_pan_rms) / max(1e-9, p_pan_rms)) * 100.0

    def _best3(vals, higher_better=True):
        best_idx = int(np.argmax(vals) if higher_better else np.argmin(vals))
        return ("Saf P", "P + DOB", "PPO RL")[best_idx]

    x = np.arange(len(kpis))
    width = 0.25
    vals_p = [p_lock_pct, p_success_pct, 0.0]
    vals_dob = [dob_lock_pct, dob_success_pct, dob_pan_impr]
    vals_rl = [rl_lock_pct, rl_success_pct, rl_pan_impr]
    ax4.bar(x - width, vals_p, width, label="Saf P", color=c_p, alpha=0.85)
    ax4.bar(x, vals_dob, width, label="P + DOB", color=c_dob, alpha=0.85)
    ax4.bar(x + width, vals_rl, width, label="PPO RL", color=c_rl, alpha=0.85)

    ax4.set_xticks(x)
    ax4.set_xticklabels(kpis, fontsize=10, fontweight="bold")
    ax4.set_title("Temel Basarim Gostergeleri (KPI Karsilastirmasi)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Deger (%)", fontsize=10)
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(loc="upper right", fontsize=8.8)
    ax4.axhline(0.0, color="k", lw=0.8)
    min_gain = min(0.0, dob_pan_impr, rl_pan_impr)
    ax4.set_ylim(min(-12.0, min_gain - 10.0), 112.0)

    for i in range(len(kpis)):
        if i == 2:
            ax4.text(i - width, 1.5, "Ref", ha='center', fontsize=8, fontweight='bold', color=c_p)
            def fmt_s(val):
                return f'{val:+.1f}'
        else:
            ax4.text(i - width, vals_p[i] + 2.0, f"{vals_p[i]:.1f}", ha='center', fontsize=8.5, fontweight='bold', color=c_p)
            def fmt_s(val):
                return f'{val:.1f}'
        for offset, val, col in ((0.0, vals_dob[i], c_dob), (width, vals_rl[i], c_rl)):
            y_txt = val + 2.0 if val >= 0 else val - 5.5
            ax4.text(i + offset, y_txt, fmt_s(val), ha='center', fontsize=8.5, fontweight='bold', color=col)

    # PANEL 5: Akademik Ozet Tablosu
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis('off')

    table_data = [
        ["Metrik", "Saf P", "P + DOB", "PPO RL", "Kazanan"],
        ["Mimari", "Tip-1 P", "P + 3k DOB", "15-D Sym RL", "Deterministik / RL"],
        [f"Kilit (<= {CONFIG.lock.gate_slow_deg:.2f}°)", f"%{p_lock_pct:.1f}", f"%{dob_lock_pct:.1f}", f"%{rl_lock_pct:.1f}", _best3((p_lock_pct, dob_lock_pct, rl_lock_pct), True)],
        [f"Takip (<= {CONFIG.lock.gate_fast_deg:.2f}°)", f"%{p_success_pct:.1f}", f"%{dob_success_pct:.1f}", f"%{rl_success_pct:.1f}", _best3((p_success_pct, dob_success_pct, rl_success_pct), True)],
        ["Pan RMS", f"{p_pan_rms:.2f}°", f"{dob_pan_rms:.2f}°", f"{rl_pan_rms:.2f}°", _best3((p_pan_rms, dob_pan_rms, rl_pan_rms), False)],
        ["Tilt RMS", f"{p_tilt_rms:.2f}°", f"{dob_tilt_rms:.2f}°", f"{rl_tilt_rms:.2f}°", _best3((p_tilt_rms, dob_tilt_rms, rl_tilt_rms), False)],
        ["Olu Bolge (Pan)", f"{CONFIG.control.deadband_pan_deg:.3f}°", f"{CONFIG.control.deadband_pan_deg:.3f}°", f"{CONFIG.rl.deadband_pan_deg:.3f}°", "Mekanik Koruma"],
    ]

    col_widths = [0.24, 0.16, 0.16, 0.18, 0.26]
    tbl = ax5.table(
        cellText=table_data,
        colWidths=col_widths,
        loc='center',
        cellLoc='center',
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    tbl.scale(1.0, 1.7)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor('#222222')
            cell.set_text_props(color='white', fontweight='bold', fontsize=8.6)
        else:
            if col == 0:
                cell.set_text_props(fontweight='bold', ha='left')
            elif col == 4:
                cell.set_text_props(fontweight='bold', color='#006600', ha='center')
            else:
                cell.set_text_props(ha='center')
            if row % 2 == 1:
                cell.set_facecolor('#f8f9fa')
            else:
                cell.set_facecolor('#ffffff')

    out_file = FIG_DIR / "python_fig11_p_vs_rl_final_benchmark.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[+] P vs P+DOB vs RL benchmark grafigi olusturuldu: {out_file}")


if __name__ == "__main__":
    generate_plots()
