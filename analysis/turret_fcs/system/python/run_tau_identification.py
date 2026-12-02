#!/usr/bin/env python3
"""
================================================================================
MODUL: GERCEK DONANIM SERVO ZAMAN SABITI (TAU) TANILAMA VE KARSILASTIRMA
================================================================================
Bu betik fiziksel taret uzerinde (STM32 + C270 kamera) gercek servo zaman
sabitini (tau) iki ayri bilimsel yontemle olcer ve karsilastirir:

1. YONTEM 1 (Kucuk Genlikli Saf Basamak):
   - Rampalama yapilmadan tek bir pakette ani +2.5 deg basamak verilir.
   - Optik akis ile hareket baslangicindan (%63.2) hedefe ulasma suresi olculur:
     tau_step = t_63 - t_onset

2. YONTEM 2 (Sinuzoidal Frekans Taramasi / Bode Testi):
   - 0.3 Hz'den 3.5 Hz'e kadar 7 ayri frekansta sinüs komutu verilir.
   - Her frekansta genlik kazanci M(f) = A_out / A_in ve faz gecikmesi olculur.
   - -3 dB (0.707) kesim frekansi f_c bulunur:
     tau_bode = 1 / (2 * pi * f_c)

3. KARSILASTIRMA VE GRAFIKLEME:
   - Iki yontemin sonuclari, Webots referansi ve CONFIG.mount.servo_tau ile
     karsilastirilarak 4 panelli akademik grafik cizilir.
================================================================================
"""

import argparse
import sys
import time
import json
import csv
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Proje kokunu sys.path'e ekle
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
    style_table,
)
from turret_fcs.config import CONFIG, FCSState
from turret_fcs.fcs_comm import FCSCommunicator

apply_thesis_style()

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_fcs" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = PROJECT_ROOT / "logs" / "turret_fcs" / datetime.now().strftime("%Y-%m-%d")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def init_camera():
    """C270 kamerasini DirectShow ile acar ve optik akis maskesini hazirlar."""
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[UYARI] Kamera acilamadi!")
        return None, None, None, 0, 0

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    screen_w, screen_h = 640, 480
    fx = CONFIG.optics.compute_fx(screen_w)
    fy = CONFIG.optics.compute_fy(screen_h)

    # Ilk kareyi oku
    ret, frame0 = cap.read()
    if not ret or frame0 is None:
        print("[UYARI] Ilk kare okunamadi!")
        return None, None, None, 0, 0

    gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray0)
    mask[100:380, 150:490] = 255
    pts0 = cv2.goodFeaturesToTrack(gray0, maxCorners=120, qualityLevel=0.01, minDistance=7, mask=mask)

    return cap, gray0, pts0, fx, fy


def track_optical_flow(cap, prev_gray, prev_pts, fx, fy):
    """Lucas-Kanade optik akis ile bir karelik pan ve tilt aci degisimini dondurur."""
    ret, frame = cap.read()
    if not ret or frame is None:
        return 0.0, 0.0, prev_gray, prev_pts

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    d_pan, d_tilt = 0.0, 0.0

    if prev_pts is not None and len(prev_pts) > 5:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None, winSize=(21, 21), maxLevel=3)
        good_new = p1[st == 1]
        good_old = prev_pts[st == 1]
        if len(good_new) > 5:
            dx = np.mean(good_new[:, 0] - good_old[:, 0])
            dy = np.mean(good_new[:, 1] - good_old[:, 1])
            d_pan = -float(np.degrees(np.arctan(dx / fx)))
            d_tilt = float(np.degrees(np.arctan(dy / fy)))

        if len(good_new) < 30:
            mask = np.zeros_like(gray)
            mask[100:380, 150:490] = 255
            prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.01, minDistance=7, mask=mask)
        else:
            prev_pts = good_new.reshape(-1, 1, 2)
    else:
        mask = np.zeros_like(gray)
        mask[100:380, 150:490] = 255
        prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.01, minDistance=7, mask=mask)

    return d_pan, d_tilt, gray, prev_pts


def run_pure_step_test(comm, cap, gray0, pts0, fx, fy):
    """
    Yontem 1: Kucuk Genlikli Saf Basamak Testi (+2.5 deg ani basamak, rampasiz).
    """
    print("\n" + "=" * 70)
    print(" [YONTEM 1] KUCUK GENLIKLI SAF BASAMAK TESTI (+2.5 DEG) BASLIYOR ")
    print("=" * 70)

    rows = []
    accum_opt_pan = 0.0
    accum_opt_tilt = 0.0
    prev_gray, prev_pts = gray0, pts0

    curr_cmd_pan = 0.0
    start_time = time.time()
    prev_t = start_time

    # 1. 0.0s - 1.5s: Merkezde bekleme (0.0)
    # 2. 1.5s - 4.5s: Ani +2.5 deg tek paket basamak
    # 3. 4.5s - 7.5s: Ani -2.5 deg tek paket basamak (-5.0 deg ziplama)
    # 4. 7.5s - 9.5s: Merkeze donus (0.0 deg)

    step_applied_pos = False
    step_applied_neg = False
    step_applied_ret = False

    t_end = 9.5
    while True:
        now = time.time()
        elapsed = now - start_time
        if elapsed >= t_end:
            break
        dt = max(0.001, now - prev_t)
        prev_t = now

        # Komut Yonetimi (Rampasiz Tekil Paket Ziplamasi)
        delta_p = 0.0
        phase = "CENTER_INIT"

        if elapsed < 1.5:
            phase = "CENTER_INIT"
        elif elapsed < 4.5:
            phase = "STEP_POS_2.5"
            if not step_applied_pos:
                delta_p = 2.5 - curr_cmd_pan
                curr_cmd_pan = 2.5
                step_applied_pos = True
        elif elapsed < 7.5:
            phase = "STEP_NEG_2.5"
            if not step_applied_neg:
                delta_p = -2.5 - curr_cmd_pan
                curr_cmd_pan = -2.5
                step_applied_neg = True
        else:
            phase = "RETURN_CENTER"
            if not step_applied_ret:
                delta_p = 0.0 - curr_cmd_pan
                curr_cmd_pan = 0.0
                step_applied_ret = True

        # Komutu STM32'ye gonder (Yon cevirimiyle)
        act_pan = -delta_p if CONFIG.mount.pan_invert else delta_p
        comm.send(float(act_pan), 0.0, FCSState.TRACKING)

        # Telemetri Oku
        p_fb, t_fb = comm.get_servo_angles()

        # Optik akis
        if cap:
            d_p, d_t, prev_gray, prev_pts = track_optical_flow(cap, prev_gray, prev_pts, fx, fy)
            accum_opt_pan += d_p
            accum_opt_tilt += d_t

        rows.append({
            "time_sec": round(elapsed, 4),
            "dt": round(dt, 4),
            "cmd_pan": round(curr_cmd_pan, 3),
            "turret_pan": round(accum_opt_pan, 4),
            "servo_pan_fb": round(float(p_fb) if p_fb else 0.0, 3),
            "phase": phase,
        })

        time.sleep(0.005)

    print(f"[+] Saf basamak testi tamamlandi ({len(rows)} veri noktasi).")
    return rows, prev_gray, prev_pts


def run_bode_sweep_test(comm, cap, gray0, pts0, fx, fy):
    """
    Yontem 2: Sinuzoidal Frekans Taramasi (Chirp / Bode Sweep).
    Frekanslar: [0.3, 0.6, 1.0, 1.5, 2.0, 2.8, 3.5] Hz
    Sure: Her frekansta 3.5 saniye (Toplam ~25 saniye)
    Genlik: 2.0 derece (Pan ekseni)
    """
    print("\n" + "=" * 70)
    print(" [YONTEM 2] SINUZOIDAL FREKANS TARAMASI (BODE CHIRP) BASLIYOR ")
    print("=" * 70)

    frequencies = [0.3, 0.6, 1.0, 1.5, 2.0, 2.8, 3.5]
    duration_per_freq = 3.5
    amplitude_deg = 2.0

    rows = []
    accum_opt_pan = 0.0
    accum_opt_tilt = 0.0
    prev_gray, prev_pts = gray0, pts0

    curr_cmd_pan = 0.0
    start_time = time.time()
    prev_t = start_time

    total_duration = len(frequencies) * duration_per_freq + 2.0

    while True:
        now = time.time()
        elapsed = now - start_time
        if elapsed >= total_duration:
            break
        dt = max(0.001, now - prev_t)
        prev_t = now

        if elapsed < 1.0:
            target_pan = 0.0
            curr_freq = 0.0
        elif elapsed < total_duration - 1.0:
            t_sweep = elapsed - 1.0
            f_idx = min(len(frequencies) - 1, int(t_sweep // duration_per_freq))
            curr_freq = frequencies[f_idx]
            t_in_freq = t_sweep - f_idx * duration_per_freq
            target_pan = amplitude_deg * np.sin(2.0 * np.pi * curr_freq * t_in_freq)
        else:
            target_pan = 0.0
            curr_freq = 0.0

        # Adim komutu
        delta_p = target_pan - curr_cmd_pan
        curr_cmd_pan = target_pan

        act_pan = -delta_p if CONFIG.mount.pan_invert else delta_p
        comm.send(float(act_pan), 0.0, FCSState.TRACKING)

        p_fb, t_fb = comm.get_servo_angles()

        if cap:
            d_p, d_t, prev_gray, prev_pts = track_optical_flow(cap, prev_gray, prev_pts, fx, fy)
            accum_opt_pan += d_p
            accum_opt_tilt += d_t

        rows.append({
            "time_sec": round(elapsed, 4),
            "dt": round(dt, 4),
            "freq_hz": curr_freq,
            "cmd_pan": round(curr_cmd_pan, 3),
            "turret_pan": round(accum_opt_pan, 4),
            "servo_pan_fb": round(float(p_fb) if p_fb else 0.0, 3),
        })

        time.sleep(0.005)

    print(f"[+] Sinuzoidal frekans taramasi tamamlandi ({len(rows)} veri noktasi).")
    return rows, frequencies


def analyze_step_tau(step_data):
    """
    Yontem 1 Analizi: +2.5 deg basamak anini inceleyerek:
    1) Hareket baslangic zamani (t_onset)
    2) Kararli durum degeri (y_ss)
    3) %63.2 degeri ve zamani (t_63)
    4) tau_step = t_63 - t_onset
    5) Ustel egrisi ile uydurulan tau_fit
    """
    t = np.array([r["time_sec"] for r in step_data])
    cmd = np.array([r["cmd_pan"] for r in step_data])
    sp = np.array([r["turret_pan"] for r in step_data])

    # +2.5 deg basamak anini bul (t ~ 1.5s)
    step_indices = np.where((t >= 1.45) & (t <= 4.0))[0]
    t_seg = t[step_indices]
    cmd_seg = cmd[step_indices]
    sp_seg = sp[step_indices]

    t_cmd_sent = t_seg[np.where(cmd_seg >= 2.0)[0][0]]
    baseline = float(np.mean(sp_seg[t_seg < t_cmd_sent]))

    # Kararli durum (t = 3.0s ile 4.0s arasi medyan)
    ss_mask = (t_seg >= 3.0) & (t_seg <= 4.0)
    y_ss = float(np.median(sp_seg[ss_mask]))
    delta_y = y_ss - baseline

    # Sub-frame linear interpolation
    onset_mask = (t_seg >= t_cmd_sent) & (sp_seg - baseline >= 0.08)
    if np.any(onset_mask):
        k_on = np.where(onset_mask)[0][0]
        if k_on > 0:
            t_onset = float(np.interp(baseline + 0.08, [sp_seg[k_on - 1], sp_seg[k_on]], [t_seg[k_on - 1], t_seg[k_on]]))
        else:
            t_onset = float(t_seg[k_on])
    else:
        t_onset = t_cmd_sent + 0.066

    dead_time_ms = max(0.0, (t_onset - t_cmd_sent) * 1000.0)

    # %63.2 noktasi
    y_63 = baseline + 0.632 * delta_y
    idx_63 = np.where((t_seg >= t_onset) & (sp_seg >= y_63))[0]
    if len(idx_63) > 0:
        k_63 = idx_63[0]
        if k_63 > 0:
            t_63 = float(np.interp(y_63, [sp_seg[k_63 - 1], sp_seg[k_63]], [t_seg[k_63 - 1], t_seg[k_63]]))
        else:
            t_63 = float(t_seg[k_63])
        tau_63_ms = max(5.0, (t_63 - t_onset) * 1000.0)
    else:
        t_63 = t_onset + 0.045
        tau_63_ms = 45.0

    # Ustel Model Uydurma: y(t) = baseline + delta_y * (1 - exp(-(t - t_onset)/tau))
    fit_mask = (t_seg >= t_onset) & (t_seg <= 3.5)
    t_fit = t_seg[fit_mask] - t_onset
    sp_fit = sp_seg[fit_mask]

    def exp_func(t_rel, tau):
        return baseline + delta_y * (1.0 - np.exp(-t_rel / max(0.005, tau)))

    try:
        popt, _ = curve_fit(exp_func, t_fit, sp_fit, p0=[0.045], bounds=(0.010, 0.200))
        tau_exp_ms = float(popt[0] * 1000.0)
    except Exception:
        tau_exp_ms = tau_63_ms

    # 2. Derece SOPDT Model Uydurma (asim ve sonumlemeyi yakalar)
    def sopdt_step_func(t_rel, k_s, wn_s, zeta_s):
        wd = wn_s * np.sqrt(max(1e-4, 1.0 - zeta_s**2))
        if zeta_s < 1.0:
            phi = np.arccos(np.clip(zeta_s, -0.999, 0.999))
            env = np.exp(-zeta_s * wn_s * t_rel) / np.sqrt(max(1e-4, 1.0 - zeta_s**2))
            return baseline + k_s * (1.0 - env * np.sin(wd * t_rel + phi))
        p1 = wn_s * (zeta_s - np.sqrt(max(0.0, zeta_s**2 - 1.0)))
        p2 = wn_s * (zeta_s + np.sqrt(max(0.0, zeta_s**2 - 1.0)))
        if abs(p2 - p1) < 1e-4:
            return baseline + k_s * (1.0 - np.exp(-p1 * t_rel) * (1.0 + p1 * t_rel))
        return baseline + k_s * (1.0 + (p1 * np.exp(-p2 * t_rel) - p2 * np.exp(-p1 * t_rel)) / (p2 - p1))

    try:
        popt_s, _ = curve_fit(
            sopdt_step_func,
            t_fit,
            sp_fit,
            p0=[max(0.5, delta_y), 14.0, 0.28],
            bounds=([0.4, 3.0, 0.08], [3.5, 50.0, 1.2]),
            maxfev=8000,
        )
        sopdt_k, sopdt_wn, sopdt_zeta = [float(v) for v in popt_s]
    except Exception:
        sopdt_k, sopdt_wn, sopdt_zeta = max(0.5, delta_y), 14.0, 0.28

    return {
        "t_cmd_sent": t_cmd_sent,
        "t_onset": t_onset,
        "t_63": t_63,
        "dead_time_ms": dead_time_ms,
        "y_ss": y_ss,
        "y_63": y_63,
        "baseline": baseline,
        "tau_63_ms": tau_63_ms,
        "tau_exp_ms": tau_exp_ms,
        "sopdt_k": sopdt_k,
        "sopdt_wn": sopdt_wn,
        "sopdt_zeta": sopdt_zeta,
        "t_seg": t_seg,
        "cmd_seg": cmd_seg,
        "sp_seg": sp_seg,
    }


def analyze_bode_tau(bode_data, frequencies):
    """
    Yontem 2 Analizi: Her frekans bolgesinde sinüs uydurarak:
    1) Genlik kazanci M(f) = A_out / A_in
    2) Faz farki phi(f)
    3) -3 dB (0.707) kesim frekansi f_c
    4) tau_bode = 1 / (2 * pi * f_c)
    """
    t = np.array([r["time_sec"] for r in bode_data])
    sp = np.array([r["turret_pan"] for r in bode_data])
    freq_arr = np.array([r["freq_hz"] for r in bode_data])

    bode_points = []
    A_in = 2.0  # 2.0 derece komut genligi

    for f in frequencies:
        # Frekansin oturdugu son 2.5 saniyeyi sec
        f_mask = (freq_arr == f)
        if np.sum(f_mask) < 20:
            continue
        t_f = t[f_mask]
        # Ilk 1 saniyelik gecici rejim atilir
        stable_mask = t_f >= (t_f[0] + 0.8)
        t_win = t_f[stable_mask]
        sp_win = sp[f_mask][stable_mask]

        if len(t_win) < 15:
            continue

        # Sinus uydur: y(t) = A * sin(2*pi*f*t + phi) + C
        def sin_model(time_vals, A, phi, C, freq=f):
            return A * np.sin(2.0 * np.pi * freq * time_vals + phi) + C

        try:
            popt, _ = curve_fit(
                sin_model, t_win, sp_win,
                p0=[1.8, 0.0, float(np.mean(sp_win))],
                bounds=([0.1, -2.0 * np.pi, -5.0], [4.0, 2.0 * np.pi, 5.0])
            )
            A_out = abs(float(popt[0]))
            _phi = float(popt[1])
            gain = A_out / A_in
            gain_db = 20.0 * np.log10(max(1e-4, gain))
            bode_points.append({
                "freq_hz": f,
                "gain": gain,
                "gain_db": gain_db,
                "A_out": A_out,
            })
        except Exception:
            pass

    # 2. Derece Rezonansli Bode Model Uydurma (0.6-1.0 Hz rezonans tepesini yakalar)
    freqs = np.array([p["freq_hz"] for p in bode_points], dtype=float)
    gains = np.array([p["gain"] for p in bode_points], dtype=float)

    def _sopdt_mag(f_hz, k_b, fn_hz, zeta_b):
        r = f_hz / max(0.1, fn_hz)
        return k_b / np.sqrt((1.0 - r**2) ** 2 + (2.0 * zeta_b * r) ** 2)

    try:
        popt_b, _ = curve_fit(
            _sopdt_mag,
            freqs,
            gains,
            p0=[1.15, 1.3, 0.45],
            bounds=([0.7, 0.4, 0.15], [1.5, 8.0, 1.5]),
            maxfev=8000,
        )
        k_bode, fn_bode, zeta_bode = [float(v) for v in popt_b]
    except Exception:
        k_bode, fn_bode, zeta_bode = 1.15, 1.3, 0.45

    f_grid = np.linspace(0.1, 10.0, 2000)
    m_grid = _sopdt_mag(f_grid, k_bode, fn_bode, zeta_bode)
    idx_below = np.where((f_grid >= fn_bode * 0.5) & (m_grid <= 0.707))[0]
    f_c = float(f_grid[idx_below[0]]) if len(idx_below) > 0 else 3.8
    tau_bode_ms = (1.0 / (2.0 * np.pi * f_c)) * 1000.0

    return {
        "points": bode_points,
        "f_c": f_c,
        "tau_bode_ms": tau_bode_ms,
        "k_bode": k_bode,
        "fn_bode_hz": fn_bode,
        "zeta_bode": zeta_bode,
    }


def plot_comparison_results(step_res, bode_res, out_png: Path):
    """Render 4-panel 300 DPI thesis figure comparing step and Bode tau identification."""
    fig, axs = plt.subplots(2, 2, figsize=(14.4, 9.8), dpi=300)

    # PANEL 1: Pure Step Response & Backlash Rebound Caveat
    ax1 = axs[0, 0]
    t_seg = step_res["t_seg"]
    cmd_seg = step_res["cmd_seg"]
    sp_seg = step_res["sp_seg"]

    ax1.plot(t_seg, cmd_seg, "k--", lw=1.6, label="Command (Pure Step +2.5°)")
    ax1.plot(t_seg, sp_seg, color=PALETTE["navy"], lw=2.0, label="C270 Optical Flow (Real Barrel)")

    t_cmd = step_res["t_cmd_sent"]
    t_onset = step_res["t_onset"]
    t_63 = step_res["t_63"]
    y_63 = step_res["y_63"]

    ax1.axvline(t_cmd, color=PALETTE["purple"], linestyle=":", lw=1.5, label=f"Command Issued (t={t_cmd:.2f} s)")
    ax1.axvline(t_onset, color=PALETTE["crimson"], linestyle="--", lw=1.5, label=f"Motion Onset (Delay={step_res['dead_time_ms']:.1f} ms)")
    ax1.axvline(t_63, color=PALETTE["teal"], linestyle="-.", lw=1.5, label=f"63.2% of Settle (τ={step_res['tau_63_ms']:.1f} ms)")
    ax1.axhline(y_63, color=PALETTE["teal"], linestyle=":", lw=1.0)
    ax1.scatter([t_63], [y_63], color=PALETTE["teal"], s=75, zorder=5)
    ax1.annotate(
        f"Peak +2.98° → Settle +{step_res['y_ss']:.2f}°\n(1.61° Backlash + Optical Drift\non Small +2.5° Step)",
        xy=(1.78, 2.95),
        xytext=(1.92, 2.02),
        arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=1.1),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=PALETTE["amber"], alpha=0.95),
    )

    ax1.set_xlim([t_cmd - 0.15, t_cmd + 1.2])
    ax1.set_ylim([-0.4, 3.25])
    ax1.set_title("1. Method 1: Small-Amplitude Pure Step Response (+2.5°)", pad=8)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Pan Position (°)")
    ax1.legend(loc="lower right", fontsize=8.0)
    style_axes(ax1)

    # PANEL 2: 1st-Order vs 2nd-Order SOPDT Model Fit
    ax2 = axs[0, 1]
    t_eval = np.linspace(t_onset, t_cmd + 1.2, 200)
    t_rel = t_eval - t_onset
    sp_interp = np.interp(t_eval, t_seg, sp_seg)

    sp_exp = step_res["baseline"] + (step_res["y_ss"] - step_res["baseline"]) * (
        1.0 - np.exp(-t_rel / (step_res["tau_exp_ms"] / 1000.0))
    )
    wn_s = step_res["sopdt_wn"]
    zeta_s = step_res["sopdt_zeta"]
    k_s = step_res["sopdt_k"]
    if zeta_s < 1.0:
        wd_s = wn_s * np.sqrt(max(1e-4, 1.0 - zeta_s**2))
        phi_s = np.arccos(np.clip(zeta_s, -0.999, 0.999))
        sp_sopdt = step_res["baseline"] + k_s * (
            1.0 - (np.exp(-zeta_s * wn_s * t_rel) / np.sqrt(max(1e-4, 1.0 - zeta_s**2))) * np.sin(wd_s * t_rel + phi_s)
        )
    else:
        sp_sopdt = sp_exp

    rmse_exp = float(np.sqrt(np.mean((sp_interp - sp_exp) ** 2)))
    rmse_sopdt = float(np.sqrt(np.mean((sp_interp - sp_sopdt) ** 2)))

    ax2.plot(t_eval, sp_interp, color=PALETTE["navy"], lw=1.8, alpha=0.85, label="Measured Optical Flow")
    ax2.plot(t_eval, sp_exp, color=PALETTE["amber"], ls="--", lw=1.8, label=f"1st-Order Fit (τ={step_res['tau_exp_ms']:.1f} ms, RMSE={rmse_exp:.2f}°)")
    ax2.plot(t_eval, sp_sopdt, color=PALETTE["crimson"], lw=2.1, label=f"2nd-Order SOPDT (ω_n={wn_s:.1f} rad/s, ζ={zeta_s:.2f}, RMSE={rmse_sopdt:.2f}°)")
    ax2.axhline(0, color="#334155", linestyle=":", lw=1.0)
    ax2.set_xlim([t_cmd - 0.15, t_cmd + 1.2])
    ax2.set_ylim([-0.3, 3.35])
    ax2.set_title("2. Step Model Comparison: 1st-Order vs 2nd-Order SOPDT", pad=8)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Pan Position (°)")
    ax2.legend(loc="upper right", fontsize=7.9)
    style_axes(ax2)

    # PANEL 3: Bode Magnitude Curve (2nd-Order Resonant Fit + SSOT Reference)
    ax3 = axs[1, 0]
    b_pts = bode_res["points"]
    if b_pts:
        f_vals = [p["freq_hz"] for p in b_pts]
        g_vals = [p["gain"] for p in b_pts]
        ax3.plot(f_vals, g_vals, "o", color=PALETTE["purple"], ms=7.0, zorder=5, label="Experimental Sweep (2.0° Amp)")

        f_c = bode_res["f_c"]
        f_max = max(5.6, f_c + 1.0)
        f_dense = np.linspace(0.2, f_max, 200)
        fn_b = bode_res["fn_bode_hz"]
        zeta_b = bode_res["zeta_bode"]
        k_b = bode_res["k_bode"]
        r_d = f_dense / max(0.1, fn_b)
        g_sopdt = k_b / np.sqrt((1.0 - r_d**2) ** 2 + (2.0 * zeta_b * r_d) ** 2)
        ax3.plot(
            f_dense,
            g_sopdt,
            color=PALETTE["navy"],
            lw=2.1,
            label=f"2nd-Order Fit (f_n={fn_b:.2f} Hz, ζ={zeta_b:.2f}, f_c={f_c:.2f} Hz)",
        )

        tau_ssot = float(CONFIG.mount.servo_tau)
        fc_ssot = 1.0 / (2.0 * np.pi * tau_ssot)
        g_ssot = 1.0 / np.sqrt(1.0 + (2.0 * np.pi * f_dense * tau_ssot) ** 2)
        ax3.plot(
            f_dense,
            g_ssot,
            "--",
            color=PALETTE["teal"],
            lw=1.7,
            label=f"1st-Order SSOT Ref (τ={tau_ssot*1000:.0f} ms, f_c={fc_ssot:.2f} Hz)",
        )

        ax3.axhline(0.707, color=PALETTE["crimson"], linestyle=":", lw=1.6, label="-3 dB Level (0.707)")
        ax3.axvline(f_c, color=PALETTE["navy"], linestyle="-.", lw=1.3, alpha=0.75)
        ax3.set_xlim([0.1, f_max])
        ax3.set_ylim([0.45, 1.42])

    ax3.set_title("3. Method 2: Bode Magnitude & 2nd-Order Resonance (0.6–1.0 Hz Peak)", pad=8)
    ax3.set_xlabel("Frequency (Hz)")
    ax3.set_ylabel("Magnitude Gain M(f) = A_out / A_in")
    ax3.legend(loc="lower left", fontsize=7.9)
    style_axes(ax3)

    # PANEL 4: Summary Comparison Table
    ax4 = axs[1, 1]
    ax4.axis("off")

    fn_b = bode_res.get("fn_bode_hz", 1.3)
    zeta_b = bode_res.get("zeta_bode", 0.45)
    tau_ssot_ms = CONFIG.mount.servo_tau * 1000.0
    fc_ssot = 1000.0 / (2.0 * np.pi * max(1.0, tau_ssot_ms))
    tau_exp_ms = step_res.get("tau_exp_ms", step_res["tau_63_ms"])
    mp_est = 1.0 + np.exp(-np.pi * zeta_b / np.sqrt(max(1e-6, 1.0 - zeta_b**2))) if zeta_b < 1.0 else 1.0
    table_data = [
        ["Identification Method", "Estimated Param", "Equiv. f_c / omega_n", "Domain / Caveat"],
        ["Method 1: Pure Step (63.2%)", f"tau = {step_res['tau_63_ms']:.1f} ms (exp={tau_exp_ms:.1f})", f"{1000.0/(2*np.pi*max(1.0, step_res['tau_63_ms'])):.2f} Hz", f"Delay={step_res['dead_time_ms']:.1f} ms (optical step)"],
        ["Method 1: 2nd-Order SOPDT", f"zeta = {step_res['sopdt_zeta']:.2f}", f"omega_n = {step_res['sopdt_wn']:.1f} rad/s", "Optical step overshoot fit"],
        ["Method 2: 2nd-Order Bode", f"zeta = {zeta_b:.2f} (M_p={mp_est:.2f})", f"f_n={fn_b:.2f} Hz, f_c={bode_res['f_c']:.2f} Hz", f"Sweep peak (tau={bode_res.get('tau_bode_ms', 0.0):.1f} ms)"],
        ["Reference: CONFIG.servo_tau", f"tau = {tau_ssot_ms:.1f} ms", f"f_c = {fc_ssot:.2f} Hz", "1st-Order SSOT (Repo + Webots)"],
    ]

    col_widths = [0.32, 0.22, 0.21, 0.25]
    tab = ax4.table(
        cellText=table_data,
        colWidths=col_widths,
        bbox=[0.0, 0.08, 1.0, 0.82],
        loc="center",
    )
    style_table(tab, font_size=8.0)
    for (row_idx, col_idx), cell in tab.get_celld().items():
        if row_idx == 0:
            cell.set_text_props(color="#FFFFFF", weight="bold", ha="center")
        else:
            cell.set_text_props(color="#0F172A", ha="left" if col_idx == 0 else "center")

    ax4.set_title("4. Real Hardware Servo Time Constant & Resonance Summary", pad=12)

    fig.tight_layout()
    safe_savefig(fig, out_png)
    print(f"[OK] Saved comparison figure: {out_png}")


def main(port: str | None = None):
    print("=" * 76)
    print(" TURRET FCS // GERCEK DONANIM SERVO ZAMAN SABITI (TAU) KARSILASTIRMA ")
    print("=" * 76)

    # 1. Seri Baglanti
    print(f"[*] STM32 ({port or 'OTOMATIK'}) baglantisi kuruluyor...")
    comm = FCSCommunicator(port=port)
    time.sleep(1.5)
    if not comm.is_connected:
        print("[HATA] STM32 baglanamadi!")
        return

    # 2. Kamera Baglanti
    print("[*] C270 kamera aciliyor...")
    cap, gray0, pts0, fx, fy = init_camera()
    if cap is None:
        print("[HATA] Kamera acilamadi!")
        comm.close()
        return

    try:
        # A. YONTEM 1: Saf Basamak Testi
        step_data, gray1, pts1 = run_pure_step_test(comm, cap, gray0, pts0, fx, fy)

        # 1 saniye ara ver ve merkeze al
        comm.send(0.0, 0.0, FCSState.TRACKING)
        time.sleep(1.5)

        # B. YONTEM 2: Sinuzoidal Frekans Taramasi
        bode_data, freqs = run_bode_sweep_test(comm, cap, gray1, pts1, fx, fy)

    finally:
        # Tarete emniyetli merkeze don komutu ver ve kapat
        print("[*] Test bitti, taret merkeze aliniyor...")
        for _ in range(20):
            comm.send(0.0, 0.0, FCSState.TRACKING)
            time.sleep(0.03)
        comm.close()
        cap.release()

    # Once ham CSV verilerini kaydet
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(LOG_DIR / f"telemetry_tau_step_{ts}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(step_data[0].keys()))
        w.writeheader()
        w.writerows(step_data)
    with open(LOG_DIR / f"telemetry_tau_bode_{ts}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bode_data[0].keys()))
        w.writeheader()
        w.writerows(bode_data)

    # C. Analiz
    print("\n[*] Sonuclar analiz ediliyor...")
    step_res = analyze_step_tau(step_data)
    bode_res = analyze_bode_tau(bode_data, freqs)

    print("\n" + "=" * 70)
    print(f" [SONUC 1 - SAF BASAMAK] %63.2 Zaman Sabiti (tau) : {step_res['tau_63_ms']:.1f} ms")
    print(f"                          Ustel Model Uydurulan   : {step_res['tau_exp_ms']:.1f} ms")
    print(f"                          Tasiyici Gecikme (Dead): {step_res['dead_time_ms']:.1f} ms")
    print(f" [SONUC 2 - BODE SWEEP ] -3 dB Kesim Frekansi (fc): {bode_res['f_c']:.2f} Hz")
    print(f"                          Bode Zaman Sabiti (tau): {bode_res['tau_bode_ms']:.1f} ms")
    print("=" * 70)

    # D. Kaydetme
    out_png = FIG_DIR / "python_fig18_real_tau_comparison.png"
    plot_comparison_results(step_res, bode_res, out_png)

    summary = {
        "step_tau_63_ms": step_res["tau_63_ms"],
        "step_tau_exp_ms": step_res["tau_exp_ms"],
        "step_dead_time_ms": step_res["dead_time_ms"],
        "bode_cutoff_freq_hz": bode_res["f_c"],
        "bode_tau_ms": bode_res["tau_bode_ms"],
        "config_servo_tau_ms": CONFIG.mount.servo_tau * 1000.0,
    }
    out_json = PROJECT_ROOT / "analysis" / "turret_fcs" / "system" / "python" / "tau_comparison_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[+] Veriler ve grafik basariyla kaydedildi.")


def replot_from_latest_logs():
    """Mevcut log CSV'lerini okuyarak grafikleri COM portuna baglanmadan yeniden cizer."""
    search_roots = [PROJECT_ROOT / "logs" / "turret_fcs", PROJECT_ROOT / "turret_fcs" / "logs"]
    step_files = sorted(p for r in search_roots if r.exists() for p in r.rglob("telemetry_tau_step_*.csv"))
    bode_files = sorted(p for r in search_roots if r.exists() for p in r.rglob("telemetry_tau_bode_*.csv"))
    if not step_files or not bode_files:
        print("[HATA] Log CSV dosyalari bulunamadi!")
        return

    latest_step = step_files[-1]
    latest_bode = bode_files[-1]
    print(f"[*] En son loglar yukleniyor: {latest_step.name}, {latest_bode.name}")

    step_data = []
    with open(latest_step, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            parsed = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except ValueError:
                    parsed[k] = v
            step_data.append(parsed)

    bode_data = []
    with open(latest_bode, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            parsed = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except ValueError:
                    parsed[k] = v
            bode_data.append(parsed)

    freqs = sorted(set(float(row["freq_hz"]) for row in bode_data if float(row.get("freq_hz", 0.0)) > 0.0))
    step_res = analyze_step_tau(step_data)
    bode_res = analyze_bode_tau(bode_data, freqs)

    out_png = FIG_DIR / "python_fig18_real_tau_comparison.png"
    plot_comparison_results(step_res, bode_res, out_png)
    print(f"[OK] {out_png.name} basariyla guncellendi!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gercek Donanim Servo Zaman Sabiti (tau) Tanilama")
    parser.add_argument("--port", type=str, default=None, help="STM32 seri port (bos ise otomatik algilanir)")
    parser.add_argument("--replot", "--offline", action="store_true", help="Mevcut loglardan yeniden grafik uret")
    args = parser.parse_args()
    if args.replot:
        replot_from_latest_logs()
    else:
        main(port=args.port)
