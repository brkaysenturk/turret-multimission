#!/usr/bin/env python3
"""
================================================================================
MODUL: TURRET FCS OTONOM DEVRIYE KAYIT VE KINEMATIK ANALIZ ARACI
================================================================================
Kaydedilmis devriye telemetri gunluklerini (`logs/telemetry_test_*.csv`) analiz
ederek asagidaki grafikleri cizer:
1. 2B Hava Sahasi Tarama Deseni (Pan vs Tilt)
2. Acisal Konum Zaman Serisi (Bekleme -> Merkeze Donus -> Sekiz Tarama)
3. Acisal Hiz Profilleri (Puruzsuzluk ve Hiz Limiti Kontrolu)
4. Acisal Ivme ve Sarsim (Jerk) Analizi (300 g Namlu Ataleti)
================================================================================
"""

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
)
from turret_fcs.config import CONFIG  # noqa: E402

apply_thesis_style()

COLOR_PAN = PALETTE["navy"]
COLOR_TILT = PALETTE["crimson"]


def find_latest_log():
    patterns = [
        str(REPO_ROOT / "logs" / "turret_fcs" / "**" / "telemetry_test_*.csv"),
        str(REPO_ROOT / "logs" / "turret_fcs" / "telemetry_test_*.csv"),
        str(REPO_ROOT / "turret_fcs" / "logs" / "**" / "telemetry_test_*.csv"),
        str(REPO_ROOT / "turret_fcs" / "logs" / "telemetry_test_*.csv"),
        str(REPO_ROOT / "logs" / "telemetry_test_*.csv"),
    ]
    all_files = []
    for p in patterns:
        all_files.extend(
            f
            for f in glob.glob(p, recursive=True)
            if not f.endswith("_events.csv") and "consolidated_runs_summary" not in f
        )
    if not all_files:
        return None

    def _patrol_score(fp):
        cnt = 0
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for row in csv.DictReader(f):
                    st = row.get("patrol_status", "").upper()
                    if any(tok in st for tok in ("SCAN", "RETURN", "HOLD", "PATROL")):
                        cnt += 1
        except OSError:
            pass
        return (cnt, os.path.getctime(fp))

    return max(all_files, key=_patrol_score)


def safe_float(val, default=0.0):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def load_patrol_data(filepath):
    if not os.path.isfile(filepath):
        print(f"[ERROR] File not found: {filepath}")
        sys.exit(1)

    with open(filepath, mode="r", encoding="utf-8", errors="ignore") as f:
        reader = list(csv.DictReader(f))

    if not reader:
        print("[ERROR] Log file is empty!")
        sys.exit(1)

    t, cmd_p, cmd_t, turret_p, turret_t, det, status = [], [], [], [], [], [], []
    cum_p = 0.0
    cum_t = 0.0

    for r in reader:
        time_s = safe_float(r.get("time_sec"))
        cp = safe_float(r.get("cmd_pan"))
        ct = safe_float(r.get("cmd_tilt"))
        d = int(safe_float(r.get("target_detected")))
        st = r.get("patrol_status", "STANDBY")

        tp_val = r.get("turret_pan")
        tt_val = r.get("turret_tilt")

        if tp_val is not None and tt_val is not None:
            tp = safe_float(tp_val)
            tt = safe_float(tt_val)
        else:
            cum_p += cp
            cum_t += ct
            tp = cum_p
            tt = cum_t

        t.append(time_s)
        cmd_p.append(cp)
        cmd_t.append(ct)
        turret_p.append(tp)
        turret_t.append(tt)
        det.append(d)
        status.append(st)

    return (
        np.array(t),
        np.array(cmd_p),
        np.array(cmd_t),
        np.array(turret_p),
        np.array(turret_t),
        np.array(det),
        status,
    )


def analyze_and_plot(filepath):
    from scipy.signal import savgol_filter

    print("=" * 78)
    print(f" TURRET FCS PATROL TELEMETRY & KINEMATIC ANALYSIS: {os.path.basename(filepath)}")
    print("=" * 78)

    t, cmd_p, cmd_t, pose_p, pose_t, det, status = load_patrol_data(filepath)

    patrol_flags = [
        any(tok in str(st).upper() for tok in ("SCAN", "RETURN", "HOLD", "PATROL"))
        for st in status
    ]
    segments = []
    cur = []
    for idx_r, is_pat in enumerate(patrol_flags):
        if is_pat and (not cur or (0.0 < (t[idx_r] - t[cur[-1]]) <= 0.35)):
            cur.append(idx_r)
        else:
            if cur:
                segments.append(cur)
            cur = [idx_r] if is_pat else []
    if cur:
        segments.append(cur)
    if segments:
        best_seg = max(segments, key=len)
        if len(best_seg) >= 20:
            t = t[best_seg]
            pose_p = pose_p[best_seg]
            pose_t = pose_t[best_seg]

    if len(pose_p) > 0 and np.median(pose_p) > 45.0:
        pose_p = pose_p - 90.0
    if len(pose_t) > 0 and np.median(pose_t) > 45.0:
        pose_t = pose_t - 90.0

    N = len(t)
    duration = t[-1] - t[0] if N > 1 else 0.0
    dt_arr = np.diff(t)
    avg_dt = float(np.median(dt_arr[dt_arr > 0])) if np.any(dt_arr > 0) else 0.033
    avg_fps = (1.0 / avg_dt) if avg_dt > 0 else 30.0

    if N >= 19:
        win = 15
        pose_p_sm = savgol_filter(pose_p, win, 3)
        pose_t_sm = savgol_filter(pose_t, win, 3)
        vel_p = savgol_filter(pose_p, win, 3, deriv=1, delta=avg_dt)
        vel_t = savgol_filter(pose_t, win, 3, deriv=1, delta=avg_dt)
        acc_p = savgol_filter(pose_p, win, 3, deriv=2, delta=avg_dt)
        acc_t = savgol_filter(pose_t, win, 3, deriv=2, delta=avg_dt)
        trim = 4
        t_kin = t[trim:-trim]
        vel_p_plot = vel_p[trim:-trim]
        vel_t_plot = vel_t[trim:-trim]
        acc_p_plot = acc_p[trim:-trim]
        acc_t_plot = acc_t[trim:-trim]
    else:
        pose_p_sm, pose_t_sm = pose_p, pose_t
        vel_p_plot = np.gradient(pose_p_sm, t)
        vel_t_plot = np.gradient(pose_t_sm, t)
        acc_p_plot = np.gradient(vel_p_plot, t)
        acc_t_plot = np.gradient(vel_t_plot, t)
        t_kin = t

    max_vp, max_vt = float(np.max(np.abs(vel_p_plot))), float(np.max(np.abs(vel_t_plot)))
    max_ap, max_at = float(np.max(np.abs(acc_p_plot))), float(np.max(np.abs(acc_t_plot)))
    span_p = float(np.max(pose_p) - np.min(pose_p))
    span_t = float(np.max(pose_t) - np.min(pose_t))

    print(f" Total Duration          : {duration:.2f} s ({N} patrol frames, median {avg_fps:.1f} FPS)")
    print(f" Pan Coverage            : [{np.min(pose_p):+.1f}°, {np.max(pose_p):+.1f}°] -> Span: {span_p:.1f}°")
    print(f" Tilt Coverage           : [{np.min(pose_t):+.1f}°, {np.max(pose_t):+.1f}°] -> Span: {span_t:.1f}°")
    print(f" Peak Velocities         : Pan = {max_vp:.1f}°/s | Tilt = {max_vt:.1f}°/s")
    print(f" Peak Accelerations      : Pan = {max_ap:.1f}°/s² | Tilt = {max_at:.1f}°/s²")
    print("=" * 78)

    fig = plt.figure(figsize=(14.0, 9.0), dpi=300)

    scan_pan = float(CONFIG.patrol.scan_pan_amp)
    scan_tilt = float(CONFIG.patrol.scan_tilt_amp)
    pan_min, pan_max = float(CONFIG.mount.pan_limit_min), float(CONFIG.mount.pan_limit_max)
    tilt_min, tilt_max = float(CONFIG.mount.tilt_limit_min), float(CONFIG.mount.tilt_limit_max)

    # Panel 1: 2D Airspace Trajectory
    ax1 = fig.add_subplot(2, 2, 1)
    T_pat = float(CONFIG.patrol.scan_period_sec)
    t_full = np.linspace(0, T_pat, 400)
    ax1.plot(
        scan_pan * np.sin(2.0 * np.pi * t_full / T_pat),
        scan_tilt * np.sin(4.0 * np.pi * t_full / T_pat),
        color=PALETTE["light_gray"],
        linestyle="--",
        linewidth=1.5,
        label=f"Nominal Full Figure-8 (T={T_pat:.0f} s)",
    )
    ax1.plot(pose_p, pose_t, color=COLOR_PAN, linewidth=2.2, alpha=0.92, label=f"Logged Field Scan ({duration:.1f} s)")
    if len(pose_p) > 0:
        ax1.plot(pose_p[0], pose_t[0], "o", color=PALETTE["teal"], markersize=7.5, label="Start")
        ax1.plot(pose_p[-1], pose_t[-1], "s", color=PALETTE["sky"], markersize=7.5, label="End (Target Re-Acquired)")
    ax1.plot(0, 0, "rx", markersize=10, markeredgewidth=2.2, label="Boresight (0°, 0°)")

    ax1.axvline(-scan_pan, color=PALETTE["teal"], linestyle="--", linewidth=1.2, alpha=0.75, label=f"Scan Envelope (±{scan_pan:.0f}°, ±{scan_tilt:.0f}°)")
    ax1.axvline(scan_pan, color=PALETTE["teal"], linestyle="--", linewidth=1.2, alpha=0.75)
    ax1.axhline(-scan_tilt, color=PALETTE["teal"], linestyle="--", linewidth=1.2, alpha=0.75)
    ax1.axhline(scan_tilt, color=PALETTE["teal"], linestyle="--", linewidth=1.2, alpha=0.75)

    ax1.axvline(pan_min, color=PALETTE["light_gray"], linestyle=":", linewidth=1.3, label=f"Gimbal Limits ({pan_min:+.0f}°/{pan_max:+.0f}°)")
    ax1.axvline(pan_max, color=PALETTE["light_gray"], linestyle=":", linewidth=1.3)
    ax1.axhline(tilt_min, color=PALETTE["light_gray"], linestyle=":", linewidth=1.3)
    ax1.axhline(tilt_max, color=PALETTE["light_gray"], linestyle=":", linewidth=1.3)

    ax1.set_xlim([pan_min - 10, pan_max + 10])
    ax1.set_ylim([tilt_min - 5, tilt_max + 5])
    ax1.set_xlabel("Pan Angle (°)")
    ax1.set_ylabel("Tilt Angle (°)")
    ax1.set_title(f"2D Airspace Scan Coverage (Logged Span: {span_p:.0f}° × {span_t:.0f}°)")
    ax1.legend(loc="lower left", fontsize=7.6)
    style_axes(ax1)

    # Panel 2: Time-Series Orientation
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(t, pose_p, color=COLOR_PAN, linewidth=1.8, label="Pan Pose (°)")
    ax2.plot(t, pose_t, color=COLOR_TILT, linewidth=1.8, label="Tilt Pose (°)")
    ax2.axhline(scan_pan, color=PALETTE["teal"], linestyle="--", linewidth=0.9, alpha=0.55)
    ax2.axhline(-scan_pan, color=PALETTE["teal"], linestyle="--", linewidth=0.9, alpha=0.55)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Orientation Angle (°)")
    ax2.set_title("Angular Orientation Time Series (Pan & Tilt)")
    ax2.legend(loc="upper right", fontsize=8.8)
    style_axes(ax2)

    # Panel 3: Angular Velocities
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(t_kin, vel_p_plot, color=COLOR_PAN, linewidth=1.6, alpha=0.90, label=f"Pan Velocity (Max: {max_vp:.1f}°/s)")
    ax3.plot(t_kin, vel_t_plot, color=COLOR_TILT, linewidth=1.6, alpha=0.90, label=f"Tilt Velocity (Max: {max_vt:.1f}°/s)")
    ax3.axhline(0, color="#334155", linestyle="-", linewidth=0.8, alpha=0.5)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Angular Velocity (°/s)")
    ax3.set_title("Actuator Velocity Profile (Savitzky-Golay Smoothed)")
    ax3.legend(loc="upper right", fontsize=8.8)
    style_axes(ax3)

    # Panel 4: Angular Accelerations
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(t_kin, acc_p_plot, color=COLOR_PAN, linewidth=1.5, alpha=0.82, label=f"Pan Acceleration (Peak: {max_ap:.0f}°/s²)")
    ax4.plot(t_kin, acc_t_plot, color=COLOR_TILT, linewidth=1.5, alpha=0.82, label=f"Tilt Acceleration (Peak: {max_at:.0f}°/s²)")
    ax4.axhline(0, color="#334155", linestyle="-", linewidth=0.8, alpha=0.5)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Angular Acceleration (°/s²)")
    ax4.set_title("Acceleration and Jerk Analysis (300 g Barrel Inertia)")
    ax4.legend(loc="upper right", fontsize=8.8)
    style_axes(ax4)

    fig.tight_layout()

    out_dir = Path(__file__).resolve().parents[1] / "figures" / "python"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "python_fig15_patrol_kinematic_telemetry.png"
    safe_savefig(fig, out_path)
    print(f"\n[OK] Saved 300 DPI patrol kinematic figure: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Turret FCS Patrol Telemetry Analysis")
    parser.add_argument("logfile", nargs="?", default=None, help="Telemetry CSV file to inspect")
    args = parser.parse_args()

    logfile = args.logfile
    if logfile is None:
        logfile = find_latest_log()
        if logfile is None:
            print("[ERROR] No telemetry CSV files found under logs/!")
            sys.exit(1)
        print(f"[*] Using highest-coverage patrol log: {logfile}")

    analyze_and_plot(logfile)


if __name__ == "__main__":
    main()
