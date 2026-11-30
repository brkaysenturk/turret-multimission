#!/usr/bin/env python3
"""
================================================================================
MODUL: GUNCEL P / P+VFF / 15-D SIMETRIK RL KARSILASTIRMASI
================================================================================
python_fig10_current_p_pvff_rl_comparison.png:
   Guncel P, Guncel P+VFF ve Guncel 15-D Simetrik RL'i hem 5-senaryo donanim
   plantinda hem de gercek Webots 2.0 m (P3 Sinus, P7 Figure-8, P8 Kose)
   olcumlerinde yan yana karsilastirir.
================================================================================
"""

from collections import deque
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
    style_table,
)
from turret_fcs.config import CONFIG
from turret_fcs.kalman_filter import KalmanFilter, ServoMotionEstimator, rotated_pixel_shift
from turret_fcs.p_controller import PController
from turret_fcs.rl_controller import RLController
from turret_fcs.velocity_ff import VelocityFeedforward

apply_thesis_style()

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_fcs" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS = ("near_lock_static", "static_step", "slow_sine", "fast_sine", "zigzag")
SCENARIO_LABELS = ["Near-Lock\nStatic", "Static\nStep", "Slow\nSine", "Fast\nSine", "Zigzag"]
SEEDS = (11, 23, 42, 77, 99)


def _apply_backlash(cmd_deg: float, prev_out: float, bl: float) -> float:
    """Merkezlenmis tam genislikli (bl) mekanik disli boslugu modeli."""
    if bl <= 0.0:
        return float(cmd_deg)
    half_bl = 0.5 * bl
    delta = cmd_deg - prev_out
    if delta > half_bl:
        return cmd_deg - half_bl
    if delta < -half_bl:
        return cmd_deg + half_bl
    return prev_out


def simulate_one(kind: str, scenario: str, seed: int, steps: int = 240) -> dict:
    rng = np.random.default_rng(seed)
    dt = 0.032
    delay_frames = 3
    bl = CONFIG.actuator.backlash_deg
    q = CONFIG.actuator.servo_deadband_deg
    alpha_zoh = 1.0 - math.exp(-dt / CONFIG.mount.servo_tau)
    w, h = float(CONFIG.optics.default_width), float(CONFIG.optics.default_height)
    cx, cy = w / 2.0, h / 2.0
    fx = CONFIG.optics.compute_fx(int(w))
    fy = CONFIG.optics.compute_fy(int(h))

    p_ctrl = PController()
    vff = None
    tracker = None
    ego_model = None
    rl_ctrl = None
    if kind == "new_pdob":
        vff = VelocityFeedforward(enabled=True)
        tracker = KalmanFilter()
        ego_model = ServoMotionEstimator(delay_frames=CONFIG.control.ego_delay_frames)
    elif kind == "new_rl":
        rl_ctrl = RLController()

    cmd_p = cmd_t = lag_p = lag_t = out_p = out_t = 0.0
    if scenario == "near_lock_static":
        sign = 1.0 if seed % 2 == 0 else -1.0
        cmd_p = -sign * 0.5 * bl
        lag_p = cmd_p
        if rl_ctrl is not None:
            rl_ctrl.gear_dir_pan = -sign
            rl_ctrl._bl_cmd_pan = cmd_p

    obs_q = deque(maxlen=delay_frames + 1)
    errs, cmds_p, locks = [], [], 0

    for k in range(steps):
        t = k * dt
        if scenario == "near_lock_static":
            sign = 1.0 if seed % 2 == 0 else -1.0
            tgt_p, tgt_t = sign * 1.2, sign * 0.4
        elif scenario == "static_step":
            tgt_p, tgt_t = 8.0, 2.5
        elif scenario == "slow_sine":
            tgt_p, tgt_t = 14.0 * math.sin(0.9 * t), 3.5 * math.sin(0.6 * t + 0.4)
        elif scenario == "fast_sine":
            tgt_p, tgt_t = 16.0 * math.sin(1.6 * t), 4.5 * math.sin(1.1 * t + 0.3)
        else:
            period = 2.6
            phase = (t % period) / period
            tri = 4.0 * phase if phase < 0.25 else (2.0 - 4.0 * phase if phase < 0.75 else -4.0 + 4.0 * phase)
            tgt_p, tgt_t = 14.0 * tri, 3.0 * math.sin(1.2 * t)

        true_ep, true_et = tgt_p - out_p, tgt_t - out_t
        px = cx + math.tan(math.radians(true_ep)) * fx + float(rng.normal(0.0, 3.5))
        py = cy - math.tan(math.radians(true_et)) * fy + float(rng.normal(0.0, 3.5))
        meas_ep = math.degrees(math.atan((px - cx) / fx))
        meas_et = math.degrees(math.atan(-(py - cy) / fy))
        obs_q.append((px, py, meas_ep, meas_et))
        while len(obs_q) < delay_frames + 1:
            obs_q.append((px, py, meas_ep, meas_et))

        d_px, d_py, d_ep, d_et = obs_q[0]
        if rl_ctrl is not None:
            dp, dt_cmd = rl_ctrl.predict_angles(
                d_px, d_py, cx, cy, w, h, 0.0, 0.0, 2.0, d_ep, d_et, dt, record_history=False
            )
            dp = float(np.clip(dp, -CONFIG.actuator.max_step_pan_deg, CONFIG.actuator.max_step_pan_deg))
            dt_cmd = float(np.clip(dt_cmd, -CONFIG.actuator.max_step_tilt_deg, CONFIG.actuator.max_step_tilt_deg))
            rl_ctrl.record_applied(dp, dt_cmd, dt)
        else:
            pan_deg, tilt_deg = p_ctrl.compute_angles(d_px, d_py, cx, cy, fx, fy, dt=dt)
            dp, dt_cmd = p_ctrl.compute_p(pan_deg, tilt_deg, dt=dt, record_history=False)
            if vff is not None:
                if tracker.initialized:
                    point = np.array([tracker.x[0, 0] - cx, tracker.x[1, 0] - cy], dtype=float)
                    step, _, variance = ego_model.advance(dt, fx, fy, tau=CONFIG.control.ego_tau_s)
                    shift = rotated_pixel_shift(point, step[0], step[1], fx, fy)
                    ego_dx, ego_dy = float(shift[0]), float(shift[1])
                    ego_var_x, ego_var_y = float(variance[0]), float(variance[1])
                else:
                    ego_dx = ego_dy = ego_var_x = ego_var_y = 0.0
                _, _, kvx, kvy = tracker.update(
                    (d_px, d_py), dt=dt, ego_dx=ego_dx, ego_dy=ego_dy,
                    ego_var_x=ego_var_x, ego_var_y=ego_var_y,
                )
                vp, vt = vff.compute(kvx, kvy, fx, fy, dt)
                dp = float(np.clip(dp + vp, -CONFIG.actuator.max_step_pan_deg, CONFIG.actuator.max_step_pan_deg))
                dt_cmd = float(np.clip(dt_cmd + vt, -CONFIG.actuator.max_step_tilt_deg, CONFIG.actuator.max_step_tilt_deg))
            p_ctrl.record_applied(dp, dt_cmd, dt)
            if ego_model is not None:
                ego_model.command(dp, dt_cmd)

        cmd_p = float(np.clip(cmd_p + dp, -75.0, 75.0))
        cmd_t = float(np.clip(cmd_t + dt_cmd, -25.0, 25.0))
        qp, qt = round(cmd_p / q) * q, round(cmd_t / q) * q
        lag_p += alpha_zoh * (qp - lag_p)
        lag_t += alpha_zoh * (qt - lag_t)
        out_p = _apply_backlash(lag_p, out_p, bl)
        out_t = _apply_backlash(lag_t, out_t, bl)

        if k >= 45:
            err_deg = math.hypot(true_ep, true_et)
            errs.append(err_deg)
            cmds_p.append(dp)
            if err_deg <= CONFIG.lock.gate_slow_deg:
                locks += 1

    arr = np.asarray(cmds_p, dtype=np.float64)
    nz = arr[np.abs(arr) > 0.02]
    flip_pct = float(np.mean(np.sign(nz[1:]) != np.sign(nz[:-1])) * 100.0) if nz.size >= 3 else 0.0
    return {
        "rms_deg": float(math.sqrt(float(np.mean(np.square(errs))))),
        "lock_pct": 100.0 * locks / max(1, len(errs)),
        "flip_pct": flip_pct,
    }


def collect_benchmarks():
    kinds = ("new_p", "new_pdob", "new_rl")
    results = {}
    for kind in kinds:
        results[kind] = {}
        for sc in SCENARIOS:
            runs = [simulate_one(kind, sc, s) for s in SEEDS]
            results[kind][sc] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    return results


def load_webots_2m_metrics():
    """Gercek Webots v4.2 (1.5/2.0 m P2/P3/P7/P8 + 3.0 m P8) Optuna en iyi deneme metrikleri."""
    p_dir = PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p"
    p_res = json.loads((p_dir / "p_webots_optuna_p_results.json").read_text(encoding="utf-8"))
    vff_res = json.loads((p_dir / "p_webots_optuna_vff_results.json").read_text(encoding="utf-8"))
    rl_res = json.loads((p_dir / "p_webots_optuna_rl_results.json").read_text(encoding="utf-8"))
    return {
        "P": p_res["best_metrics"],
        "P+VFF": vff_res["best_metrics"],
        "RL": rl_res["best_metrics"],
        "p_best_id": int(p_res["best_trial"]),
        "vff_best_id": int(vff_res["best_trial"]),
        "rl_best_id": int(rl_res["best_trial"]),
    }


def plot_fig19_current_comparison(res: dict, webots_2m: dict):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=300)
    p_id = webots_2m.get("p_best_id", 145)
    best_id = webots_2m.get("vff_best_id", 65)
    rl_id = webots_2m.get("rl_best_id", 98)
    fig.suptitle(
        f"Controllers Comparison (v4.2): Pure P (T#{p_id}) vs P+Kalman VFF (T#{best_id}) vs 15-D Symmetric RL (T#{rl_id})\n"
        "(Top & Right: 5-Scenario Hardware-Matched Plant | Bottom-Left: Webots 2.0 m Closed-Loop Validation)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    c_p, c_dob, c_rl = PALETTE["navy"], PALETTE["teal"], PALETTE["crimson"]
    x = np.arange(len(SCENARIOS))
    w = 0.26

    # Panel 1: 5-Scenario RMS Error
    ax = axes[0, 0]
    for idx, (k, lbl, col) in enumerate((("new_p", "Pure P", c_p), ("new_pdob", f"P + VFF ({CONFIG.control.vff_gain:.2f})", c_dob), ("new_rl", "15-D Sym RL", c_rl))):
        vals = [res[k][s]["rms_deg"] for s in SCENARIOS]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="#334155", alpha=0.88)
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIO_LABELS, fontsize=9.3, fontweight="bold")
    ax.set_ylabel("RMS Angular Error (°)")
    ax.set_title("5-Scenario Hardware Plant: RMS Tracking Error")
    ax.set_ylim(0, 7.2)
    ax.legend(loc="upper left", fontsize=8.8)
    style_axes(ax, grid_axis="y")

    # Panel 2: 5-Scenario Lock Rate (%)
    ax = axes[0, 1]
    for idx, (k, lbl, col) in enumerate((("new_p", "Pure P", c_p), ("new_pdob", f"P + VFF ({CONFIG.control.vff_gain:.2f})", c_dob), ("new_rl", "15-D Sym RL", c_rl))):
        vals = [res[k][s]["lock_pct"] for s in SCENARIOS]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="#334155", alpha=0.88)
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIO_LABELS, fontsize=9.3, fontweight="bold")
    ax.set_ylabel(f"Lock Rate (% ≤ {CONFIG.lock.gate_slow_deg:.2f}°)")
    ax.set_title("5-Scenario Hardware Plant: Lock Success Rate")
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper right", fontsize=8.8)
    style_axes(ax, grid_axis="y")

    # Panel 3: Webots 2.0 m Lock Rate (%)
    ax = axes[1, 0]
    w_keys = ("p3_200cm", "p7_200cm", "p8_200cm")
    w_labels = ["2.0 m Agile\nSine (P3, 15°/s)", "2.0 m Figure-8\n(P7)", "2.0 m Corner\nStep Entry (P8)"]
    xw = np.arange(len(w_keys))
    for idx, (name, lbl, col) in enumerate((("P", f"Pure P (T#{p_id})", c_p), ("P+VFF", f"P + VFF (T#{best_id})", c_dob), ("RL", f"15-D Sym RL (T#{rl_id})", c_rl))):
        vals = [webots_2m[name][k]["lock_pct"] for k in w_keys]
        rms_vals = [webots_2m[name][k]["rms_deg"] for k in w_keys]
        bars = ax.bar(xw + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="#334155", alpha=0.88)
        for bar, r_v in zip(bars, rms_vals, strict=False):
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%\n({r_v:.2f}°)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xw)
    ax.set_xticklabels(w_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Webots Lock Rate (%)")
    ax.set_title("Webots + YOLOv8n (2.0 m): Lock Rate and RMS Error")
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper left", fontsize=8.4)
    style_axes(ax, grid_axis="y")

    # Panel 4: Decision Matrix Table
    ax = axes[1, 1]
    ax.axis("off")
    st_flip_p = 0.5 * (res["new_p"]["near_lock_static"]["flip_pct"] + res["new_p"]["static_step"]["flip_pct"])
    st_flip_dob = 0.5 * (res["new_pdob"]["near_lock_static"]["flip_pct"] + res["new_pdob"]["static_step"]["flip_pct"])
    st_flip_rl = 0.5 * (res["new_rl"]["near_lock_static"]["flip_pct"] + res["new_rl"]["static_step"]["flip_pct"])

    def _winner_3(vals, higher_better=True):
        labels = ("Pure P", "P + VFF", "15-D RL")
        if all(abs(v - vals[0]) < 1e-6 for v in vals):
            return f"Tie ({vals[0]:.2f})"
        idx = int(np.argmax(vals) if higher_better else np.argmin(vals))
        return labels[idx]

    table_data = [
        ["Metric / Scenario", "Pure P", "P + VFF", "15-D Sym RL", "Winner"],
        ["Near-Lock Static RMS", f"{res['new_p']['near_lock_static']['rms_deg']:.2f}°", f"{res['new_pdob']['near_lock_static']['rms_deg']:.2f}°", f"{res['new_rl']['near_lock_static']['rms_deg']:.2f}°", _winner_3([res["new_p"]["near_lock_static"]["rms_deg"], res["new_pdob"]["near_lock_static"]["rms_deg"], res["new_rl"]["near_lock_static"]["rms_deg"]], False)],
        ["Static Step RMS", f"{res['new_p']['static_step']['rms_deg']:.2f}°", f"{res['new_pdob']['static_step']['rms_deg']:.2f}°", f"{res['new_rl']['static_step']['rms_deg']:.2f}°", _winner_3([res["new_p"]["static_step"]["rms_deg"], res["new_pdob"]["static_step"]["rms_deg"], res["new_rl"]["static_step"]["rms_deg"]], False)],
        ["Static Chattering (Flip)", f"{st_flip_p:.2f}%", f"{st_flip_dob:.2f}%", f"{st_flip_rl:.2f}%", _winner_3([st_flip_p, st_flip_dob, st_flip_rl], False)],
        ["Webots 2m Agile (P3)", f"{webots_2m['P']['p3_200cm']['lock_pct']:.1f}%", f"{webots_2m['P+VFF']['p3_200cm']['lock_pct']:.1f}%", f"{webots_2m['RL']['p3_200cm']['lock_pct']:.1f}%", _winner_3([webots_2m["P"]["p3_200cm"]["lock_pct"], webots_2m["P+VFF"]["p3_200cm"]["lock_pct"], webots_2m["RL"]["p3_200cm"]["lock_pct"]], True)],
        ["Webots 2m Fig-8 (P7)", f"{webots_2m['P']['p7_200cm']['lock_pct']:.1f}%", f"{webots_2m['P+VFF']['p7_200cm']['lock_pct']:.1f}%", f"{webots_2m['RL']['p7_200cm']['lock_pct']:.1f}%", _winner_3([webots_2m["P"]["p7_200cm"]["lock_pct"], webots_2m["P+VFF"]["p7_200cm"]["lock_pct"], webots_2m["RL"]["p7_200cm"]["lock_pct"]], True)],
        ["Webots 2m Corner (P8)", f"{webots_2m['P']['p8_200cm']['lock_pct']:.1f}%", f"{webots_2m['P+VFF']['p8_200cm']['lock_pct']:.1f}%", f"{webots_2m['RL']['p8_200cm']['lock_pct']:.1f}%", _winner_3([webots_2m["P"]["p8_200cm"]["lock_pct"], webots_2m["P+VFF"]["p8_200cm"]["lock_pct"], webots_2m["RL"]["p8_200cm"]["lock_pct"]], True)],
        ["Webots 3m Corner (P8)", f"{webots_2m['P']['p8_300cm']['lock_pct']:.1f}%", f"{webots_2m['P+VFF']['p8_300cm']['lock_pct']:.1f}%", f"{webots_2m['RL']['p8_300cm']['lock_pct']:.1f}%", _winner_3([webots_2m["P"]["p8_300cm"]["lock_pct"], webots_2m["P+VFF"]["p8_300cm"]["lock_pct"], webots_2m["RL"]["p8_300cm"]["lock_pct"]], True)],
    ]
    tbl = ax.table(cellText=table_data, loc="center", cellLoc="center", colWidths=[0.30, 0.15, 0.17, 0.18, 0.20])
    tbl.scale(1.0, 1.75)
    style_table(tbl, font_size=8.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        else:
            if c == 0:
                cell.set_text_props(fontweight="bold", ha="left")
            elif c == 4:
                cell.set_text_props(fontweight="bold", color=PALETTE["teal"])
    ax.set_title("Current Controllers Decision Matrix", pad=10)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "python_fig10_current_p_pvff_rl_comparison.png"
    safe_savefig(fig, out)
    print(f"[OK] Saved: {out}")


def main():
    print("[1/2] Guncel P / P+VFF / RL 5-senaryo donanim planti olcumleri yapiliyor...")
    res = collect_benchmarks()
    webots_2m = load_webots_2m_metrics()

    print("\n=== SAYISAL OZET (5 SENARYO x 5 TOHUM) ===")
    for k in ("new_p", "new_pdob", "new_rl"):
        mov_r = np.mean([res[k][s]["rms_deg"] for s in SCENARIOS[2:]])
        mov_l = np.mean([res[k][s]["lock_pct"] for s in SCENARIOS[2:]])
        st_r = 0.5 * (res[k]["near_lock_static"]["rms_deg"] + res[k]["static_step"]["rms_deg"])
        st_f = 0.5 * (res[k]["near_lock_static"]["flip_pct"] + res[k]["static_step"]["flip_pct"])
        print(f"  {k:9s} | Mov RMS={mov_r:5.2f} deg | Mov Lock=%{mov_l:5.1f} | St RMS={st_r:5.2f} deg | St Flip=%{st_f:5.2f}")

    print("\n[2/2] Grafik (Guncel P vs P+VFF vs RL) ciziliyor...")
    plot_fig19_current_comparison(res, webots_2m)


if __name__ == "__main__":
    main()
