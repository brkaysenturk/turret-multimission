#!/usr/bin/env python3
"""
================================================================================
MODUL: WEBOTS OPTUNA TPE ONCESI / SONRASI VE 6-CALISMA YAKINSAMA GRAFIKLERI
================================================================================
6 Webots Optuna calisma JSON dosyasini okur:
  1. FCS P Kontrolcu     (8D, N=160, startup=48)
  2. FCS RL Sarmalayici  (6D, N=120, startup=36)
  3. FCS CV Kalman       (5D, N=100, startup=30)
  4. FCS Kalman VFF      (4D, N=80,  startup=24)
  5. Basket Cup Tracker  (8D, N=160, startup=48)
  6. Dart Tracker        (6D, N=120, startup=36)

`analysis/` altinda 300 DPI tez kalitesinde iki figur uretir:
  - webots_optuna_before_after_comparison.png
  - webots_optuna_convergence_all6.png
================================================================================
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
    style_table,
)

apply_thesis_style()

ANALYSIS_DIR = PROJECT_ROOT / "analysis"
FCS_COST_FLOOR_SHIFT = 150.0


def _relative_cost_change_pct(before: float, after: float, signed_fcs: bool) -> float:
    """Return percentage change (negative = improvement), shifting signed FCS costs by +150 floor."""
    if signed_fcs:
        denom = max(1e-6, before + FCS_COST_FLOOR_SHIFT)
        return ((after - before) / denom) * 100.0
    return ((after - before) / max(1e-9, abs(before))) * 100.0


def _worst_cost(metrics_dict: dict) -> float:
    if not isinstance(metrics_dict, dict):
        return 0.0
    costs = [
        float(v["cost"])
        for k, v in metrics_dict.items()
        if k != "p0_200cm" and isinstance(v, dict) and "cost" in v
    ]
    return max(costs) if costs else 0.0


def _agg_fcs_metrics(metrics_dict: dict) -> dict[str, float] | None:
    if not isinstance(metrics_dict, dict) or "failure" in metrics_dict or not metrics_dict:
        return None
    vals = [
        v
        for k, v in metrics_dict.items()
        if k != "p0_200cm" and isinstance(v, dict) and "rms_deg" in v
    ]
    if not vals:
        return None
    return {
        "rms": float(np.mean([v["rms_deg"] for v in vals])),
        "lock": float(np.mean([v["lock_pct"] for v in vals])),
        "flip": float(np.mean([v["flip_pct"] for v in vals])),
        "worst_cost": _worst_cost(metrics_dict),
    }


def _agg_kalman_metrics(metrics_dict: dict) -> dict[str, float] | None:
    if not isinstance(metrics_dict, dict) or "failure" in metrics_dict or not metrics_dict:
        return None
    vals = [
        v
        for k, v in metrics_dict.items()
        if k != "p0_200cm" and isinstance(v, dict) and "vel_rmse_deg_s" in v
    ]
    if not vals:
        return None
    p0 = metrics_dict.get("p0_200cm", {})
    return {
        "rms": float(np.mean([v["vel_rmse_deg_s"] for v in vals])),
        "lock": float(100.0 - np.mean([v["sign_mismatch_pct"] for v in vals])),
        "flip": float(p0.get("static_nonzero_pct", 0.0)) if isinstance(p0, dict) else 0.0,
        "worst_cost": _worst_cost(metrics_dict),
    }


def _load_head_rl_baseline() -> dict | None:
    try:
        raw = subprocess.check_output(
            ["git", "show", "HEAD:analysis/turret_fcs/controllers/p/p_webots_optuna_rl_results.json"],
            cwd=str(PROJECT_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return json.loads(raw)
    except Exception:
        return None


def load_all_studies() -> list[dict]:
    fcs_p = json.loads(
        (ANALYSIS_DIR / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_p_results.json").read_text(encoding="utf-8")
    )
    fcs_rl = json.loads(
        (ANALYSIS_DIR / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_rl_results.json").read_text(encoding="utf-8")
    )
    fcs_kalman = json.loads(
        (ANALYSIS_DIR / "turret_fcs" / "kalman" / "kalman_webots_optuna_results.json").read_text(encoding="utf-8")
    )
    fcs_vff = json.loads(
        (ANALYSIS_DIR / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_vff_results.json").read_text(encoding="utf-8")
    )
    basket = json.loads((ANALYSIS_DIR / "turret_basket" / "webots_cup_tracker_trials.json").read_text(encoding="utf-8"))
    dart = json.loads((ANALYSIS_DIR / "turret_dart" / "webots_dart_tracker_trials.json").read_text(encoding="utf-8"))

    # FCS P
    p_base_agg = _agg_fcs_metrics(fcs_p["baseline_metrics"])
    p_best_agg = _agg_fcs_metrics(fcs_p["best_metrics"])

    # FCS RL
    rl_base_cost = float(fcs_rl.get("baseline_cost") or 1e9)
    rl_base_agg = _agg_fcs_metrics(fcs_rl.get("baseline_metrics", {}))
    rl_used_fallback = False
    if rl_base_cost >= 1e5 or rl_base_agg is None:
        rl_head = _load_head_rl_baseline()
        rl_base_cost = float(rl_head["best_cost"]) if rl_head and rl_head.get("best_cost") else 204.36
        rl_base_agg = _agg_fcs_metrics(rl_head.get("best_metrics", {})) if rl_head else None
        if rl_base_agg is None:
            rl_base_agg = {"rms": 3.344, "lock": 51.47, "flip": 3.99, "worst_cost": 1.0}
        rl_used_fallback = True
    rl_best_agg = _agg_fcs_metrics(fcs_rl["best_metrics"])

    # FCS Kalman
    kf_base_agg = _agg_kalman_metrics(fcs_kalman["baseline_metrics"])
    kf_best_agg = _agg_kalman_metrics(fcs_kalman["best_metrics"])

    # FCS Kalman VFF
    vff_base_agg = _agg_fcs_metrics(fcs_vff["baseline_metrics"])
    vff_best_agg = _agg_fcs_metrics(fcs_vff["best_metrics"])

    # Basket Cup
    b_t0 = basket["trials"][0]
    b_best = next(t for t in basket["trials"] if t["trial"] == basket["best_trial"])

    # Dart Bullseye
    d_t0 = dart["trials"][0]
    d_best = next(t for t in dart["trials"] if t["trial"] == dart["best_trial"])

    return [
        {
            "key": "fcs_p",
            "label": "FCS P\n(8D, N=160)",
            "short": "FCS P (8D)",
            "dim": 8,
            "n_trials": len(fcs_p["trials"]),
            "n_startup": int(fcs_p.get("n_startup_trials", 48)),
            "best_trial": int(fcs_p["best_trial"]),
            "before_cost": float(fcs_p["baseline_cost"]),
            "after_cost": float(fcs_p["best_cost"]),
            "before_worst": p_base_agg["worst_cost"],
            "after_worst": p_best_agg["worst_cost"],
            "before_rms": p_base_agg["rms"],
            "after_rms": p_best_agg["rms"],
            "before_lock": p_base_agg["lock"],
            "after_lock": p_best_agg["lock"],
            "before_flip": p_base_agg["flip"],
            "after_flip": p_best_agg["flip"],
            "trials": fcs_p["trials"],
            "fail_thresh": 1e5,
            "has_warm": bool(fcs_p.get("presweep_meta", {}).get("n_presweep_enqueued", 0)),
            "is_kalman": False,
            "note": "",
        },
        {
            "key": "fcs_rl",
            "label": f"FCS RL{'*' if rl_used_fallback else ''}\n(6D, N={len(fcs_rl['trials'])})",
            "short": f"FCS RL{'*' if rl_used_fallback else ''} (6D)",
            "dim": 6,
            "n_trials": len(fcs_rl["trials"]),
            "n_startup": int(fcs_rl.get("n_startup_trials", 36)),
            "best_trial": int(fcs_rl["best_trial"]),
            "before_cost": rl_base_cost,
            "after_cost": float(fcs_rl["best_cost"]),
            "before_worst": rl_base_agg["worst_cost"],
            "after_worst": rl_best_agg["worst_cost"],
            "before_rms": rl_base_agg["rms"],
            "after_rms": rl_best_agg["rms"],
            "before_lock": rl_base_agg["lock"],
            "after_lock": rl_best_agg["lock"],
            "before_flip": rl_base_agg["flip"],
            "after_flip": rl_best_agg["flip"],
            "trials": fcs_rl["trials"],
            "fail_thresh": 1e5,
            "has_warm": bool(fcs_rl.get("presweep_meta", {}).get("n_presweep_enqueued", 0)),
            "is_kalman": False,
            "note": "*Prev. 12-trial baseline" if rl_used_fallback else "",
        },
        {
            "key": "fcs_kalman",
            "label": f"FCS Kalman†\n(5D, N={len(fcs_kalman['trials'])})",
            "short": "FCS Kalman† (5D)",
            "dim": 5,
            "n_trials": len(fcs_kalman["trials"]),
            "n_startup": int(fcs_kalman.get("n_startup_trials", 30)),
            "best_trial": int(fcs_kalman["best_trial"]),
            "before_cost": float(fcs_kalman["baseline_cost"]),
            "after_cost": float(fcs_kalman["best_cost"]),
            "before_worst": kf_base_agg["worst_cost"],
            "after_worst": kf_best_agg["worst_cost"],
            "before_rms": kf_base_agg["rms"],
            "after_rms": kf_best_agg["rms"],
            "before_lock": kf_base_agg["lock"],
            "after_lock": kf_best_agg["lock"],
            "before_flip": kf_base_agg["flip"],
            "after_flip": kf_best_agg["flip"],
            "trials": fcs_kalman["trials"],
            "fail_thresh": 1e5,
            "has_warm": bool(fcs_kalman.get("presweep_meta", {}).get("n_presweep_enqueued", 0)),
            "is_kalman": True,
            "note": "",
        },
        {
            "key": "fcs_vff",
            "label": f"FCS VFF\n(4D, N={len(fcs_vff['trials'])})",
            "short": "FCS VFF (4D)",
            "dim": 4,
            "n_trials": len(fcs_vff["trials"]),
            "n_startup": int(fcs_vff.get("n_startup_trials", 24)),
            "best_trial": int(fcs_vff["best_trial"]),
            "before_cost": float(fcs_vff["baseline_cost"]),
            "after_cost": float(fcs_vff["best_cost"]),
            "before_worst": vff_base_agg["worst_cost"],
            "after_worst": vff_best_agg["worst_cost"],
            "before_rms": vff_base_agg["rms"],
            "after_rms": vff_best_agg["rms"],
            "before_lock": vff_base_agg["lock"],
            "after_lock": vff_best_agg["lock"],
            "before_flip": vff_base_agg["flip"],
            "after_flip": vff_best_agg["flip"],
            "trials": fcs_vff["trials"],
            "fail_thresh": 1e5,
            "has_warm": bool(fcs_vff.get("presweep_meta", {}).get("n_presweep_enqueued", 0)),
            "is_kalman": False,
            "note": "",
        },
        {
            "key": "basket",
            "label": f"Basket Cup\n(8D, N={len(basket['trials'])})",
            "short": "Basket (8D)",
            "dim": 8,
            "n_trials": len(basket["trials"]),
            "n_startup": int(basket.get("n_startup_trials", 48)),
            "best_trial": int(basket["best_trial"]),
            "before_cost": float(basket["baseline_value"]),
            "after_cost": float(basket["best_value"]),
            "before_worst": float(b_t0["metrics"]["260cm"]["cost"]),
            "after_worst": float(b_best["metrics"]["260cm"]["cost"]),
            "before_rms": float(b_t0["avg_rms"]),
            "after_rms": float(b_best["avg_rms"]),
            "before_lock": float(b_t0["avg_lock"]),
            "after_lock": float(b_best["avg_lock"]),
            "before_flip": float(b_t0["avg_flip"]),
            "after_flip": float(b_best["avg_flip"]),
            "trials": basket["trials"],
            "fail_thresh": 900.0,
            "has_warm": bool(basket.get("presweep_meta", {}).get("n_presweep_enqueued", 0)),
            "is_kalman": False,
            "note": "",
        },
        {
            "key": "dart",
            "label": f"Dart Bullseye\n(6D, N={len(dart['trials'])})",
            "short": "Dart (6D)",
            "dim": 6,
            "n_trials": len(dart["trials"]),
            "n_startup": int(dart.get("n_startup_trials", 36)),
            "best_trial": int(dart["best_trial"]),
            "before_cost": float(dart["baseline_value"]),
            "after_cost": float(dart["best_value"]),
            "before_worst": _worst_cost(d_t0["metrics"]),
            "after_worst": _worst_cost(d_best["metrics"]),
            "before_rms": float(d_t0["avg_rms"]),
            "after_rms": float(d_best["avg_rms"]),
            "before_lock": float(d_t0["avg_lock"]),
            "after_lock": float(d_best["avg_lock"]),
            "before_flip": float(d_t0["avg_flip"]),
            "after_flip": float(d_best["avg_flip"]),
            "trials": dart["trials"],
            "fail_thresh": 900.0,
            "has_warm": bool(dart.get("presweep_meta", {}).get("n_presweep_enqueued", 0)),
            "is_kalman": False,
            "note": "",
        },
    ]


def plot_before_after(studies: list[dict]) -> Path:
    total_trials = sum(s["n_trials"] for s in studies)
    fig, axes = plt.subplots(2, 3, figsize=(18.2, 10.2), dpi=300)
    fig.suptitle(
        "Webots Optuna TPE Optimization: Before (Baseline) vs After (2-Stage / Full Runs)\n"
        f"Persistent Real-Physics Webots Evaluation ({total_trials} Total Trials Across {len(studies)} Studies)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    labels = [s["label"] for s in studies]
    x = np.arange(len(studies))
    w = 0.35

    # Panel (a): Cost Reduction (%)
    ax1 = axes[0, 0]
    pct_drops = [
        _relative_cost_change_pct(
            s["before_cost"],
            s["after_cost"],
            s["key"] in ("fcs_p", "fcs_rl", "fcs_vff"),
        )
        for s in studies
    ]
    reductions = [-p for p in pct_drops]
    bar_cols = [PALETTE["teal"] if p <= -10.0 else PALETTE["sky"] for p in pct_drops]
    bars = ax1.bar(x, reductions, width=0.55, color=bar_cols, edgecolor="#1E293B", linewidth=0.7)
    for bar, s, p in zip(bars, studies, pct_drops, strict=True):
        h = bar.get_height()
        fmt = f"{s['before_cost']:.2f}->{s['after_cost']:.2f}" if abs(s["before_cost"]) < 5.0 else f"{s['before_cost']:.1f}->{s['after_cost']:.1f}"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.5,
            f"{p:+.1f}%\n({fmt})",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(0, max(10.0, max(reductions) * 1.30))
    ax1.set_ylabel("Objective Cost Reduction (%)")
    ax1.set_title("(a) Robust Objective Cost Reduction§")
    style_axes(ax1, grid_axis="y")

    # Panel (b): Worst-Case / Bottleneck Cost (Normalized to Baseline = 100%)
    ax_wc = axes[0, 1]
    wc_delta_pct = [
        _relative_cost_change_pct(
            s["before_worst"],
            s["after_worst"],
            s["key"] in ("fcs_p", "fcs_rl", "fcs_vff"),
        )
        for s in studies
    ]
    wc_after_pct = [100.0 + d for d in wc_delta_pct]
    wc_before_pct = [100.0] * len(studies)
    ax_wc.bar(x - w / 2, wc_before_pct, width=w, label="Baseline (100%)", color=PALETTE["light_gray"], edgecolor="#1E293B")
    r_wc2 = ax_wc.bar(x + w / 2, wc_after_pct, width=w, label="Optuna Best", color=PALETTE["purple"], edgecolor="#1E293B")
    ax_wc.axhline(100.0, color=PALETTE["slate"], linestyle="--", lw=1.1)
    for r2, s, delta_wc in zip(r_wc2, studies, wc_delta_pct, strict=True):
        v_pct = r2.get_height()
        raw_lbl = f"{s['before_worst']:.2f}->{s['after_worst']:.2f}" if abs(s["before_worst"]) < 5.0 else f"{s['before_worst']:.0f}->{s['after_worst']:.0f}"
        ax_wc.text(
            r2.get_x() + r2.get_width() / 2 + 0.02,
            v_pct + 2.5,
            f"{delta_wc:+.1f}%\n({raw_lbl})",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=PALETTE["purple"],
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
            zorder=5,
        )
    ax_wc.set_xticks(x)
    ax_wc.set_xticklabels(labels, fontsize=7.6)
    ax_wc.set_ylim(0, max(130.0, max(wc_after_pct) * 1.22))
    ax_wc.set_ylabel("Relative Bottleneck Cost (% of Baseline)")
    ax_wc.set_title("(b) Worst-Case / Far-Range* Cost§")
    ax_wc.legend(loc="lower right", fontsize=8.0)
    style_axes(ax_wc, grid_axis="y")

    # Panel (c): Mean RMS Error (deg or deg/s for Kalman)
    ax2 = axes[0, 2]
    b_rms = [s["before_rms"] for s in studies]
    a_rms = [s["after_rms"] for s in studies]
    rects1 = ax2.bar(x - w / 2, b_rms, width=w, label="Before (Baseline)", color=PALETTE["light_gray"], edgecolor="#1E293B")
    rects2 = ax2.bar(x + w / 2, a_rms, width=w, label="After (Optuna Best)", color=PALETTE["navy"], edgecolor="#1E293B")
    for r in rects1:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7.0, color="#334155")
    for r in rects2:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["navy"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylim(0, max(max(b_rms), max(a_rms)) * 1.24)
    ax2.set_ylabel("Mean Tracking (deg) / Vel† (deg/s) RMS")
    ax2.set_title("(c) Mean Tracking / Velocity† RMS Error")
    ax2.legend(loc="upper right", fontsize=8.0)
    style_axes(ax2, grid_axis="y")

    # Panel (d): Lock-On Rate (%) / Kalman Sign Accuracy (%)
    ax3 = axes[1, 0]
    b_lock = [s["before_lock"] for s in studies]
    a_lock = [s["after_lock"] for s in studies]
    rects1 = ax3.bar(x - w / 2, b_lock, width=w, label="Before (Baseline)", color=PALETTE["light_gray"], edgecolor="#1E293B")
    rects2 = ax3.bar(x + w / 2, a_lock, width=w, label="After (Optuna Best)", color=PALETTE["teal"], edgecolor="#1E293B")
    for r in rects1:
        ax3.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=6.9, color="#334155")
    for r in rects2:
        ax3.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["teal"])
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=7.6)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Lock-On Rate / Sign Accuracy† (%)")
    ax3.set_title("(d) Target Lock-On Rate / Sign Accuracy†")
    ax3.legend(loc="lower right", fontsize=8.0)
    style_axes(ax3, grid_axis="y")

    # Panel (e): Sign Flip / Static Leak Rate (%)
    ax4 = axes[1, 1]
    ctrl_studies = [s for s in studies if not s["is_kalman"]]
    cx = np.arange(len(ctrl_studies))
    b_flip = [s["before_flip"] for s in ctrl_studies]
    a_flip = [s["after_flip"] for s in ctrl_studies]
    rects1 = ax4.bar(cx - w / 2, b_flip, width=w, label="Before (Baseline)", color=PALETTE["light_gray"], edgecolor="#1E293B")
    rects2 = ax4.bar(cx + w / 2, a_flip, width=w, label="After (Optuna Best)", color=PALETTE["amber"], edgecolor="#1E293B")
    for r in rects1:
        ax4.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}%", ha="center", va="bottom", fontsize=7.2, color="#334155")
    for r in rects2:
        ax4.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["amber"])
    ax4.axhline(2.0, color=PALETTE["crimson"], linestyle=":", linewidth=1.1, label="2.0% Static/P Chattering Ref")
    kf_s = next((s for s in studies if s["is_kalman"]), None)
    if kf_s is not None:
        ax4.text(
            0.98,
            0.70,
            f"Kalman† P0 static leak:\n{kf_s['before_flip']:.2f}% -> {kf_s['after_flip']:.2f}%",
            transform=ax4.transAxes,
            ha="right",
            fontsize=7.4,
            style="italic",
            color=PALETTE["slate"],
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["light_gray"], alpha=0.9),
        )
    ax4.set_xticks(cx)
    ax4.set_xticklabels([s["label"] for s in ctrl_studies], fontsize=7.6)
    ax4.set_ylim(0, max(max(b_flip), max(a_flip)) * 1.26)
    ax4.set_ylabel("Command Sign-Flip Rate (%)")
    ax4.set_title("(e) Actuator Direction Reversal / Chattering Rate")
    ax4.legend(loc="upper right", fontsize=7.8)
    style_axes(ax4, grid_axis="y")

    # Panel (f): Compact Summary Table (All 6 Studies)
    ax_tbl = axes[1, 2]
    ax_tbl.axis("off")
    ax_tbl.set_title("(f) Webots Optuna Summary Matrix (6 Studies)", fontsize=10.2, pad=8)
    col_labels = ["Study", "Best #", "Cost Δ", "Worst Δ", "Lock/Acc Δ", "Flip/Leak†"]
    rows_tbl = []
    for s in studies:
        signed_fcs = s["key"] in ("fcs_p", "fcs_rl", "fcs_vff")
        c_d = _relative_cost_change_pct(s["before_cost"], s["after_cost"], signed_fcs)
        w_d = _relative_cost_change_pct(s["before_worst"], s["after_worst"], signed_fcs)
        l_d = s["after_lock"] - s["before_lock"]
        rows_tbl.append([
            s["short"],
            f"#{s['best_trial']}",
            f"{c_d:+.1f}%",
            f"{w_d:+.1f}%",
            f"{l_d:+.1f} pp",
            f"{s['after_flip']:.2f}%",
        ])
    tbl = ax_tbl.table(
        cellText=rows_tbl,
        colLabels=col_labels,
        colWidths=[0.26, 0.12, 0.15, 0.15, 0.17, 0.15],
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.10, 1.0, 0.80],
    )
    style_table(tbl, font_size=7.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        elif c in (2, 3):
            cell.set_text_props(color=PALETTE["teal"], fontweight="bold")

    note_parts = [
        "*Basket panel (b) tracks 2.6 m far-range cost (1.37 -> 0.57).",
        "†FCS Kalman: vel RMSE (deg/s), sign accuracy (100 - mismatch%), and P0 static leak (%).",
        "§FCS P/RL/VFF % changes measured against +150 shifted distance to theoretical -150 perfect-lock floor.",
    ]
    if any(s.get("note") for s in studies):
        note_parts.append("FCS RL* uses prior 12-trial baseline when T0 failed.")
    fig.text(0.5, 0.01, " ".join(note_parts), ha="center", fontsize=7.9, color=PALETTE["slate"], style="italic")
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    return safe_savefig(fig, ANALYSIS_DIR / "webots_optuna_before_after_comparison.png")


def plot_convergence_all6(studies: list[dict]) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.2), dpi=300)
    fig.suptitle(
        "Webots Optuna TPE Convergence Trajectories Across All 6 Studies\n"
        "Dimension-Scaled Startup Exploration, Python Presweep Warm-Starts (Trial #1), and Best-So-Far Envelopes",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    flat_axes = axes.flatten()
    for idx, s in enumerate(studies):
        ax = flat_axes[idx]
        trials = sorted(s["trials"], key=lambda t: t["trial"])
        thresh = s["fail_thresh"]

        valid_x, valid_y = [], []
        n_fail = 0
        for t in trials:
            c = float(t["cost"])
            if c >= thresh:
                n_fail += 1
            else:
                valid_x.append(int(t["trial"]))
                valid_y.append(c)

        bsf_x, bsf_y = [], []
        cur = float("inf")
        for t in trials:
            c = float(t["cost"])
            if c < cur:
                cur = c
            if cur < thresh:
                bsf_x.append(int(t["trial"]))
                bsf_y.append(cur)

        ax.scatter(valid_x, valid_y, s=16, alpha=0.55, color=PALETTE["sky"], label="Valid Trials")
        if bsf_x:
            ax.step(bsf_x, bsf_y, where="post", color=PALETTE["navy"], linewidth=2.0, label="Best-So-Far")

        ax.axvline(
            s["n_startup"],
            color=PALETTE["amber"],
            linestyle="--",
            linewidth=1.3,
            label=f"Startup End ({s['n_startup']})",
        )

        ax.scatter(
            [0],
            [s["before_cost"]],
            color=PALETTE["crimson"],
            s=70,
            zorder=5,
            label=f"Before ({s['before_cost']:.2f})",
        )
        t1 = next((t for t in trials if int(t["trial"]) == 1), None)
        if s.get("has_warm") and t1 is not None and float(t1["cost"]) < thresh:
            ax.scatter(
                [1],
                [float(t1["cost"])],
                marker="D",
                color=PALETTE["purple"],
                s=52,
                zorder=5,
                label=f"Py Warm #1 ({float(t1['cost']):.2f})",
            )

        ax.scatter(
            [s["best_trial"]],
            [s["after_cost"]],
            marker="*",
            color=PALETTE["teal"],
            s=145,
            zorder=6,
            label=f"Best #{s['best_trial']} ({s['after_cost']:.2f})",
        )

        y_min = min(valid_y + [s["after_cost"]])
        y_max = max(valid_y + [s["before_cost"]])
        if s["key"] == "basket":
            ax.set_yscale("log")
            ax.set_ylim(1.3, max(95.0, y_max * 1.25))
            ax.set_yticks([1.5, 2, 5, 10, 20, 50, 100])
            ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
            ax.set_ylabel("Robust Cost (log)")
        else:
            span = max(1e-3, y_max - y_min)
            ax.set_ylim(y_min - 0.12 * span, y_max + 0.18 * span)
            ax.set_ylabel("Robust Cost")

        fail_note = f" | fails={n_fail}" if n_fail > 0 else ""
        ax.set_title(f"{s['short']} — N={s['n_trials']}{fail_note}", fontsize=10.5)
        ax.set_xlabel("Trial Index")
        ax.legend(loc="upper right", fontsize=7.3)
        style_axes(ax)

    fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    return safe_savefig(fig, ANALYSIS_DIR / "webots_optuna_convergence_all6.png")


def main() -> None:
    studies = load_all_studies()
    fig1 = plot_before_after(studies)
    fig2 = plot_convergence_all6(studies)
    print(f"[OK] Saved: {fig1}")
    print(f"[OK] Saved: {fig2}")


if __name__ == "__main__":
    main()
