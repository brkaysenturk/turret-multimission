#!/usr/bin/env python3
"""
================================================================================
MODUL: COK-ADIMLI ROLLOUT REAL SYSID FITTER VE DOGRULAMA GRAFIK URETECİ
================================================================================
hardware_optical_calibration.py tarafindan toplanan gercek donanim CSV dosyasini
okur, statik/step olcumlerini baslangic tahmini olarak alip SYSID_EXCITE fazini
70/30 egitim/dogrulama olarak ayirir ve dogrusal olmayan TurretEnv eyleyici
modelini (0.1 deg kuantalama, asimetrik ZOH tau, eksen-ayrik backlash, kesirli
tasima gecikmesi) gercek optik aciya cok-adimli (multi-step) fit eder.

Cikti:
  - sysid_profile.json (TurretEnv & train_rl tarafindan otomatik okunur)
  - 300 DPI gercek-vs-simulasyon dogrulama grafigi
================================================================================
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
)
from analysis.turret_fcs.system.python.hardware_optical_calibration import (  # noqa: E402
    _load_csv_rows,
    analyze_calibration_csv,
)
from turret_fcs.config import CONFIG  # noqa: E402
from turret_fcs.rl.sysid_profile import (  # noqa: E402
    DEFAULT_SYSID_PROFILE_PATH,
    SysIDProfile,
    default_sysid_profile,
    save_sysid_profile,
    simulate_axis_rollout,
)


def _safe_float(val: Any, default: float) -> float:
    try:
        if val is None or val == "":
            return float(default)
        num = float(val)
        return num if math.isfinite(num) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    centered = y_true - float(np.mean(y_true))
    ss_tot = float(np.sum(centered**2))
    ss_res = float(np.sum(err**2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-9))
    fit_pct = float((1.0 - np.linalg.norm(err) / max(float(np.linalg.norm(centered)), 1e-9)) * 100.0)
    return {
        "rmse_deg": round(rmse, 4),
        "mae_deg": round(mae, 4),
        "r2": round(r2, 4),
        "fit_pct": round(fit_pct, 2),
    }


def _extract_excite_axis(
    rows: list[dict[str, str]],
    axis: str,
    focal_px: float,
) -> dict[str, Any] | None:
    """Belirtilen eksen icin SYSID_PRE_HOLD + SYSID_EXCITE + SYSID_POST_HOLD verisini cikarir."""
    excite_rows = [
        r for r in rows if r.get("phase") == "SYSID_EXCITE" and r.get("axis") == axis
    ]
    if len(excite_rows) < 40:
        return None

    pre_rows = [
        r for r in rows if r.get("phase") == "SYSID_PRE_HOLD" and r.get("axis") == axis
    ]
    post_rows = [
        r for r in rows if r.get("phase") == "SYSID_POST_HOLD" and r.get("axis") == axis
    ]

    px_col = "cx_px" if axis == "pan" else "cy_px"
    cmd_col = "cmd_d_pan_deg" if axis == "pan" else "cmd_d_tilt_deg"

    seq_rows = sorted(excite_rows + post_rows, key=lambda r: float(r["t_mono_s"]))
    if pre_rows:
        px0 = float(np.median([float(r[px_col]) for r in pre_rows]))
    else:
        px0 = float(seq_rows[0][px_col])

    t_abs = np.array([float(r["t_mono_s"]) for r in seq_rows], dtype=np.float64)
    t_rel = t_abs - t_abs[0]

    raw_diffs = np.diff(t_rel)
    valid_diffs = raw_diffs[(raw_diffs >= 0.005) & (raw_diffs <= 0.20)]
    dt_fallback = float(np.median(valid_diffs)) if len(valid_diffs) > 0 else (1.0 / 30.0)
    dt_arr = np.empty(len(seq_rows), dtype=np.float64)
    dt_arr[0] = dt_fallback
    if len(seq_rows) > 1:
        dt_arr[1:] = np.clip(raw_diffs, 0.005, 0.20)

    cmds = np.array([float(r[cmd_col]) for r in seq_rows], dtype=np.float64)
    px_arr = np.array([float(r[px_col]) for r in seq_rows], dtype=np.float64)
    opt_ang_raw = np.degrees(np.arctan((px_arr - px0) / max(1.0, float(focal_px))))

    cmd_cum = np.cumsum(cmds)
    cmd_c = cmd_cum - float(np.mean(cmd_cum))
    opt_c = opt_ang_raw - float(np.mean(opt_ang_raw))
    dot_val = float(np.dot(cmd_c, opt_c))
    opt_sign = 1.0 if dot_val >= 0.0 else -1.0
    y_meas = opt_sign * opt_ang_raw

    return {
        "axis": axis,
        "t_rel": t_rel,
        "dt_arr": dt_arr,
        "cmds": cmds,
        "y_meas": y_meas,
        "opt_sign": opt_sign,
        "n_excite": len(excite_rows),
        "n_total": len(seq_rows),
    }


def _fit_single_axis(
    data: dict[str, Any],
    *,
    init_tau_pos_s: float,
    init_tau_neg_s: float,
    init_backlash_deg: float,
    deadband_deg: float,
    init_delay_s: float,
    max_speed_pos_dps: float | None,
    max_speed_neg_dps: float | None,
    asymmetric_tau: bool,
) -> dict[str, Any]:
    cmds = data["cmds"]
    dt_arr = data["dt_arr"]
    t_rel = data["t_rel"]
    y_meas = data["y_meas"]
    n_tot = len(y_meas)
    n_tr = max(25, min(n_tot - 10, int(0.70 * n_tot)))

    cmds_tr = cmds[:n_tr]
    dt_tr = dt_arr[:n_tr]
    t_tr = t_rel[:n_tr]
    y_tr = y_meas[:n_tr]

    delay_grid = np.linspace(0.015, 0.195, 16)
    grid_losses: list[tuple[float, float]] = []
    for d_cand in delay_grid:
        y_cand = simulate_axis_rollout(
            cmds_tr,
            dt_tr,
            gain=1.0,
            tau_pos_s=init_tau_pos_s,
            tau_neg_s=init_tau_neg_s,
            backlash_deg=init_backlash_deg,
            deadband_deg=deadband_deg,
            delay_s=float(d_cand),
            max_speed_pos_dps=max_speed_pos_dps,
            max_speed_neg_dps=max_speed_neg_dps,
            t_arr=t_tr,
        )
        rmse = float(np.sqrt(np.mean((y_tr - y_cand) ** 2)))
        grid_losses.append((rmse, float(d_cand)))

    grid_losses.sort(key=lambda item: item[0])
    seed_delays = [grid_losses[0][1]]
    for _loss, d_val in grid_losses[1:]:
        if abs(d_val - seed_delays[0]) >= 0.025:
            seed_delays.append(d_val)
            break
    if float(np.clip(init_delay_s, 0.015, 0.195)) not in seed_delays and len(seed_delays) < 2:
        seed_delays.append(float(np.clip(init_delay_s, 0.015, 0.195)))

    best_res = None
    best_cost = float("inf")

    if asymmetric_tau:
        lb = np.array([0.75, 0.004, 0.004, 0.0, 0.0], dtype=np.float64)
        ub = np.array([1.25, 0.250, 0.250, 4.5, 0.25], dtype=np.float64)

        def _resid(p: np.ndarray) -> np.ndarray:
            y_hat = simulate_axis_rollout(
                cmds_tr,
                dt_tr,
                gain=float(p[0]),
                tau_pos_s=float(p[1]),
                tau_neg_s=float(p[2]),
                backlash_deg=float(p[3]),
                deadband_deg=deadband_deg,
                delay_s=float(p[4]),
                max_speed_pos_dps=max_speed_pos_dps,
                max_speed_neg_dps=max_speed_neg_dps,
                t_arr=t_tr,
            )
            return y_hat - y_tr

        for d0 in seed_delays:
            p0 = np.clip(
                np.array([1.0, init_tau_pos_s, init_tau_neg_s, init_backlash_deg, d0], dtype=np.float64),
                lb + 1e-4,
                ub - 1e-4,
            )
            res = least_squares(
                _resid,
                p0,
                bounds=(lb, ub),
                method="trf",
                diff_step=2e-3,
                max_nfev=240,
            )
            if float(res.cost) < best_cost:
                best_cost = float(res.cost)
                best_res = res

        p_opt = best_res.x
        gain_opt = float(p_opt[0])
        tau_pos_opt = float(p_opt[1])
        tau_neg_opt = float(p_opt[2])
        bl_opt = float(p_opt[3])
        delay_opt = float(p_opt[4])
    else:
        lb = np.array([0.75, 0.004, 0.0, 0.0], dtype=np.float64)
        ub = np.array([1.25, 0.250, 4.5, 0.25], dtype=np.float64)

        def _resid(p: np.ndarray) -> np.ndarray:
            y_hat = simulate_axis_rollout(
                cmds_tr,
                dt_tr,
                gain=float(p[0]),
                tau_pos_s=float(p[1]),
                tau_neg_s=float(p[1]),
                backlash_deg=float(p[2]),
                deadband_deg=deadband_deg,
                delay_s=float(p[3]),
                max_speed_pos_dps=max_speed_pos_dps,
                max_speed_neg_dps=max_speed_neg_dps,
                t_arr=t_tr,
            )
            return y_hat - y_tr

        for d0 in seed_delays:
            p0 = np.clip(
                np.array([1.0, init_tau_pos_s, init_backlash_deg, d0], dtype=np.float64),
                lb + 1e-4,
                ub - 1e-4,
            )
            res = least_squares(
                _resid,
                p0,
                bounds=(lb, ub),
                method="trf",
                diff_step=2e-3,
                max_nfev=240,
            )
            if float(res.cost) < best_cost:
                best_cost = float(res.cost)
                best_res = res

        p_opt = best_res.x
        gain_opt = float(p_opt[0])
        tau_pos_opt = float(p_opt[1])
        tau_neg_opt = float(p_opt[1])
        bl_opt = float(p_opt[2])
        delay_opt = float(p_opt[3])

    # Tam acik-cevrim rollout (egitim/dogrulama sinirinda durum sifirlanmaz)
    y_sim = simulate_axis_rollout(
        cmds,
        dt_arr,
        gain=gain_opt,
        tau_pos_s=tau_pos_opt,
        tau_neg_s=tau_neg_opt,
        backlash_deg=bl_opt,
        deadband_deg=deadband_deg,
        delay_s=delay_opt,
        max_speed_pos_dps=max_speed_pos_dps,
        max_speed_neg_dps=max_speed_neg_dps,
        t_arr=t_rel,
    )

    tr_metrics = _compute_metrics(y_meas[:n_tr], y_sim[:n_tr])
    val_metrics = _compute_metrics(y_meas[n_tr:], y_sim[n_tr:])

    return {
        "n_tr": int(n_tr),
        "n_tot": int(n_tot),
        "opt_sign": float(data["opt_sign"]),
        "t_rel": t_rel,
        "y_meas": y_meas,
        "y_sim": y_sim,
        "gain": round(gain_opt, 4),
        "tau_pos_s": round(tau_pos_opt, 5),
        "tau_neg_s": round(tau_neg_opt, 5),
        "backlash_deg": round(bl_opt, 4),
        "deadband_deg": round(deadband_deg, 4),
        "delay_s": round(delay_opt, 5),
        "train_metrics": tr_metrics,
        "val_metrics": val_metrics,
    }


def fit_sysid_from_calibration_csv(
    csv_path: Path | str,
    report: dict[str, Any] | None = None,
) -> tuple[SysIDProfile, dict[str, Any]]:
    """
    Gercek kalibrasyon CSV dosyasindan SysIDProfile cikarir.
    SYSID_EXCITE fazlari mevcutsa 70/30 cok-adimli rollout fit uygular;
    yoksa statik/basamak kalibrasyon metriklerine geri duser.
    """
    csv_file = Path(csv_path)
    rows = _load_csv_rows(csv_file)
    if report is None:
        report = analyze_calibration_csv(csv_file)

    defaults = default_sysid_profile()
    st = report.get("static_baseline", {})
    bl = report.get("backlash", {})
    db = report.get("deadband", {})
    lt = report.get("latency_and_tau", {})
    sl = report.get("slew_speed_dps", {})

    dt_mean_s = _safe_float(st.get("dt_mean_ms"), defaults.dt_mean_s * 1000.0) / 1000.0
    dt_std_s = _safe_float(st.get("dt_std_ms"), 2.0) / 1000.0
    noise_x = _safe_float(st.get("tracker_noise_x_px"), defaults.optical_noise_x_px)
    noise_y = _safe_float(st.get("tracker_noise_y_px"), defaults.optical_noise_y_px)

    init_bl_pan = _safe_float(bl.get("pan", {}).get("mean_backlash_deg"), defaults.backlash_pan_deg)
    init_bl_tilt = _safe_float(bl.get("tilt", {}).get("mean_backlash_deg"), defaults.backlash_tilt_deg)
    db_pan = _safe_float(db.get("pan_same_dir_deadband_deg"), defaults.deadband_pan_deg)
    db_tilt = _safe_float(db.get("tilt_same_dir_deadband_deg"), defaults.deadband_tilt_deg)

    init_theta_s = _safe_float(lt.get("theta_fopdt_median_ms"), defaults.delay_mean_s * 1000.0) / 1000.0
    init_tau_pan_s = _safe_float(lt.get("tau_pan_ms"), defaults.tau_pan_s * 1000.0) / 1000.0
    init_tau_tilt_up_s = _safe_float(lt.get("tau_tilt_barrel_up_ms"), init_tau_pan_s * 1000.0) / 1000.0
    init_tau_tilt_down_s = _safe_float(lt.get("tau_tilt_barrel_down_ms"), init_tau_pan_s * 1000.0) / 1000.0

    meas_spd_pan_pos = sl.get("pan_pos_dps")
    meas_spd_pan_neg = sl.get("pan_neg_dps")
    meas_spd_tilt_up = sl.get("tilt_barrel_up_dps")
    meas_spd_tilt_down = sl.get("tilt_barrel_down_dps")

    fit_spd_pan = (
        0.5 * (float(meas_spd_pan_pos) + float(meas_spd_pan_neg))
        if (meas_spd_pan_pos is not None and meas_spd_pan_neg is not None)
        else None
    )
    fit_spd_tilt_up = float(meas_spd_tilt_up) if meas_spd_tilt_up is not None else None
    fit_spd_tilt_down = float(meas_spd_tilt_down) if meas_spd_tilt_down is not None else None

    max_spd_pan_pos = _safe_float(meas_spd_pan_pos, defaults.max_speed_pan_dps)
    max_spd_pan_neg = _safe_float(meas_spd_pan_neg, defaults.max_speed_pan_dps)
    max_spd_pan = 0.5 * (max_spd_pan_pos + max_spd_pan_neg)
    max_spd_tilt_up = _safe_float(meas_spd_tilt_up, defaults.max_speed_tilt_up_dps)
    max_spd_tilt_down = _safe_float(meas_spd_tilt_down, defaults.max_speed_tilt_down_dps)

    fx = float(report.get("fx_px") or CONFIG.optics.compute_fx(CONFIG.optics.default_width))
    fy = float(report.get("fy_px") or CONFIG.optics.compute_fy(CONFIG.optics.default_height))

    pan_data = _extract_excite_axis(rows, "pan", fx)
    tilt_data = _extract_excite_axis(rows, "tilt", fy)

    fit_details: dict[str, Any] = {}
    delays: list[float] = []

    gain_pan = 1.0
    tau_pan_s = init_tau_pan_s
    bl_pan = init_bl_pan

    gain_tilt = 1.0
    tau_tilt_up_s = init_tau_tilt_up_s
    tau_tilt_down_s = init_tau_tilt_down_s
    bl_tilt = init_bl_tilt

    val_summary: dict[str, Any] = {}

    if pan_data is not None:
        pan_fit = _fit_single_axis(
            pan_data,
            init_tau_pos_s=init_tau_pan_s,
            init_tau_neg_s=init_tau_pan_s,
            init_backlash_deg=init_bl_pan,
            deadband_deg=db_pan,
            init_delay_s=init_theta_s,
            max_speed_pos_dps=fit_spd_pan,
            max_speed_neg_dps=fit_spd_pan,
            asymmetric_tau=False,
        )
        fit_details["pan"] = pan_fit
        gain_pan = pan_fit["gain"]
        tau_pan_s = pan_fit["tau_pos_s"]
        bl_pan = pan_fit["backlash_deg"]
        delays.append(pan_fit["delay_s"])
        val_summary["pan"] = {
            "train": pan_fit["train_metrics"],
            "val": pan_fit["val_metrics"],
            "delay_s": pan_fit["delay_s"],
        }

    if tilt_data is not None:
        # opt_sign > 0 ise (+y_meas) = +cy_px = barrel_up; opt_sign < 0 ise (+y_meas) = -cy_px = barrel_down
        if tilt_data["opt_sign"] > 0.0:
            t_pos_init, t_neg_init = init_tau_tilt_up_s, init_tau_tilt_down_s
            s_pos_lim, s_neg_lim = fit_spd_tilt_up, fit_spd_tilt_down
        else:
            t_pos_init, t_neg_init = init_tau_tilt_down_s, init_tau_tilt_up_s
            s_pos_lim, s_neg_lim = fit_spd_tilt_down, fit_spd_tilt_up

        tilt_fit = _fit_single_axis(
            tilt_data,
            init_tau_pos_s=t_pos_init,
            init_tau_neg_s=t_neg_init,
            init_backlash_deg=init_bl_tilt,
            deadband_deg=db_tilt,
            init_delay_s=init_theta_s,
            max_speed_pos_dps=s_pos_lim,
            max_speed_neg_dps=s_neg_lim,
            asymmetric_tau=True,
        )
        fit_details["tilt"] = tilt_fit
        gain_tilt = tilt_fit["gain"]
        bl_tilt = tilt_fit["backlash_deg"]
        if tilt_fit["opt_sign"] > 0.0:
            tau_tilt_up_s = tilt_fit["tau_pos_s"]
            tau_tilt_down_s = tilt_fit["tau_neg_s"]
        else:
            tau_tilt_up_s = tilt_fit["tau_neg_s"]
            tau_tilt_down_s = tilt_fit["tau_pos_s"]
        delays.append(tilt_fit["delay_s"])
        val_summary["tilt"] = {
            "train": tilt_fit["train_metrics"],
            "val": tilt_fit["val_metrics"],
            "delay_s": tilt_fit["delay_s"],
        }

    if delays:
        delay_mean_s = float(np.mean(delays))
        delay_spread = 0.5 * abs(delays[0] - delays[1]) if len(delays) == 2 else 0.0
        delay_std_s = max(0.006, dt_std_s, delay_spread)
        fit_mode = "multi_step_rollout"
    else:
        delay_mean_s = init_theta_s
        delay_std_s = max(0.008, dt_std_s)
        fit_mode = "static_step_fallback"

    profile = SysIDProfile(
        schema_version="1.0",
        source_csv=str(csv_file),
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        fit_mode=fit_mode,
        dt_mean_s=round(dt_mean_s, 6),
        dt_std_s=round(dt_std_s, 6),
        delay_mean_s=round(delay_mean_s, 5),
        delay_std_s=round(delay_std_s, 5),
        tau_pan_s=round(tau_pan_s, 5),
        tau_tilt_up_s=round(tau_tilt_up_s, 5),
        tau_tilt_down_s=round(tau_tilt_down_s, 5),
        backlash_pan_deg=round(bl_pan, 4),
        backlash_tilt_deg=round(bl_tilt, 4),
        deadband_pan_deg=round(db_pan, 4),
        deadband_tilt_deg=round(db_tilt, 4),
        gain_pan=round(gain_pan, 4),
        gain_tilt=round(gain_tilt, 4),
        max_speed_pan_dps=round(max_spd_pan, 2),
        max_speed_tilt_up_dps=round(max_spd_tilt_up, 2),
        max_speed_tilt_down_dps=round(max_spd_tilt_down, 2),
        optical_noise_x_px=round(noise_x, 4),
        optical_noise_y_px=round(noise_y, 4),
        validation_metrics=val_summary,
    )
    return profile, fit_details


def plot_sysid_validation(
    profile: SysIDProfile,
    fit_details: dict[str, Any],
    out_path: Path | str,
) -> Path | None:
    """70/30 egitim/dogrulama bolumlerinde Gercek vs TurretEnv grafigi cizer."""
    if "pan" not in fit_details and "tilt" not in fit_details:
        return None

    apply_thesis_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    style_axes(list(axes.ravel()))

    axis_specs = [
        ("pan", "Pan Axis", 0),
        ("tilt", "Tilt Axis", 1),
    ]

    for axis_key, label, row_idx in axis_specs:
        ax_traj = axes[row_idx, 0]
        ax_err = axes[row_idx, 1]
        info = fit_details.get(axis_key)

        if info is None:
            ax_traj.text(
                0.5,
                0.5,
                f"No SYSID_EXCITE data for {label}",
                ha="center",
                va="center",
                transform=ax_traj.transAxes,
                fontsize=10.0,
                color=PALETTE["slate"],
            )
            ax_err.axis("off")
            continue

        t_rel = info["t_rel"]
        y_meas = info["y_meas"]
        y_sim = info["y_sim"]
        n_tr = info["n_tr"]
        t_split = float(t_rel[min(n_tr, len(t_rel) - 1)])
        vm = info["val_metrics"]

        ax_traj.plot(
            t_rel,
            y_meas,
            color=PALETTE["navy"],
            linewidth=1.8,
            label="Real Optical Angle",
        )
        ax_traj.plot(
            t_rel,
            y_sim,
            color=PALETTE["crimson"],
            linestyle="--",
            linewidth=1.6,
            label=f"TurretEnv Fit (Val R2={vm['r2']:.4f})",
        )
        ax_traj.axvline(
            t_split,
            color=PALETTE["slate"],
            linestyle=":",
            linewidth=1.4,
            label="70/30 Train/Val Split",
        )
        ax_traj.set_title(f"{label}: Open-Loop Multi-Step Rollout Fit")
        ax_traj.set_xlabel("Time (s)")
        ax_traj.set_ylabel("Optical Angle (deg)")
        ax_traj.legend(loc="best", fontsize=8.5)

        resid = y_meas - y_sim
        val_rmse = float(vm["rmse_deg"])
        ax_err.plot(t_rel, resid, color=PALETTE["purple"], linewidth=1.2, label="Residual (Real - Sim)")
        ax_err.axhline(0.0, color=PALETTE["charcoal"], linestyle="--", linewidth=0.9)
        ax_err.axhline(
            val_rmse,
            color=PALETTE["amber"],
            linestyle=":",
            linewidth=1.3,
            label=f"+/- Val RMSE ({val_rmse:.3f} deg)",
        )
        ax_err.axhline(-val_rmse, color=PALETTE["amber"], linestyle=":", linewidth=1.3)
        ax_err.axvline(t_split, color=PALETTE["slate"], linestyle=":", linewidth=1.3)
        ax_err.set_title(f"{label}: Residuals (Val Fit = {vm['fit_pct']:.1f}%, RMSE = {val_rmse:.3f} deg)")
        ax_err.set_xlabel("Time (s)")
        ax_err.set_ylabel("Error (deg)")
        ax_err.legend(loc="upper right", fontsize=8.5)

        if row_idx == 1:
            summary_txt = (
                f"tau_pan={profile.tau_pan_s * 1000:.1f} ms | "
                f"tau_tilt_up={profile.tau_tilt_up_s * 1000:.1f} ms | "
                f"tau_tilt_down={profile.tau_tilt_down_s * 1000:.1f} ms\n"
                f"backlash=(P {profile.backlash_pan_deg:.2f}, T {profile.backlash_tilt_deg:.2f}) deg | "
                f"delay={profile.delay_mean_s * 1000:.1f} +/- {profile.delay_std_s * 1000:.1f} ms"
            )
            ax_err.text(
                0.02,
                0.04,
                summary_txt,
                transform=ax_err.transAxes,
                fontsize=8.2,
                va="bottom",
                ha="left",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
            )

    fig.suptitle("Turret FCS Real System Identification — Multi-Step Rollout Validation", y=0.99)
    fig.tight_layout()
    return safe_savefig(fig, Path(out_path), dpi=300)


def format_sysid_summary(profile: SysIDProfile) -> str:
    """SysID profilini duz metin (LaTeX'siz) olarak ozetler."""
    lines = [
        "-" * 74,
        f"  REAL SYSID PROFIL OZETI ({profile.fit_mode})",
        "-" * 74,
        f"  - dt ortalama / std    : {profile.dt_mean_s * 1000:.2f} / {profile.dt_std_s * 1000:.2f} ms",
        f"  - Tasima gecikmesi     : {profile.delay_mean_s * 1000:.1f} +/- {profile.delay_std_s * 1000:.1f} ms",
        f"  - tau (Pan / TiltUp/Dn): {profile.tau_pan_s * 1000:.1f} / {profile.tau_tilt_up_s * 1000:.1f} / {profile.tau_tilt_down_s * 1000:.1f} ms",
        f"  - Backlash (Pan / Tilt): {profile.backlash_pan_deg:.3f} / {profile.backlash_tilt_deg:.3f} deg",
        f"  - Deadband (Pan / Tilt): {profile.deadband_pan_deg:.3f} / {profile.deadband_tilt_deg:.3f} deg",
        f"  - Gain (Pan / Tilt)    : {profile.gain_pan:.4f} / {profile.gain_tilt:.4f}",
    ]
    for ax in ("pan", "tilt"):
        vm = profile.validation_metrics.get(ax)
        if isinstance(vm, dict) and "val" in vm:
            v = vm["val"]
            lines.append(
                f"  - Dogrulama ({ax.upper():4s})     : RMSE={v['rmse_deg']:.4f} deg | R2={v['r2']:.4f} | Fit={v['fit_pct']:.2f}%"
            )
    lines.append("-" * 74)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gercek kalibrasyon CSV'sinden TurretEnv SysID profili uretir.")
    parser.add_argument("--csv", type=str, required=True, help="Kalibrasyon CSV dosya yolu.")
    parser.add_argument("--wall-dist", type=float, default=None, help="Duvar mesafesi gecersiz kilma (m).")
    parser.add_argument("--output-json", type=str, default=None, help="Cikti JSON yolu (varsayilan: CSV yani).")
    parser.add_argument("--plot-out", type=str, default=None, help="Dogrulama grafigi PNG yolu.")
    parser.add_argument("--promote-profile", action="store_true", help="turret_fcs/rl/sysid_profile.json olarak terfi et.")
    parser.add_argument("--no-plot", action="store_true", help="Dogrulama grafigi cizme.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    csv_path = Path(args.csv)
    report = analyze_calibration_csv(csv_path, wall_dist_m=args.wall_dist)
    profile, fit_details = fit_sysid_from_calibration_csv(csv_path, report=report)

    out_json = (
        Path(args.output_json)
        if args.output_json
        else csv_path.with_name(f"{csv_path.stem}_sysid_profile.json")
    )
    save_sysid_profile(profile, out_json)

    if not args.no_plot:
        plot_path = (
            Path(args.plot_out)
            if args.plot_out
            else csv_path.with_name(f"{csv_path.stem}_sysid_validation.png")
        )
        saved_plot = plot_sysid_validation(profile, fit_details, plot_path)
        if saved_plot is not None:
            print(f"[OK] SysID dogrulama grafigi: {saved_plot}")

    if args.promote_profile:
        promoted = save_sysid_profile(profile, DEFAULT_SYSID_PROFILE_PATH)
        print(f"[OK] Aktif TurretEnv profili guncellendi: {promoted}")

    print(format_sysid_summary(profile))
    print(f"[OK] SysID JSON: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
