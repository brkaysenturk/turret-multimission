"""Statik gorsel kilit takipcileri (Basket Cup ve Dart Bullseye) icin ortak SSOT puanlama modulu.

Asama 1 Python on taramasi ve Asama 2 Webots Optuna optimizasyonu icin
ozdes puruzsuzluk ve dogruluk odakli degerlendirme metrikleri saglar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

STATIC_TRACKER_SCENARIO_DURATION_S: float = 3.5


def score_static_tracker_arrays(
    sim_t: np.ndarray,
    err_pan: np.ndarray,
    err_tilt: np.ndarray,
    is_locked: np.ndarray,
    cmd_pan: np.ndarray,
    cmd_tilt: np.ndarray,
    weight: float = 1.0,
    tail_window_s: float = 1.0,
) -> tuple[float, dict[str, Any]]:
    """Scores a static target lock-on trajectory identically across Basket and Dart."""
    sim_t = np.asarray(sim_t, dtype=float)
    err_pan = np.asarray(err_pan, dtype=float)
    err_tilt = np.asarray(err_tilt, dtype=float)
    is_locked = np.asarray(is_locked, dtype=int)
    cmd_pan = np.asarray(cmd_pan, dtype=float)
    cmd_tilt = np.asarray(cmd_tilt, dtype=float)

    if len(sim_t) < 15:
        return 999.0, {"error": "insufficient_detections", "count": int(len(sim_t))}

    err_tot = np.hypot(err_pan, err_tilt)

    # True settling time: moment after the last unlocked frame (stays locked until end)
    total_dur = float(sim_t[-1] - sim_t[0])
    if int(is_locked[-1]) == 0:
        settling_time = total_dur
    else:
        unlocked = np.where(is_locked == 0)[0]
        if len(unlocked) == 0:
            settling_time = 0.0
        else:
            settling_time = float(sim_t[int(unlocked[-1]) + 1] - sim_t[0])

    t_end = float(sim_t[-1])
    tail_mask = sim_t >= (t_end - float(tail_window_s))
    tail_rms = (
        float(np.sqrt(np.mean(err_tot[tail_mask] ** 2)))
        if np.any(tail_mask)
        else float(np.sqrt(np.mean(err_tot ** 2)))
    )

    init_sign_p = float(np.sign(err_pan[0])) if abs(err_pan[0]) > 1.0 else 0.0
    over_p = float(np.max(np.maximum(0.0, -init_sign_p * err_pan))) if init_sign_p != 0.0 else 0.0
    init_sign_t = float(np.sign(err_tilt[0])) if abs(err_tilt[0]) > 1.0 else 0.0
    over_t = float(np.max(np.maximum(0.0, -init_sign_t * err_tilt))) if init_sign_t != 0.0 else 0.0
    overshoot_deg = max(over_p, over_t)

    diff_p = np.diff(cmd_pan)
    diff_t = np.diff(cmd_tilt)
    moves_p = diff_p[np.abs(diff_p) >= 0.05]
    moves_t = diff_t[np.abs(diff_t) >= 0.05]
    flip_p = float(np.mean(np.sign(moves_p[1:]) != np.sign(moves_p[:-1])) * 100.0) if len(moves_p) > 2 else 0.0
    flip_t = float(np.mean(np.sign(moves_t[1:]) != np.sign(moves_t[:-1])) * 100.0) if len(moves_t) > 2 else 0.0
    flip_rate = 0.5 * (flip_p + flip_t)

    dd_p = np.diff(diff_p)
    dd_t = np.diff(diff_t)
    cmd_jerk = float(np.sqrt(np.mean(dd_p ** 2) + np.mean(dd_t ** 2))) if len(dd_p) > 0 else 0.0

    tail_lock_pct = float(np.mean(is_locked[tail_mask]) * 100.0) if np.any(tail_mask) else 0.0

    cost = (
        8.0 * tail_rms
        + 10.0 * overshoot_deg
        + 15.0 * (overshoot_deg ** 2)
        + 0.15 * settling_time
        + 0.35 * flip_rate
        + 1.50 * cmd_jerk
        + 6.0 * (1.0 - tail_lock_pct / 100.0)
    ) * float(weight)

    metrics = {
        "settling_time": round(settling_time, 3),
        "tail_rms": round(tail_rms, 3),
        "overshoot_deg": round(overshoot_deg, 3),
        "flip_rate": round(flip_rate, 2),
        "cmd_jerk": round(cmd_jerk, 4),
        "tail_lock_pct": round(tail_lock_pct, 1),
        "cost": round(cost, 3),
    }
    return float(cost), metrics
