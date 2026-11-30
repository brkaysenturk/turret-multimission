"""Unit tests for the one-shot hardware optical & dynamic calibration tool."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from analysis.turret_fcs.system.python.hardware_optical_calibration import (
    CSV_COLUMNS,
    TemplateMarkTracker,
    analyze_calibration_csv,
    compute_monotonic_step,
    compute_safe_approach_amplitudes,
    main,
)
from turret_fcs.config import CONFIG


def _render_wall_with_cross(
    width: int,
    height: int,
    cx: float,
    cy: float,
    arm_half: int = 22,
    thickness: int = 7,
) -> np.ndarray:
    """Generates a bright wall image with a crisp dark '+' mark at sub-pixel (cx, cy)."""
    img = np.full((height, width), 235, dtype=np.uint8)
    # Render on a 4x supersampled canvas around the mark for smooth sub-pixel shifts
    scale = 8
    x0 = max(0, int(math.floor(cx - arm_half - 10)))
    y0 = max(0, int(math.floor(cy - arm_half - 10)))
    x1 = min(width, int(math.ceil(cx + arm_half + 10)))
    y1 = min(height, int(math.ceil(cy + arm_half + 10)))
    patch_hi = np.full(((y1 - y0) * scale, (x1 - x0) * scale), 235, dtype=np.uint8)
    lx = int(round((cx - x0 + 0.5) * scale - 0.5))
    ly = int(round((cy - y0 + 0.5) * scale - 0.5))
    ah = arm_half * scale
    th = max(2, (thickness * scale) // 2)
    patch_hi[max(0, ly - th) : ly + th + 1, max(0, lx - ah) : lx + ah + 1] = 20
    patch_hi[max(0, ly - ah) : ly + ah + 1, max(0, lx - th) : lx + th + 1] = 20
    patch_lo = cv2.resize(patch_hi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = patch_lo
    return img


def test_template_mark_tracker_subpixel_accuracy_and_fallback():
    w, h = 1280, 720
    cx0, cy0 = 640.0, 360.0
    frame0 = _render_wall_with_cross(w, h, cx0, cy0)

    tracker = TemplateMarkTracker(search_radius_px=120, min_score=0.55)
    tracker.initialize(frame0, (int(cx0) - 35, int(cy0) - 35, 71, 71))

    # Small sub-pixel shift within local window
    cx1, cy1 = 652.35, 352.40
    res1 = tracker.update(_render_wall_with_cross(w, h, cx1, cy1))
    assert res1.found
    assert res1.score > 0.90
    assert res1.cx == pytest.approx(cx1, abs=0.25)
    assert res1.cy == pytest.approx(cy1, abs=0.25)

    # Large jump outside search_radius_px -> exercises full-frame fallback
    cx2, cy2 = 420.60, 495.25
    res2 = tracker.update(_render_wall_with_cross(w, h, cx2, cy2))
    assert res2.found
    assert res2.score > 0.90
    assert res2.cx == pytest.approx(cx2, abs=0.25)
    assert res2.cy == pytest.approx(cy2, abs=0.25)


def test_compute_monotonic_step_never_overshoots_or_reverses():
    # Positive approach from -5.0 -> 0.0
    assert compute_monotonic_step(-5.0, 0.0, +1, max_step_deg=0.5) == pytest.approx(0.5)
    assert compute_monotonic_step(-0.2, 0.0, +1, max_step_deg=0.5) == pytest.approx(0.2)
    assert compute_monotonic_step(-0.04, 0.0, +1, max_step_deg=0.5, tol_deg=0.06) == 0.0
    assert compute_monotonic_step(0.10, 0.0, +1, max_step_deg=0.5) == 0.0

    # Negative approach from +5.0 -> 0.0
    assert compute_monotonic_step(5.0, 0.0, -1, max_step_deg=0.5) == pytest.approx(-0.5)
    assert compute_monotonic_step(0.25, 0.0, -1, max_step_deg=0.5) == pytest.approx(-0.25)
    assert compute_monotonic_step(-0.10, 0.0, -1, max_step_deg=0.5) == 0.0


def test_safe_approach_amplitude_clamps_offcenter_roi():
    fx = CONFIG.optics.compute_fx(1280)
    fy = CONFIG.optics.compute_fy(720)

    # Well centered -> preserves full 10.0 deg amplitude
    p_amp, t_amp = compute_safe_approach_amplitudes(640.0, 360.0, 1280, 720, fx, fy, 10.0, 10.0)
    assert p_amp == pytest.approx(10.0)
    assert t_amp == pytest.approx(10.0)

    # Near top edge -> tilt amplitude safely reduced so mark never leaves frame
    p_amp2, t_amp2 = compute_safe_approach_amplitudes(640.0, 120.0, 1280, 720, fx, fy, 10.0, 10.0)
    assert p_amp2 == pytest.approx(10.0)
    assert 2.0 <= t_amp2 < 5.0


def _write_synthetic_calibration_csv(csv_path: Path) -> None:
    w, h = 1280, 720
    fx = CONFIG.optics.compute_fx(w)
    fy = CONFIG.optics.compute_fy(h)
    dt = 1.0 / 30.0
    t = 100.0
    fid = 1
    cx0, cy0 = 640.0, 360.0
    rng = np.random.default_rng(42)

    rows: list[list[object]] = []

    def emit(
        phase: str,
        sub_id: str,
        axis: str,
        direction: int,
        t_pan: float,
        t_tilt: float,
        dp: float,
        dt_cmd: float,
        t_cmd: float,
        cx: float,
        cy: float,
        luna_cm: int = 204,
    ) -> None:
        nonlocal t, fid
        rows.append(
            [
                f"{t:.6f}",
                fid,
                phase,
                sub_id,
                axis,
                direction,
                f"{t_pan:.3f}",
                f"{t_tilt:.3f}",
                f"{dp:.3f}",
                f"{dt_cmd:.3f}",
                f"{t_cmd:.6f}",
                f"{t_pan:.2f}",
                f"{t_tilt:.2f}",
                f"{cx:.4f}",
                f"{cy:.4f}",
                "0.9900",
                luna_cm,
                2500,
                w,
                h,
                "2.000",
            ]
        )
        t += dt
        fid += 1

    # 1. Static baseline: 60 frames (~2 s), +4.0 cm TF-Luna offset
    for _ in range(60):
        emit(
            "STATIC_BASELINE",
            "static",
            "both",
            0,
            0.0,
            0.0,
            0.0,
            0.0,
            t,
            cx0 + float(rng.normal(0.0, 0.25)),
            cy0 + float(rng.normal(0.0, 0.25)),
            luna_cm=204,
        )

    # 2. Pan backlash = 1.65 deg (2 cycles)
    pan_bl_px = fx * math.tan(math.radians(1.65))
    for c in (1, 2):
        for _ in range(15):
            emit("PAN_NEG_HOLD", f"pan_c{c}", "pan", 1, 0.0, 0.0, 0.0, 0.0, t, cx0 - pan_bl_px * 0.5, cy0)
        for _ in range(15):
            emit("PAN_POS_HOLD", f"pan_c{c}", "pan", -1, 0.0, 0.0, 0.0, 0.0, t, cx0 + pan_bl_px * 0.5, cy0)

    # 3. Pan reverse breakaway = 1.80 deg (step_09), same-dir deadband = 0.20 deg (step_02)
    pan_base_rev = cx0 + pan_bl_px * 0.5
    for idx in range(1, 13):
        ang = idx * 0.2
        shift = 0.0 if ang < 1.80 - 1e-6 else -fx * math.tan(math.radians(ang - 1.65))
        for _ in range(6):
            emit("PAN_REV_DEADBAND", f"step_{idx:02d}", "pan", 1, ang, 0.0, 0.0, 0.0, t, pan_base_rev + shift, cy0)

    for _ in range(10):
        emit("PAN_SAMEDIR_HOLD", "pan_sd", "pan", 1, 0.0, 0.0, 0.0, 0.0, t, cx0, cy0)
    for idx in range(1, 8):
        ang = idx * 0.1
        shift = 0.0 if ang < 0.20 - 1e-6 else -fx * math.tan(math.radians(ang))
        for _ in range(6):
            emit("PAN_SAMEDIR_DEADBAND", f"step_{idx:02d}", "pan", 1, ang, 0.0, 0.0, 0.0, t, cx0 + shift, cy0)

    # 4. Tilt backlash = 1.90 deg (2 cycles)
    tilt_bl_px = fy * math.tan(math.radians(1.90))
    for c in (1, 2):
        for _ in range(15):
            emit("TILT_NEG_HOLD", f"tilt_c{c}", "tilt", 1, 0.0, 0.0, 0.0, 0.0, t, cx0, cy0 - tilt_bl_px * 0.5)
        for _ in range(15):
            emit("TILT_POS_HOLD", f"tilt_c{c}", "tilt", -1, 0.0, 0.0, 0.0, 0.0, t, cx0, cy0 + tilt_bl_px * 0.5)

    # 5. Tilt reverse breakaway = 2.00 deg (step_10), same-dir deadband = 0.30 deg (step_03)
    tilt_base_rev = cy0 + tilt_bl_px * 0.5
    for idx in range(1, 13):
        ang = idx * 0.2
        shift = 0.0 if ang < 2.00 - 1e-6 else fy * math.tan(math.radians(ang - 1.90))
        for _ in range(6):
            emit("TILT_REV_DEADBAND", f"step_{idx:02d}", "tilt", 1, 0.0, ang, 0.0, 0.0, t, cx0, tilt_base_rev + shift)

    for _ in range(10):
        emit("TILT_SAMEDIR_HOLD", "tilt_sd", "tilt", 1, 0.0, 0.0, 0.0, 0.0, t, cx0, cy0)
    for idx in range(1, 8):
        ang = idx * 0.1
        shift = 0.0 if ang < 0.30 - 1e-6 else fy * math.tan(math.radians(ang))
        for _ in range(6):
            emit("TILT_SAMEDIR_DEADBAND", f"step_{idx:02d}", "tilt", 1, 0.0, ang, 0.0, 0.0, t, cx0, cy0 + shift)

    # 6. Step latency = 95 ms; tau_pan = 30 ms, tau_tilt_up = 45 ms, tau_tilt_down = 25 ms
    theta_s = 0.095
    step_specs = [
        ("pan", 1, "pan_pos_1", 0.030, -1.0),
        ("pan", -1, "pan_neg_1", 0.030, 1.0),
        ("tilt", 1, "tilt_pos_1", 0.045, 1.0),    # barrel_up -> +dy
        ("tilt", -1, "tilt_neg_1", 0.025, -1.0),  # barrel_down -> -dy
    ]
    for axis, direction, sub_id, tau_s, opt_sign in step_specs:
        focal = fx if axis == "pan" else fy
        amp_px = focal * math.tan(math.radians(1.5))
        for _ in range(12):
            emit("STEP_PRE_HOLD", sub_id, axis, direction, 0.0, 0.0, 0.0, 0.0, t, cx0, cy0)
        t_cmd = t
        for k in range(20):
            tau_resp = 0.0 if (t - t_cmd) < theta_s else amp_px * (1.0 - math.exp(-((t - t_cmd) - theta_s) / tau_s))
            cx = cx0 + (opt_sign * tau_resp if axis == "pan" else 0.0)
            cy = cy0 + (opt_sign * tau_resp if axis == "tilt" else 0.0)
            phase = "STEP_PULSE" if k == 0 else "STEP_POST_HOLD"
            emit(phase, sub_id, axis, direction, 0.0, 0.0, 0.0, 0.0, t_cmd, cx, cy)

    # 7. Asymmetric slew speed (pan=58, tilt_up=42, tilt_down=59 deg/s)
    slew_specs = [
        ("pan", 1, "pan_pos_1", 58.0, -1.0),
        ("pan", -1, "pan_neg_1", 58.0, 1.0),
        ("tilt", 1, "tilt_pos_1", 42.0, 1.0),    # barrel_up
        ("tilt", -1, "tilt_neg_1", 59.0, -1.0),  # barrel_down
    ]
    for axis, direction, sub_id, speed_dps, opt_sign in slew_specs:
        focal = fx if axis == "pan" else fy
        for k in range(10):
            ang_deg = speed_dps * (k * dt)
            shift_px = opt_sign * focal * math.tan(math.radians(ang_deg))
            cx = cx0 + (shift_px if axis == "pan" else 0.0)
            cy = cy0 + (shift_px if axis == "tilt" else 0.0)
            emit("SLEW_RAMP", sub_id, axis, direction, 0.0, 0.0, 0.0, 0.0, t, cx, cy)

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)


def test_analyze_calibration_csv_recovers_all_synthetic_metrics(tmp_path: Path):
    csv_path = tmp_path / "synthetic_hw_calib.csv"
    _write_synthetic_calibration_csv(csv_path)

    report = analyze_calibration_csv(csv_path)
    st = report["static_baseline"]
    assert st["fps_mean"] == pytest.approx(30.0, abs=0.5)
    assert st["luna_offset_cm"] == pytest.approx(4.0, abs=0.1)
    assert st["tracker_noise_x_px"] < 0.5

    assert report["backlash"]["pan"]["mean_backlash_deg"] == pytest.approx(1.65, abs=0.02)
    assert report["backlash"]["tilt"]["mean_backlash_deg"] == pytest.approx(1.90, abs=0.02)

    db = report["deadband"]
    assert db["pan_reverse_breakaway_deg"] == pytest.approx(1.80, abs=0.05)
    assert db["pan_same_dir_deadband_deg"] == pytest.approx(0.20, abs=0.05)
    assert db["tilt_reverse_breakaway_deg"] == pytest.approx(2.00, abs=0.05)
    assert db["tilt_same_dir_deadband_deg"] == pytest.approx(0.30, abs=0.05)

    lt = report["latency_and_tau"]
    assert lt["theta_fopdt_median_ms"] == pytest.approx(95.0, abs=5.0)
    assert lt["tau_pan_ms"] == pytest.approx(30.0, abs=4.0)
    assert lt["tau_tilt_barrel_up_ms"] == pytest.approx(45.0, abs=5.0)
    assert lt["tau_tilt_barrel_down_ms"] == pytest.approx(25.0, abs=5.0)

    sl = report["slew_speed_dps"]
    assert sl["pan_pos_dps"] == pytest.approx(58.0, abs=1.0)
    assert sl["pan_neg_dps"] == pytest.approx(58.0, abs=1.0)
    assert sl["tilt_barrel_up_dps"] == pytest.approx(42.0, abs=1.0)
    assert sl["tilt_barrel_down_dps"] == pytest.approx(59.0, abs=1.0)


def test_cli_analyze_mode_writes_report_json(tmp_path: Path):
    csv_path = tmp_path / "cli_calib.csv"
    _write_synthetic_calibration_csv(csv_path)

    rc = main(["--analyze", str(csv_path)])
    assert rc == 0

    report_path = tmp_path / "cli_calib_report.json"
    assert report_path.exists()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["backlash"]["pan"]["mean_backlash_deg"] == pytest.approx(1.65, abs=0.02)
