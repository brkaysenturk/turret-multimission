"""Tek seferlik donanim optik ve dinamik kalibrasyon araci icin birim ve entegrasyon testleri."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from analysis.turret_fcs.system.matlab.export_ssot_params import export_ssot_params
from analysis.turret_fcs.system.python.fit_turret_env_sysid import (
    fit_sysid_from_calibration_csv,
    plot_sysid_validation,
)
from analysis.turret_fcs.system.python.hardware_optical_calibration import (
    CSV_COLUMNS,
    TemplateMarkTracker,
    analyze_calibration_csv,
    compute_monotonic_step,
    compute_safe_approach_amplitudes,
    generate_sysid_excitation_deltas,
    main,
)
from turret_fcs.config import CONFIG
from turret_fcs.rl.sysid_profile import (
    DEFAULT_SYSID_PROFILE_PATH,
    SysIDProfile,
    save_sysid_profile,
    simulate_axis_rollout,
)
from turret_fcs.rl.turret_env import TurretEnv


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


@pytest.mark.integration
def test_cli_analyze_mode_writes_report_json(tmp_path: Path):
    csv_path = tmp_path / "cli_calib.csv"
    _write_synthetic_calibration_csv(csv_path)

    existed_before = DEFAULT_SYSID_PROFILE_PATH.exists()
    rc = main(["--analyze", str(csv_path)])
    assert rc == 0

    report_path = tmp_path / "cli_calib_report.json"
    sysid_json = tmp_path / "cli_calib_sysid_profile.json"
    assert report_path.exists()
    assert sysid_json.exists()
    assert DEFAULT_SYSID_PROFILE_PATH.exists() == existed_before
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["backlash"]["pan"]["mean_backlash_deg"] == pytest.approx(1.65, abs=0.02)


def test_generate_sysid_excitation_deltas_bounds_and_determinism():
    for amp in (8.0, 2.5):
        d1 = generate_sysid_excitation_deltas(amp_deg=amp, fps=30.0, duration_s=14.0, max_step_deg=1.35, seed=2026)
        d2 = generate_sysid_excitation_deltas(amp_deg=amp, fps=30.0, duration_s=14.0, max_step_deg=1.35, seed=2026)
        assert d1 == d2
        assert len(d1) >= 400
        assert max(abs(v) for v in d1) <= 1.35 + 1e-6
        cum = np.cumsum(d1)
        assert np.max(np.abs(cum)) <= 0.85 * amp + 1e-3
        assert abs(float(cum[-1])) <= 1e-3


def _write_excite_calibration_csv(csv_path: Path) -> None:
    w, h = 1280, 720
    fx = CONFIG.optics.compute_fx(w)
    fy = CONFIG.optics.compute_fy(h)
    dt = 1.0 / 30.0
    cx0, cy0 = 640.0, 360.0
    rng = np.random.default_rng(123)
    rows: list[list[object]] = []
    t = 50.0
    fid = 1

    def emit(phase, sub_id, axis, direction, dp, dt_cmd, cx, cy):
        nonlocal t, fid
        rows.append(
            [
                f"{t:.6f}",
                fid,
                phase,
                sub_id,
                axis,
                direction,
                "0.000",
                "0.000",
                f"{dp:.4f}",
                f"{dt_cmd:.4f}",
                f"{t:.6f}",
                "0.00",
                "0.00",
                f"{cx:.4f}",
                f"{cy:.4f}",
                "0.9900",
                200,
                2500,
                w,
                h,
                "2.000",
            ]
        )
        t += dt
        fid += 1

    for _ in range(45):
        emit("STATIC_BASELINE", "static", "both", 0, 0.0, 0.0, cx0 + float(rng.normal(0.0, 0.20)), cy0 + float(rng.normal(0.0, 0.20)))

    # Pan excitation (simulating pan_invert=True -> +pan shifts cx_px negative)
    pan_deltas = generate_sysid_excitation_deltas(amp_deg=8.0, fps=30.0, duration_s=14.0, seed=2026)
    pan_seq = pan_deltas + [0.0] * 15
    y_pan = simulate_axis_rollout(
        pan_seq,
        dt,
        gain=1.0,
        tau_pos_s=0.032,
        tau_neg_s=0.032,
        backlash_deg=1.45,
        deadband_deg=0.10,
        delay_s=0.092,
    )
    for _ in range(12):
        emit("SYSID_PRE_HOLD", "pan_excite", "pan", 0, 0.0, 0.0, cx0, cy0)
    for idx, dp in enumerate(pan_seq):
        phase = "SYSID_EXCITE" if idx < len(pan_deltas) else "SYSID_POST_HOLD"
        cx = cx0 - fx * math.tan(math.radians(float(y_pan[idx]))) + float(rng.normal(0.0, 0.20))
        cy = cy0 + float(rng.normal(0.0, 0.20))
        emit(phase, "pan_excite", "pan", 1 if dp >= 0 else -1, dp, 0.0, cx, cy)

    # Tilt excitation (asymmetric: barrel_up=48 ms, barrel_down=24 ms, backlash=1.95 deg)
    tilt_deltas = generate_sysid_excitation_deltas(amp_deg=8.0, fps=30.0, duration_s=14.0, seed=2027)
    tilt_seq = tilt_deltas + [0.0] * 15
    y_tilt = simulate_axis_rollout(
        tilt_seq,
        dt,
        gain=1.0,
        tau_pos_s=0.048,
        tau_neg_s=0.024,
        backlash_deg=1.95,
        deadband_deg=0.10,
        delay_s=0.092,
    )
    for _ in range(12):
        emit("SYSID_PRE_HOLD", "tilt_excite", "tilt", 0, 0.0, 0.0, cx0, cy0)
    for idx, dt_cmd in enumerate(tilt_seq):
        phase = "SYSID_EXCITE" if idx < len(tilt_deltas) else "SYSID_POST_HOLD"
        cx = cx0 + float(rng.normal(0.0, 0.20))
        cy = cy0 + fy * math.tan(math.radians(float(y_tilt[idx]))) + float(rng.normal(0.0, 0.20))
        emit(phase, "tilt_excite", "tilt", 1 if dt_cmd >= 0 else -1, 0.0, dt_cmd, cx, cy)

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)


@pytest.mark.slow
@pytest.mark.integration
def test_fit_sysid_recovers_asymmetric_plant_and_plots(tmp_path: Path):
    csv_path = tmp_path / "hw_calib_excite.csv"
    _write_excite_calibration_csv(csv_path)

    profile, fit_details = fit_sysid_from_calibration_csv(csv_path)
    assert profile.fit_mode == "multi_step_rollout"
    assert profile.tau_pan_s == pytest.approx(0.032, abs=0.008)
    assert profile.tau_tilt_up_s == pytest.approx(0.048, abs=0.010)
    assert profile.tau_tilt_down_s == pytest.approx(0.024, abs=0.010)
    assert profile.tau_tilt_up_s > profile.tau_tilt_down_s
    assert profile.backlash_pan_deg == pytest.approx(1.45, abs=0.15)
    assert profile.backlash_tilt_deg == pytest.approx(1.95, abs=0.15)
    assert profile.delay_mean_s == pytest.approx(0.092, abs=0.010)

    for axis in ("pan", "tilt"):
        vm = profile.validation_metrics[axis]["val"]
        assert vm["r2"] > 0.98
        assert vm["rmse_deg"] < 0.20

    plot_out = plot_sysid_validation(profile, fit_details, tmp_path / "sysid_val.png")
    assert plot_out is not None and plot_out.exists()
    assert plot_out.stat().st_size > 10_000

    # CLI --analyze on excitation CSV also writes validation PNG without touching workspace sysid_profile.json
    existed_before = DEFAULT_SYSID_PROFILE_PATH.exists()
    rc = main(["--analyze", str(csv_path)])
    assert rc == 0
    assert (tmp_path / "hw_calib_excite_sysid_validation.png").exists()
    assert DEFAULT_SYSID_PROFILE_PATH.exists() == existed_before


def test_fit_sysid_fallback_without_excite(tmp_path: Path):
    csv_path = tmp_path / "no_excite.csv"
    _write_synthetic_calibration_csv(csv_path)

    profile, fit_details = fit_sysid_from_calibration_csv(csv_path)
    assert profile.fit_mode == "static_step_fallback"
    assert fit_details == {}
    assert profile.backlash_pan_deg == pytest.approx(1.65, abs=0.02)
    assert profile.backlash_tilt_deg == pytest.approx(1.90, abs=0.02)
    assert profile.tau_tilt_up_s > profile.tau_tilt_down_s


def test_turret_env_sysid_default_vs_loaded(tmp_path: Path):
    # Without workspace sysid_profile.json, defaults match CONFIG identically
    env_default = TurretEnv(enable_randomization=False)
    assert env_default.sysid_loaded is False
    assert env_default.servo_tau == pytest.approx(CONFIG.mount.servo_tau)
    assert env_default.backlash_deg == pytest.approx(CONFIG.actuator.backlash_deg)
    assert env_default.servo_deadband == pytest.approx(CONFIG.actuator.servo_deadband_deg)

    # With explicit asymmetric SysIDProfile, tilt-up (60 ms) lags more than tilt-down (20 ms)
    prof = SysIDProfile(
        fit_mode="multi_step_rollout",
        dt_mean_s=1.0 / 30.0,
        delay_mean_s=0.075,
        delay_std_s=0.008,
        tau_pan_s=0.032,
        tau_tilt_up_s=0.060,
        tau_tilt_down_s=0.020,
        backlash_pan_deg=0.0,
        backlash_tilt_deg=0.0,
        deadband_pan_deg=0.10,
        deadband_tilt_deg=0.10,
    )
    prof_path = save_sysid_profile(prof, tmp_path / "sysid_profile.json")

    env_up = TurretEnv(enable_randomization=False, sysid_profile=prof_path)
    assert env_up.sysid_loaded is True
    env_up.reset(seed=10)
    env_up.step([0.0, 1.0])
    step_up = abs(env_up.actual_tilt_step)

    env_down = TurretEnv(enable_randomization=False, sysid_profile=prof_path)
    env_down.reset(seed=10)
    env_down.step([0.0, -1.0])
    step_down = abs(env_down.actual_tilt_step)

    assert step_down > step_up > 0.0

    # Domain randomization around SysID center works cleanly
    env_dr = TurretEnv(enable_randomization=True, sysid_profile=prof_path)
    obs, _ = env_dr.reset(seed=7)
    assert obs.shape == (15,)
    assert 0.025 <= env_dr._active_delay_s <= 0.180
    obs2, rew, _, _, _ = env_dr.step([0.3, -0.2])
    assert obs2.shape == (15,)
    assert np.all(np.isfinite(obs2))
    assert math.isfinite(rew)


@pytest.mark.integration
def test_export_ssot_params_includes_sysid_and_preserves_plant(tmp_path: Path):
    out = export_ssot_params(output_path=tmp_path / "ssot_test.json")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "sysid" in payload
    assert payload["sysid"]["loaded"] is False
    assert payload["plant"]["tau_s"] == pytest.approx(CONFIG.mount.servo_tau)
    assert payload["plant"]["theta_s"] == pytest.approx(CONFIG.ballistics.system_latency_s)
