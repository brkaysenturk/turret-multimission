"""PWM-atis hizi kalibrasyon tezgahi ve 240 FPS video cozumleyicisi icin birim ve entegrasyon testleri."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from analysis.turret_basket.calibration.measure_240fps_video import (
    append_measurement_csv,
    compute_tape_calibration,
    fit_shot_velocity,
    format_lookup_snippet,
    generate_calibration_plot,
    load_calibration_csv,
    summarize_by_pwm,
)
from analysis.turret_basket.calibration.pwm_fire_test import (
    CENTER_MAX_STEP_DEG,
    MAX_FIRE_PWM,
    MIN_FIRE_PWM,
    PWMFireBench,
)
from turret_fcs.protocol import (
    STATE_ESTOP,
    STATE_FIRING,
    STATE_LOCKED,
    STATE_TRACKING,
)


def test_pwm_bench_validation_and_midshot_lock():
    bench = PWMFireBench(initial_pwm=120)
    assert bench.target_pwm == 120

    for bad_pwm in (0, 49, 256, -10):
        ok, _ = bench.set_pwm(bad_pwm)
        assert not ok
        assert bench.target_pwm == 120

    ok, _ = bench.set_pwm(MIN_FIRE_PWM)
    assert ok and bench.target_pwm == MIN_FIRE_PWM
    ok, _ = bench.set_pwm(MAX_FIRE_PWM)
    assert ok and bench.target_pwm == MAX_FIRE_PWM

    ok, _ = bench.trigger_fire(now=10.0)
    assert ok
    ok_mid, _ = bench.set_pwm(180)
    assert not ok_mid


def test_pwm_bench_centering_step_without_inversion():
    # Within deadband -> zero step
    assert PWMFireBench.compute_center_step(0.10, -0.12) == (0.0, 0.0)
    assert PWMFireBench.compute_center_step(None, None) == (0.0, 0.0)

    # Positive error -> negative delta (direct drive, clamped to CENTER_MAX_STEP_DEG)
    dp, dt = PWMFireBench.compute_center_step(5.0, -0.4)
    assert dp == pytest.approx(-CENTER_MAX_STEP_DEG)
    assert dt == pytest.approx(0.4)


def test_pwm_bench_full_fire_sequence_and_abort_estop():
    bench = PWMFireBench(initial_pwm=160, spinup_s=1.0, fire_s=0.16, cooldown_s=0.30)

    # Off-center blocks fire once telemetry is known
    bench.step(0.0, 4.0, 0.0)
    ok_off, _ = bench.trigger_fire(now=0.1)
    assert not ok_off

    # Centered allows fire
    bench.step(0.2, 0.1, -0.1)
    ok_on, _ = bench.trigger_fire(now=0.3)
    assert ok_on
    assert bench.phase == "SPINUP"

    # Spin-up sends STATE_LOCKED with chosen PWM
    _, _, state, pwm, fired = bench.step(0.8, 0.0, 0.0)
    assert (state, pwm, fired) == (STATE_LOCKED, 160, False)

    # After 1.0 s -> transitions to FIRING and signals single shot
    _, _, state, pwm, fired = bench.step(1.31, 0.0, 0.0)
    assert (state, pwm, fired) == (STATE_FIRING, 160, True)
    assert bench.shot_count == 1

    # During fire window stays FIRING without incrementing shot_count
    _, _, state, pwm, fired = bench.step(1.40, 0.0, 0.0)
    assert (state, pwm, fired) == (STATE_FIRING, 160, False)
    assert bench.shot_count == 1

    # After fire_s -> COOLDOWN then IDLE with flywheels off
    _, _, state, pwm, fired = bench.step(1.50, 0.0, 0.0)
    assert (state, pwm, fired) == (STATE_TRACKING, 0, False)
    assert bench.phase == "COOLDOWN"

    _, _, state, pwm, fired = bench.step(1.85, 0.0, 0.0)
    assert (state, pwm, fired) == (STATE_TRACKING, 0, False)
    assert bench.phase == "IDLE"

    # Abort (N) during spin-up immediately stops without firing
    assert bench.trigger_fire(now=2.0)[0]
    assert bench.abort()
    assert bench.phase == "IDLE"
    assert bench.shot_count == 1
    _, _, state, pwm, _ = bench.step(2.1, 0.0, 0.0)
    assert (state, pwm) == (STATE_TRACKING, 0)

    # E-Stop (SPACE) latches STATE_ESTOP and blocks trigger
    assert bench.toggle_estop()
    _, _, state, pwm, _ = bench.step(2.2, 0.0, 0.0)
    assert (state, pwm) == (STATE_ESTOP, 0)
    assert not bench.trigger_fire(now=2.3)[0]
    assert not bench.toggle_estop()
    assert bench.phase == "IDLE"


def test_tape_calibration_and_two_point_velocity():
    px_per_m, unit = compute_tape_calibration((100.0, 200.0), (1100.0, 200.0), ref_dist_m=1.0)
    assert px_per_m == pytest.approx(1000.0)
    assert unit == pytest.approx((1.0, 0.0))

    # Diagonal tape placement still yields exact Euclidean scale
    px_per_m_diag, unit_diag = compute_tape_calibration((0.0, 0.0), (600.0, 800.0), ref_dist_m=1.0)
    assert px_per_m_diag == pytest.approx(1000.0)
    assert unit_diag == pytest.approx((0.6, 0.8))

    # Dart moves at exact 10.0 m/s across 24 frames @ 240 FPS (0.10 s -> 1.00 m = 1000 px)
    m = fit_shot_velocity(
        points=[(10, 120.0, 200.0), (34, 1120.0, 200.0)],
        origin_xy=(100.0, 200.0),
        axis_unit=unit,
        px_per_m=px_per_m,
        fps=240.0,
        pwm=200,
        drag_k=0.0404,
        muzzle_offset_m=0.15,
    )
    assert m.v_avg_mps == pytest.approx(10.0, rel=1e-6)
    assert m.dt_s == pytest.approx(0.10, rel=1e-6)
    assert m.dx_m == pytest.approx(1.00, rel=1e-6)
    assert m.r_squared == pytest.approx(1.0)
    assert m.rmse_mm == pytest.approx(0.0, abs=1e-6)
    assert m.x_mid_m == pytest.approx(0.15 + 0.52, rel=1e-6)
    assert m.v0_mps == pytest.approx(10.0 * math.exp(0.0404 * 0.67), rel=1e-6)


def test_multipoint_ols_velocity_and_validation():
    px_per_m, unit = compute_tape_calibration((100.0, 300.0), (1100.0, 300.0), ref_dist_m=1.0)
    # True speed = 8.0 m/s -> 8000 px/s -> 33.333 px/frame @ 240 FPS
    pts = [
        (5, 100.0, 300.0),
        (11, 301.0, 300.0),
        (17, 499.0, 301.0),
        (23, 700.5, 299.5),
        (29, 900.0, 300.0),
    ]
    m = fit_shot_velocity(
        points=pts,
        origin_xy=(100.0, 300.0),
        axis_unit=unit,
        px_per_m=px_per_m,
        fps=240.0,
        pwm=160,
    )
    assert m.v_avg_mps == pytest.approx(8.0, abs=0.05)
    assert m.r_squared > 0.999
    assert m.rmse_mm < 2.0

    with pytest.raises(ValueError):
        fit_shot_velocity([(5, 100.0, 300.0)], (100.0, 300.0), unit, px_per_m, 240.0, 160)
    with pytest.raises(ValueError):
        fit_shot_velocity([(5, 100.0, 300.0), (5, 200.0, 300.0)], (100.0, 300.0), unit, px_per_m, 240.0, 160)


@pytest.mark.integration
def test_csv_summary_snippet_and_plot(tmp_path: Path):
    csv_path = tmp_path / "cal.csv"
    out_png = tmp_path / "cal.png"

    px_per_m, unit = compute_tape_calibration((0.0, 0.0), (1000.0, 0.0), ref_dist_m=1.0)
    for pwm, speed in [(80, 4.0), (80, 4.2), (160, 7.8), (160, 8.0), (240, 11.4)]:
        dx_px = speed * 0.1 * 1000.0  # 24 frames @ 240 FPS = 0.1 s
        m = fit_shot_velocity(
            points=[(0, 0.0, 0.0), (24, dx_px, 0.0)],
            origin_xy=(0.0, 0.0),
            axis_unit=unit,
            px_per_m=px_per_m,
            fps=240.0,
            pwm=pwm,
        )
        append_measurement_csv(csv_path, m, video_name="test.mp4", fps=240.0, ref_dist_m=1.0, voltage_v=7.4)

    rows = load_calibration_csv(csv_path)
    assert len(rows) == 5

    summary = summarize_by_pwm(rows)
    assert [s["pwm"] for s in summary] == [80, 160, 240]
    assert summary[0]["n"] == 2
    assert summary[1]["v_avg_mean"] == pytest.approx(7.9, abs=1e-3)

    snippet = format_lookup_snippet(summary)
    assert "MEASURED_PWMS = [80, 160, 240]" in snippet
    assert "Lineer Fit" in snippet

    saved = generate_calibration_plot(rows, out_png)
    assert saved.exists()
    assert saved.stat().st_size > 0
