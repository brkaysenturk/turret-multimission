"""Regression tests for FCS, Basket, Dart, and Platform audit fixes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from turret_basket.engagement import BasketEngagement
from turret_basket.rl.cup_env import simulate_cup_shot, solve_basket_baseline
from turret_basket.rl_ballistics import compute_basket_3d_geometry
from turret_dart.config import CONFIG as DART_CONFIG
from turret_dart.engagement import DartEngagement
from turret_dart.rl_ballistics import RLBallistics as DartBallistics
from turret_dart.rl_ballistics import _predict_crosswind_drift_m
from turret_fcs.config import CONFIG
from turret_fcs.engagement import EngagementManager
from turret_fcs.fcs_manager import FCSManager
from turret_fcs.kalman_filter import ServoMotionEstimator
from turret_fcs.p_controller import PController
from turret_fcs.rl_controller import RLController
from turret_fcs.target_selector import TargetSelector
from turret_fcs.velocity_ff import VelocityFeedforward


class _DummyYoloBox:
    """Minimal Ultralytics-like box stub for TargetSelector unit tests."""

    def __init__(self, x1: float, y1: float, x2: float, y2: float, conf: float, track_id: float, cls_id: float = 0.0):
        self.xyxy = np.array([[x1, y1, x2, y2]], dtype=float)
        self.conf = np.array([conf], dtype=float)
        self.id = np.array([track_id], dtype=float)
        self.cls = np.array([cls_id], dtype=float)


def test_p_controller_vff_feedback_separation_and_ramp_tracking():
    """P+VFF separation avoids in-flight blind zone and tracks 15 deg/s ramp below 1.0 deg."""
    ctrl = PController()
    ctrl.record_applied(0.80, 0.50, dt=1.0 / 30.0, vff_pan=0.50, vff_tilt=0.35)
    assert ctrl.cmd_hist_pan_1 == pytest.approx(0.30, abs=1e-9)
    assert ctrl.cmd_hist_tilt_1 == pytest.approx(0.15, abs=1e-9)

    vff = VelocityFeedforward(enabled=True)
    vx_deg, vy_deg = vff.compute(vx_px_s=0.0, vy_px_s=500.0, fx=1411.0, fy=1411.0, dt=1.0 / 30.0)
    assert vx_deg == 0.0
    assert abs(vy_deg) <= vff.max_tilt_speed_deg_s * (1.0 / 30.0) + 1e-9

    # Closed-loop 15 deg/s ramp with 96 ms delay + 30 ms ZOH lag + 1.61 deg backlash
    fx = fy = 1411.0
    cx, cy = 640.0, 360.0
    dt = 1.0 / 30.0
    fcs = FCSManager(control_mode="P")
    fcs.vff.set_enabled(True)
    fcs.sync_turret_pose(0.0, 0.0, force=True)

    cmd_p = 0.0
    lag_p = 0.0
    bl_p = 0.0
    half_bl = 0.5 * CONFIG.actuator.backlash_deg
    alpha_zoh = 1.0 - math.exp(-dt / CONFIG.mount.servo_tau)
    delay_q = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    errs = []

    for k in range(130):
        t_world_p = 15.0 * (k * dt)
        cam_target_p, cam_turret_p = delay_q.pop(0)
        e_true = cam_target_p - cam_turret_p
        px = cx + fx * math.tan(math.radians(e_true))
        bx = [px - 25.0, cy - 25.0, px + 25.0, cy + 25.0]
        dp, _ = fcs.update(bx, cx, cy, fx, fy, dt, is_firing=False, dist_cm=200)
        cmd_p = float(np.clip(cmd_p + dp, -75.0, 75.0))
        q_p = round(cmd_p / 0.1) * 0.1
        lag_p += alpha_zoh * (q_p - lag_p)
        diff = lag_p - bl_p
        if abs(diff) > half_bl:
            bl_p = lag_p - math.copysign(half_bl, diff)
        delay_q.append((t_world_p, bl_p))
        if k >= 60:
            errs.append(abs(t_world_p - bl_p))

    assert max(errs) < 1.0
    assert float(np.mean(errs)) < 0.9


def test_rl_controller_klein_symmetry_and_zoh_gear_dir():
    """RLController enforces 4-quadrant Klein-group symmetry and TurretEnv ZOH gear_dir."""
    rl = RLController()
    obs_pairs = [
        (0.25, 0.12, 0.18, -0.09, -0.35, 0.20, 0.40, -0.15),
        (-0.42, 0.31, -0.11, 0.27, 0.55, -0.40, 0.10, 0.25),
    ]
    for ex, ey, dex, dey, ah1p, ah1t, ah2p, ah2t in obs_pairs:
        base_obs = np.array(
            [ex, ey, dex, dey, 0.2, ah1p, ah1t, ah2p, ah2t, ah1p, ah1t, ah2p, ah2t, 0.5, -0.25],
            dtype=np.float32,
        )
        p_neg = np.array(
            [-ex, ey, -dex, dey, 0.2, -ah1p, ah1t, -ah2p, ah2t, -ah1p, ah1t, -ah2p, ah2t, -0.5, -0.25],
            dtype=np.float32,
        )
        t_neg = np.array(
            [ex, -ey, dex, -dey, 0.2, ah1p, -ah1t, ah2p, -ah2t, ah1p, -ah1t, ah2p, -ah2t, 0.5, 0.25],
            dtype=np.float32,
        )
        pt_neg = -base_obs.copy()
        pt_neg[4] = 0.2

        a0 = rl.model.predict(base_obs, deterministic=True)[0]
        ap = rl.model.predict(p_neg, deterministic=True)[0]
        at = rl.model.predict(t_neg, deterministic=True)[0]
        apt = rl.model.predict(pt_neg, deterministic=True)[0]

        assert float(abs(a0[0] + ap[0])) < 1e-6
        assert float(abs(a0[1] - ap[1])) < 1e-6
        assert float(abs(a0[0] - at[0])) < 1e-6
        assert float(abs(a0[1] + at[1])) < 1e-6
        assert float(abs(a0[0] + apt[0])) < 1e-6
        assert float(abs(a0[1] + apt[1])) < 1e-6

    # Pure pan stimulus must produce zero tilt leak and zero-origin must give zero action
    zero_obs = np.zeros(15, dtype=np.float32)
    zero_obs[4] = 0.2
    assert np.allclose(rl.model.predict(zero_obs, deterministic=True)[0], 0.0, atol=1e-6)
    pan_only = np.array([0.35, 0.0, 0.15, 0.0, 0.2, 0.3, 0.0, 0.2, 0.0, 0.1, 0.0, 0.0, 0.0, 0.4, 0.0], dtype=np.float32)
    assert abs(float(rl.model.predict(pan_only, deterministic=True)[0][1])) < 1e-6

    # ZOH gear_dir updates gradually across backlash deadzone
    rl.reset()
    rl.record_applied(1.5, 0.0, dt=1.0 / 30.0)
    assert rl.gear_dir_pan > 0.0


def test_kalman_warm_ego_queue_target_selector_and_engagement_now_zero():
    """Verify patrol-to-track ego advance, selector pending cleanup, and engagement now=0.0 safety."""
    est = ServoMotionEstimator(delay_frames=3)
    est.command(1.2, 0.0)
    for _ in range(4):
        est.advance(1.0 / 30.0, 1411.0, 1411.0)
    assert est.reported[0] > 0.0

    # TargetSelector clears stale _pending when detections disappear
    sel = TargetSelector(acquisition_frames=2, max_lost_frames=2)
    box = _DummyYoloBox(600.0, 320.0, 680.0, 400.0, conf=0.9, track_id=7.0)
    assert sel.select_best_target([box], 640, 360) is None
    assert sel._pending is not None
    assert sel.select_best_target([], 640, 360) is None
    assert sel._pending is None

    # EngagementManager handles now=0.0 safely and does not abort during FIRING pulse
    eng = EngagementManager()
    ok_trig, _ = eng.trigger(now=0.0, is_locked=True, is_range_valid=True, hit_probability=80.0)
    assert ok_trig is True
    assert eng.is_firing_sequence is True
    assert eng.update(now=eng.spinup_duration + 0.02, is_locked=True, target_present=True).phase == "SETTLE"
    st_fire = eng.update(
        now=eng.spinup_duration + eng.settle_time_s + 0.02, is_locked=False, target_present=False
    )
    assert st_fire.phase == "FIRING"


def test_basket_extreme_baseline_and_engagement_recover_open_loop():
    """Extreme elevation basket baseline finds feasible shot and RECOVER runs open-loop from now=0.0."""
    tilt_hi, spd_hi = solve_basket_baseline(dist_m=1.0, delta_z_m=0.35)
    ok_hi, miss_hi, _, _, _, _ = simulate_cup_shot(
        dist_m=1.0,
        v0=spd_hi,
        theta_launch_rad=math.radians(tilt_hi),
        table_rel_y=-0.15,
        rim_rel_y=0.35,
    )
    assert ok_hi is True
    assert miss_hi <= 0.02

    d_f, dz = compute_basket_3d_geometry(dist_m=1.80, cam_tilt_deg=-10.0)
    assert d_f > 1.0 and dz < 0.0

    eng = BasketEngagement(spinup_time_s=0.10, settle_time_s=0.10, firing_pulse_s=0.08, recovery_time_s=0.20)
    ok, _ = eng.trigger(now=0.0, tilt_at_lock=0.0, fire_speed=6.0, fire_tilt=22.0, super_elevation=22.0)
    assert ok is True
    assert eng.update(now=0.12, current_tilt=22.0).phase == "SETTLE"
    assert eng.update(now=0.22, current_tilt=22.0).phase == "FIRING"
    st_rec = eng.update(now=0.32, current_tilt=22.0)
    assert st_rec.phase == "RECOVER"
    assert st_rec.step_tilt < 0.0


def test_dart_quadratic_wind_ilc_and_engagement_recover():
    """Dart quadratic crosswind ILC converges within 2-3 shots and DartEngagement triggers at now=0.0."""
    ballistics = DartBallistics(mode="real")
    lp = ballistics.compute_launch_parameters(dist_m=1.80, delta_z_m=-0.05)
    assert abs(DART_CONFIG.ballistics.wind_side_drag_k - 0.53) < 1e-9

    # Simulate true 2.5 m/s crosswind and verify ILC converges without wind leakage reset
    true_wind = 2.5
    ballistics.reset_wind_feedback()
    last_abs_dx = 1.0
    for _ in range(3):
        est_wind = ballistics.effective_wind_mps
        net_wind = true_wind - est_wind
        dx_m = _predict_crosswind_drift_m(wind_mps=net_wind, dist_m=1.80, speed_mps=lp.speed_mps)
        last_abs_dx = abs(dx_m)
        ballistics.record_shot_feedback(
            vertical_err_m=0.0,
            dist_m=1.80,
            horizontal_err_m=dx_m,
            speed_mps=lp.speed_mps,
            external_wind_mps=0.0,
        )
    assert last_abs_dx < 0.015

    eng = DartEngagement(spinup_time_s=0.10, settle_time_s=0.10, firing_pulse_s=0.08, recovery_time_s=0.20)
    ok, _ = eng.trigger(now=0.0, tilt_at_lock=0.0, fire_speed=10.0, fire_tilt=3.0, super_elevation=3.0)
    assert ok is True
    assert eng.update(now=0.25, current_tilt=3.0).phase == "FIRING"
    st_rec = eng.update(now=0.35, current_tilt=3.0)
    assert st_rec.phase == "RECOVER"
    assert st_rec.step_tilt < 0.0


def test_rl_policy_npz_exists_for_all_missions():
    root = Path(__file__).resolve().parents[2]
    assert (root / "turret_fcs" / "rl" / "models" / "rl_v2-1_policy.npz").exists()
    assert (root / "turret_basket" / "rl" / "models" / "cup_tracker_policy.npz").exists()
    assert (root / "turret_dart" / "rl" / "models" / "dart_tracker_policy.npz").exists()


def test_rl_static_target_zero_flip_passive_braking():
    """RL controller produces zero command sign flips on static offset targets with jitter."""
    fx = CONFIG.optics.compute_fx(1280)
    fy = CONFIG.optics.compute_fy(720)
    cx, cy = 640.0, 360.0
    dt = 0.032
    hb = 0.5 * CONFIG.actuator.backlash_deg
    az = 1.0 - math.exp(-dt / CONFIG.mount.servo_tau)

    for tp_w, tt_w in ((0.0, -4.5), (5.0, -3.5)):
        fcs = FCSManager(control_mode="RL", patrol_enabled=False)
        cmd_p = cmd_t = lag_p = lag_t = bl_p = bl_t = 0.0
        dq = [(0.0, 0.0)] * 3
        prev_dp = prev_dt = 0.0
        flips = 0
        for k in range(110):
            ep_t = k * dt
            cp, ct = dq.pop(0)
            ex = cx + fx * math.tan(math.radians(tp_w - cp)) + 3.0 * (
                0.65 * math.sin(7.3 * ep_t) + 0.35 * math.sin(17.1 * ep_t)
            )
            ey = cy - fy * math.tan(math.radians(tt_w - ct)) + 3.0 * (
                0.60 * math.sin(9.7 * ep_t + 0.7) + 0.40 * math.sin(21.3 * ep_t)
            )
            dp, dtl = fcs.update([ex - 40, ey - 40, ex + 40, ey + 40], cx, cy, fx, fy, dt, dist_cm=200)
            cmd_p += dp
            cmd_t += dtl
            qp = round(cmd_p / 0.1) * 0.1
            qt = round(cmd_t / 0.1) * 0.1
            lag_p += az * (qp - lag_p)
            lag_t += az * (qt - lag_t)
            if abs(lag_p - bl_p) > hb:
                bl_p = lag_p - math.copysign(hb, lag_p - bl_p)
            if abs(lag_t - bl_t) > hb:
                bl_t = lag_t - math.copysign(hb, lag_t - bl_t)
            dq.append((bl_p, bl_t))
            if abs(dp) >= 0.05 and abs(prev_dp) >= 0.05 and dp * prev_dp < 0.0:
                flips += 1
            if abs(dtl) >= 0.05 and abs(prev_dt) >= 0.05 and dtl * prev_dt < 0.0:
                flips += 1
            if abs(dp) >= 0.05:
                prev_dp = dp
            if abs(dtl) >= 0.05:
                prev_dt = dtl
        assert flips == 0
