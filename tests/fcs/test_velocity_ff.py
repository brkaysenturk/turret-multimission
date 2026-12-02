"""Kalman Velocity Feedforward (VFF) fiziksel birim ve P+VFF kapali cevrim testleri."""
import math

import numpy as np
import pytest

from turret_fcs.config import CONFIG
from turret_fcs.fcs_manager import FCSManager
from turret_fcs.p_controller import PController
from turret_fcs.velocity_ff import VelocityFeedforward


def test_kalman_vff_physics_and_fcs_integration():
    """Kalman VFF yumusak hiz olu bolgesini, isaret konvansiyonunu, tavan kirpmasini ve FCSManager entegrasyonunu dogrular."""
    fx = fy = 1411.0
    dt = 0.032

    # 1. VFF kapaliyken sifir adim donmeli; olu bolge altinda da sifir kalmali
    vff = VelocityFeedforward(
        enabled=False, gain=0.85, deadband_low_deg_s=2.5, deadband_high_deg_s=6.5, max_speed_deg_s=30.0
    )
    assert vff.compute(300.0, -200.0, fx, fy, dt) == (0.0, 0.0)
    assert vff.set_enabled(True) is True

    # ~2.0 deg/s (< 2.5 deg/s) olu bolge icinde sifir kalmali
    vx_small = math.radians(2.0) * fx
    assert vff.compute(vx_small, 0.0, fx, fy, dt) == (0.0, 0.0)

    # 2. Pan/Tilt isaret konvansiyonu: +vx -> +pan, -vy (yukari) -> +tilt
    vx_fast = math.radians(10.0) * fx
    vy_up = -math.radians(10.0) * fy
    dp, dt_cmd = vff.compute(vx_fast, vy_up, fx, fy, dt)
    assert dp == pytest.approx(10.0 * 0.85 * dt, rel=1e-4)
    assert dt_cmd == pytest.approx(10.0 * 0.85 * dt, rel=1e-4)

    # 3. Maksimum hiz siniri ve dt olceklemesi
    vx_huge = math.radians(100.0) * fx
    dp_cap, _ = vff.compute(vx_huge, 0.0, fx, fy, dt)
    assert dp_cap == pytest.approx(30.0 * dt, rel=1e-4)
    assert vff.set_enabled(False) is False
    assert vff.last_vff_pan_deg_s == 0.0

    # 4. FCSManager entegrasyonu: sabit hedefte VFF acikken ve kapaliyken tutarli calismali
    fcs = FCSManager(control_mode="P")
    fcs.vff.set_enabled(True)
    for _ in range(8):
        fcs.update([630, 350, 650, 370], 640, 360, fx, fy, dt, dist_cm=250)
    assert abs(fcs.vff.last_vff_pan_deg_s) < 1e-6

    fcs.vff.set_enabled(False)
    dp_no_vff, _ = fcs.update([700, 350, 720, 370], 640, 360, fx, fy, dt, dist_cm=250)
    assert fcs.p_controller.cmd_hist_pan_1 == pytest.approx(dp_no_vff)


@pytest.mark.integration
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
