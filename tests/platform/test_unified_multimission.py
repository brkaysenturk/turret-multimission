"""
================================================================================
TEST: BIRLESIK STM32 PROTOKOLU, ATIS EGIM ADIMI VE CANLI GOREV GECIS BASLATICISI
================================================================================
"""

import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import mission_launcher
from turret_fcs.config import CONFIG
from turret_fcs.fcs_manager import FCSManager
from turret_fcs.p_controller import PController
from turret_fcs.protocol import FLAG_SMOOTH, STATE_FIRING, STATE_TRACKING


def test_p_controller_tilt_step_tracking_vs_firing():
    p = PController()
    dt = CONFIG.rl.nominal_dt_s
    assert math.isclose(p.max_step_for(dt, axis="tilt", firing=False), 0.75, abs_tol=1e-5)
    assert math.isclose(p.max_step_for(dt, axis="tilt", firing=True), 1.50, abs_tol=1e-5)
    assert math.isclose(p.max_step_for(dt, axis="pan", firing=False), 1.50, abs_tol=1e-5)


def test_fcs_manager_allows_150_tilt_step_only_during_firing_ramp():
    dt = CONFIG.rl.nominal_dt_s

    # 1. P modu: ivme rampasi acildiktan sonra takipte (slew_factor=0.0) 0.75 deg sinirina takilir,
    #    atis rampasinda (slew_factor>0.0) ise 1.50 deg/kare tavanina kadar cikabilir.
    fcs_track = FCSManager(control_mode="P")
    track_steps = []
    for _ in range(6):
        _, t_cmd = fcs_track._select_control_command(
            bx=640.0, by=100.0, center_x=640.0, center_y=360.0,
            fx=1400.0, fy=1400.0, pan_deg=0.0, tilt_deg=20.0,
            d_m=2.0, dt=dt, slew_factor=0.0,
        )
        track_steps.append(t_cmd)
    assert math.isclose(max(track_steps), 0.75, abs_tol=1e-4)

    fcs_fire = FCSManager(control_mode="P")
    fcs_fire.gravity_comp_deg = 12.0
    fire_steps = []
    for s in (0.2, 0.4, 0.6, 0.8, 1.0, 1.0):
        _, t_cmd = fcs_fire._select_control_command(
            bx=640.0, by=100.0, center_x=640.0, center_y=360.0,
            fx=1400.0, fy=1400.0, pan_deg=0.0, tilt_deg=15.0,
            d_m=2.0, dt=dt, slew_factor=s,
        )
        fire_steps.append(t_cmd)
    assert max(fire_steps) > 0.75
    assert max(fire_steps) <= 1.50 + 1e-6

    # 2. RL modu: normal takipte 0.75 deg tavanina uyar, atis rampasinda 1.50 deg/kare acilir
    fcs_rl = FCSManager(control_mode="RL")
    fcs_rl._init_rl()
    if fcs_rl.rl_controller is not None and fcs_rl.rl_controller.is_loaded:
        rl_track = []
        for _ in range(6):
            _, t_cmd = fcs_rl._select_control_command(
                bx=640.0, by=80.0, center_x=640.0, center_y=360.0,
                fx=1400.0, fy=1400.0, pan_deg=0.0, tilt_deg=20.0,
                d_m=2.0, dt=dt, slew_factor=0.0,
            )
            rl_track.append(t_cmd)
        assert max(abs(v) for v in rl_track) <= 0.75 + 1e-6

        fcs_rl.reset()
        fcs_rl.gravity_comp_deg = 12.0
        rl_fire = []
        for s in (0.2, 0.4, 0.6, 0.8, 1.0, 1.0):
            _, t_cmd = fcs_rl._select_control_command(
                bx=640.0, by=100.0, center_x=640.0, center_y=360.0,
                fx=1400.0, fy=1400.0, pan_deg=0.0, tilt_deg=15.0,
                d_m=2.0, dt=dt, slew_factor=s,
            )
            rl_fire.append(t_cmd)
        assert max(rl_fire) > 0.75
        assert max(rl_fire) <= 1.50 + 1e-6


def test_webots_hardware_interface_tilt_firing_velocity_switch(monkeypatch):
    class DummyMotor:
        def __init__(self):
            self.velocities = []
            self.positions = []

        def setVelocity(self, vel):
            self.velocities.append(float(vel))

        def setPosition(self, pos):
            self.positions.append(float(pos))

    pan_motor = DummyMotor()
    tilt_motor = DummyMotor()

    class DummySupervisor:
        def getBasicTimeStep(self):
            return 4

        def getDevice(self, name):
            if name == "pan_motor":
                return pan_motor
            if name == "tilt_motor":
                return tilt_motor
            return None

    monkeypatch.setitem(sys.modules, "controller", SimpleNamespace(Supervisor=DummySupervisor))
    from webots.controllers.webots_turret_fcs.webots_hardware_interface import WebotsHardwareInterface

    hw = WebotsHardwareInterface()
    expected_track_vel = math.radians(0.75) / hw.dt
    expected_fire_vel = math.radians(1.50) / hw.dt

    assert tilt_motor.velocities[-1] == pytest.approx(expected_track_vel, rel=1e-6)
    hw.apply_delta_commands(0.0, 1.0, is_firing=True)
    assert tilt_motor.velocities[-1] == pytest.approx(expected_fire_vel, rel=1e-6)
    hw.apply_delta_commands(0.0, 0.4, is_firing=False)
    assert tilt_motor.velocities[-1] == pytest.approx(expected_track_vel, rel=1e-6)
    hw.apply_delta_commands(0.0, 1.0, is_firing=True)
    hw.set_neutral()
    assert tilt_motor.velocities[-1] == pytest.approx(expected_track_vel, rel=1e-6)


def test_shared_comm_adapter_forwards_commands_and_keeps_port_open():
    sent = []

    class DummySTM:
        port = "COM7"
        is_connected = True
        is_luna_online = True

        def send(self, pan, tilt, state, speed_pwm=0):
            sent.append((pan, tilt, state, speed_pwm))

        def get_luna_data(self):
            return (165, 1200)

        def get_servo_angles(self):
            return (4.5, -1.2)

        def close(self):
            raise AssertionError("SharedCommAdapter.close must not close underlying STM")

    adapter = mission_launcher.SharedCommAdapter(DummySTM())
    assert adapter.is_port_open is True
    assert adapter.is_connected() is True
    assert adapter.is_luna_online is True
    assert adapter.port == "COM7"
    assert adapter.get_luna_data() == (165, 1200)
    assert adapter.get_servo_angles() == (4.5, -1.2)
    assert adapter.pan_angle == 4.5
    assert adapter.tilt_angle == -1.2

    ok = adapter.send_command(1.2, -0.5, speed_pwm=190.4, state=STATE_TRACKING)
    assert ok is True
    assert adapter.trigger_fire() is True
    adapter.close()  # No-op

    assert sent == [
        (1.2, -0.5, STATE_TRACKING, 190),
        (0.0, 0.0, STATE_FIRING, 0),
    ]


def test_mission_switch_keys_and_mission_bar_render():
    assert mission_launcher.detect_mission_switch_key(0x700000) == "FCS"
    assert mission_launcher.detect_mission_switch_key(0x710000) == "BASKET"
    assert mission_launcher.detect_mission_switch_key(0x720000) == "DART"
    assert mission_launcher.detect_mission_switch_key(0xFFBE) == "FCS"
    assert mission_launcher.detect_mission_switch_key(63237) == "BASKET"
    assert mission_launcher.detect_mission_switch_key(ord("q")) is None

    # F1 Windows kodu (0x700000) maskelenip 0x00 olarak mission keymap'e sizmamali
    assert mission_launcher.extract_ascii_key(0x700000) == -1
    assert mission_launcher.extract_ascii_key(-1) == -1
    assert mission_launcher.extract_ascii_key(ord("y")) == ord("y")
    assert mission_launcher.extract_ascii_key(32) == 32

    assert (STATE_TRACKING | FLAG_SMOOTH) == 0x10

    for mission in mission_launcher.MISSION_ORDER:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mission_launcher.draw_mission_bar(frame, mission)
        assert frame.sum() > 0


def test_standby_frame_and_offline_hud_preview():
    from turret_basket.basket_hud import BasketHUD
    from turret_basket.presenter import BasketPresenter
    from turret_dart.dart_hud import DartHUD
    from turret_dart.presenter import DartPresenter
    from turret_fcs.engagement import EngagementManager
    from turret_fcs.fcs_hud import TurretHUD
    from turret_fcs.presenter import HUDPresenter

    launcher = object.__new__(mission_launcher.UnifiedMissionLauncher)
    sent = []
    launcher.stm = SimpleNamespace(
        get_luna_data=lambda: (0, 0),
        send=lambda p, t, s, speed_pwm=0: sent.append((p, t, s, speed_pwm)),
    )

    standby = mission_launcher.make_standby_frame()
    assert standby.shape == (720, 1280, 3)
    assert standby.dtype == np.uint8

    # FCS standby render
    launcher.active_mission = "FCS"
    fcs_bundle = SimpleNamespace(
        is_estop=False,
        engagement=EngagementManager(),
        fcs=FCSManager(control_mode="P"),
        presenter=HUDPresenter(TurretHUD()),
    )
    out_fcs = launcher._render_standby_mission(fcs_bundle, standby.copy(), 30.0, 1.0)
    assert out_fcs.shape == (720, 1280, 3)

    # Basket standby render
    launcher.active_mission = "BASKET"
    basket_bundle = SimpleNamespace(
        manager=SimpleNamespace(is_estop=False, dist_m=1.5, target_speed_mps=4.4, target_tilt_offset=21.8),
        presenter=BasketPresenter(BasketHUD()),
    )
    out_basket = launcher._render_standby_mission(basket_bundle, standby.copy(), 30.0, 1.0)
    assert out_basket.shape == (720, 1280, 3)

    # Dart standby render (gercek RLBallistics nesnesiyle API uyumu dahil)
    from turret_dart.rl_ballistics import RLBallistics as DartRLBallistics

    launcher.active_mission = "DART"
    dart_bundle = SimpleNamespace(
        manager=SimpleNamespace(
            is_estop=False,
            dist_m=1.65,
            target_speed_mps=8.5,
            target_tilt_offset=2.0,
            last_score=0,
            total_score=0,
            last_ring="STANDBY",
            target_spec=SimpleNamespace(label="BULL"),
            wind_mps=0.0,
            ballistics=DartRLBallistics(),
        ),
        presenter=DartPresenter(DartHUD()),
    )
    out_dart = launcher._render_standby_mission(dart_bundle, standby.copy(), 30.0, 1.0)
    assert out_dart.shape == (720, 1280, 3)
    assert len(sent) == 3


def test_resolve_target_classes_supports_tensorrt_placeholders():
    from turret_fcs.target_selector import resolve_target_classes

    assert resolve_target_classes({0: "balloon"}) == [0]
    assert resolve_target_classes({i: f"class{i}" for i in range(999)}) == [0]
    with pytest.raises(ValueError):
        resolve_target_classes({0: "person", 1: "bicycle"})


def test_comm_ignores_motherboard_com1_port(monkeypatch):
    import serial.tools.list_ports
    from turret_basket.basket_comm import FCSCommunicator as BasketComm
    from turret_dart.dart_comm import FCSCommunicator as DartComm
    from turret_fcs.fcs_comm import FCSCommunicator as FcsComm

    com1_only = [SimpleNamespace(device="COM1", description="Communications Port (COM1)", hwid="ACPI\\PNP0501\\0", vid=None)]
    monkeypatch.setattr(serial.tools.list_ports, "comports", lambda: com1_only)

    fcs = object.__new__(FcsComm)
    fcs._explicit_port = None
    assert fcs._find_target_port() is None

    basket = object.__new__(BasketComm)
    basket.port = None
    assert basket._find_port() is None

    dart = object.__new__(DartComm)
    dart.port = None
    assert dart._find_port() is None

    stlink_ports = com1_only + [
        SimpleNamespace(device="COM5", description="STMicroelectronics STLink Virtual COM Port (COM5)", hwid="USB\\VID_0483&PID_374B\\0", vid=0x0483)
    ]
    monkeypatch.setattr(serial.tools.list_ports, "comports", lambda: stlink_ports)
    assert fcs._find_target_port() == "COM5"
    assert basket._find_port() == "COM5"
    assert dart._find_port() == "COM5"


def test_basket_and_dart_hud_standby_and_wind_suppression():
    from turret_basket.basket_hud import BasketHUD
    from turret_basket.basket_manager import BasketStatus
    from turret_basket.presenter import BasketPresenter
    from turret_dart.dart_hud import DartHUD
    from turret_dart.dart_manager import DartManager, DartStatus
    from turret_dart.keymap import process_key_event as dart_keymap
    from turret_dart.presenter import DartPresenter

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    b_hud = BasketHUD()
    b_out = BasketPresenter(b_hud).render(
        frame.copy(),
        BasketStatus(
            cup_detected=False, bbox=None, confidence=0.0, distance_m=1.50,
            err_pan_deg=0.0, err_tilt_deg=0.0, is_locked=False, firing=False,
            is_estop=False, lock_ratio=0.0, speed_mps=4.4, tilt_offset_deg=21.8,
            lidar_valid=False, lidar_strength=0,
        ),
        fps=30.0,
    )
    assert b_out.shape == frame.shape

    d_hud = DartHUD()
    d_out = DartPresenter(d_hud).render(
        frame.copy(),
        DartStatus(
            board_detected=False, bbox=None, confidence=0.0, distance_m=1.65,
            err_pan_deg=0.0, err_tilt_deg=0.0, is_locked=False, firing=False,
            is_estop=False, lock_ratio=0.0, speed_mps=8.5, tilt_offset_deg=2.0,
            lidar_valid=False, lidar_strength=0,
        ),
        fps=30.0,
        show_wind=False,
    )
    assert d_out.shape == frame.shape

    mgr = DartManager(comm=None)
    dart_keymap(ord("w"), mgr, d_hud, allow_wind_keys=False)
    assert mgr.wind_mps == 0.0
