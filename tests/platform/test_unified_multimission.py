"""
================================================================================
TEST: BIRLESIK STM32 PROTOKOLU VE CANLI GOREV GECIS BASLATICISI
================================================================================
"""

from types import SimpleNamespace

import numpy as np

import mission_launcher
from turret_fcs.fcs_manager import FCSManager
from turret_fcs.protocol import FLAG_SMOOTH, STATE_FIRING, STATE_TRACKING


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
    assert out_fcs.sum() > 0
    assert not np.array_equal(out_fcs, standby)

    # Basket standby render
    launcher.active_mission = "BASKET"
    basket_bundle = SimpleNamespace(
        manager=SimpleNamespace(is_estop=False, dist_m=1.5, target_speed_mps=4.4, target_tilt_offset=21.8),
        presenter=BasketPresenter(BasketHUD()),
    )
    out_basket = launcher._render_standby_mission(basket_bundle, standby.copy(), 30.0, 1.0)
    assert out_basket.shape == (720, 1280, 3)
    assert out_basket.sum() > 0
    assert not np.array_equal(out_basket, standby)
    assert not np.array_equal(out_fcs, out_basket)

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
    assert out_dart.sum() > 0
    assert not np.array_equal(out_dart, standby)
    assert not np.array_equal(out_basket, out_dart)
    assert len(sent) == 3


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
    basket._explicit_port = None
    basket.port = None
    assert basket._find_port() is None

    dart = object.__new__(DartComm)
    dart._explicit_port = None
    dart.port = None
    assert dart._find_port() is None

    stlink_ports = com1_only + [
        SimpleNamespace(device="COM5", description="STMicroelectronics STLink Virtual COM Port (COM5)", hwid="USB\\VID_0483&PID_374B\\0", vid=0x0483)
    ]
    monkeypatch.setattr(serial.tools.list_ports, "comports", lambda: stlink_ports)
    assert fcs._find_target_port() == "COM5"
    assert basket._find_port() == "COM5"
    assert dart._find_port() == "COM5"


def test_dart_hud_wind_suppression_in_launcher():
    from turret_dart.dart_hud import DartHUD
    from turret_dart.dart_manager import DartManager, DartStatus
    from turret_dart.keymap import process_key_event as dart_keymap
    from turret_dart.presenter import DartPresenter

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    d_hud = DartHUD()
    status = DartStatus(
        board_detected=False, bbox=None, confidence=0.0, distance_m=1.65,
        err_pan_deg=0.0, err_tilt_deg=0.0, is_locked=False, firing=False,
        is_estop=False, lock_ratio=0.0, speed_mps=8.5, tilt_offset_deg=2.0,
        wind_mps=1.5, lidar_valid=False, lidar_strength=0,
    )
    d_out_no_wind = DartPresenter(d_hud).render(frame.copy(), status, fps=30.0, show_wind=False)
    d_out_with_wind = DartPresenter(d_hud).render(frame.copy(), status, fps=30.0, show_wind=True)
    assert d_out_no_wind.shape == frame.shape
    assert d_out_no_wind.sum() > 0
    assert not np.array_equal(d_out_no_wind, d_out_with_wind)

    mgr = DartManager(comm=None)
    dart_keymap(ord("w"), mgr, d_hud, allow_wind_keys=False)
    assert mgr.wind_mps == 0.0


def test_shared_comm_adapter_edge_cases():
    sent = []

    class EdgeSTM:
        port = None
        is_connected = False
        is_luna_online = False

        def send(self, pan, tilt, state, speed_pwm=0):
            sent.append((pan, tilt, state, speed_pwm))

        def get_luna_data(self):
            return (0, 0)

        def get_servo_angles(self):
            return (None, None)

    stm = EdgeSTM()
    adapter = mission_launcher.SharedCommAdapter(stm)
    assert adapter.pan_angle == 0.0
    assert adapter.tilt_angle == 0.0
    assert adapter.send_command(1.0, -1.0, speed_pwm=200, state=STATE_TRACKING) is False
    assert sent == []

    stm.is_connected = True
    assert adapter.send_command(0.5, -0.5, speed_pwm=-20, state=STATE_TRACKING) is True
    assert adapter.send_command(0.5, -0.5, speed_pwm=999, state=STATE_TRACKING) is True
    assert sent == [
        (0.5, -0.5, STATE_TRACKING, 0),
        (0.5, -0.5, STATE_TRACKING, 255),
    ]


def test_switch_mission_safety_gates_cleanup_and_error_recovery(monkeypatch):
    from turret_fcs.engagement import EngagementManager
    from turret_fcs.fcs_hud import TurretHUD

    sent = []
    events = []
    synced = []

    launcher = object.__new__(mission_launcher.UnifiedMissionLauncher)
    launcher.stm = SimpleNamespace(
        send=lambda p, t, s, speed_pwm=0: sent.append((p, t, int(s), speed_pwm)),
        get_servo_angles=lambda: (12.0, -3.0),
    )

    fcs_hud = TurretHUD()
    monkeypatch.setattr(fcs_hud, "log_event", lambda msg, color=(255, 255, 255): events.append(("FCS", msg)))
    fcs_obj = FCSManager(control_mode="P")
    fcs_obj.patrol_enabled = True
    monkeypatch.setattr(
        fcs_obj,
        "sync_turret_pose",
        lambda pan, tilt, force=False: synced.append((pan, tilt, force)),
    )
    fcs_eng = EngagementManager()
    fcs_eng.trigger(now=0.0, is_locked=True, is_range_valid=True)

    launcher.active_mission = "FCS"
    launcher.bundles = {
        "FCS": SimpleNamespace(
            is_estop=True,
            engagement=fcs_eng,
            fcs=fcs_obj,
            hud=fcs_hud,
        ),
    }

    # 1. E-Stop aktifken FCS -> BASKET reddedilmeli
    assert launcher.switch_mission("BASKET") is False
    assert launcher.active_mission == "FCS"
    assert any("RELEASE E-STOP" in msg for _, msg in events)
    assert sent == []

    # 2. E-Stop acilinca outgoing temizlenmeli ve guvenli TRACKING(0,0,pwm=0) gonderilmeli
    launcher.bundles["FCS"].is_estop = False
    dart_hud = SimpleNamespace(
        target_input_active=True,
        target_input_buffer="T20",
        log_event=lambda msg, color=(255, 255, 255): events.append(("DART", msg)),
    )
    aborts = []
    resets = []
    dart_bundle = SimpleNamespace(
        manager=SimpleNamespace(
            is_estop=True,
            abort_throw=lambda: aborts.append("abort"),
            reset=lambda: resets.append("reset"),
        ),
        hud=dart_hud,
    )
    launcher.bundles["DART"] = dart_bundle

    # _ensure_mission hata firlatirsa mevcut gorev korunmali
    def fail_ensure(target):
        raise RuntimeError("boom")

    monkeypatch.setattr(launcher, "_ensure_mission", fail_ensure)
    assert launcher.switch_mission("BASKET") is False
    assert launcher.active_mission == "FCS"
    assert fcs_obj.patrol_enabled is False
    assert fcs_eng.is_firing_sequence is False
    assert sent[-1] == (0.0, 0.0, int(STATE_TRACKING), 0)
    assert any("[MISSION ERR] BASKET" in msg for _, msg in events)

    # 3. DART E-Stop iken reddetmeli, acikken temizleyip FCS'e donuste poz senkronize etmeli
    launcher.active_mission = "DART"
    assert launcher.switch_mission("FCS") is False
    import dataclasses

    dart_bundle.manager.is_estop = False
    monkeypatch.setattr(launcher, "_ensure_mission", lambda target: launcher.bundles[target])
    monkeypatch.setattr(
        mission_launcher,
        "FCS_CONFIG",
        dataclasses.replace(
            mission_launcher.FCS_CONFIG,
            mount=dataclasses.replace(mission_launcher.FCS_CONFIG.mount, pan_invert=True, tilt_invert=False),
        ),
    )
    assert launcher.switch_mission("FCS") is True
    assert launcher.active_mission == "FCS"
    assert aborts == ["abort"]
    assert resets == ["reset"]
    assert dart_hud.target_input_active is False
    assert dart_hud.target_input_buffer == ""
    assert (-12.0, -3.0, True) in synced


def test_step_fcs_command_priority_inverts_and_abort_forwarding(monkeypatch):
    from turret_fcs.protocol import STATE_ESTOP
    from turret_fcs.fcs_hud import TurretHUD

    sent = []
    logged_frames = []
    logged_events = []
    hud_events = []

    launcher = object.__new__(mission_launcher.UnifiedMissionLauncher)
    launcher.stm = SimpleNamespace(
        get_luna_data=lambda: (210, 950),
        get_servo_angles=lambda: (5.0, -2.0),
        send=lambda p, t, s, speed_pwm=0: sent.append((p, t, int(s), speed_pwm)),
    )

    import dataclasses

    monkeypatch.setattr(
        mission_launcher,
        "FCS_CONFIG",
        dataclasses.replace(
            mission_launcher.FCS_CONFIG,
            mount=dataclasses.replace(mission_launcher.FCS_CONFIG.mount, pan_invert=True, tilt_invert=False),
        ),
    )

    class StubFCS:
        def __init__(self):
            self.selector = SimpleNamespace(min_conf=0.25)
            self.is_locked = False
            self.frames_since_lost = 99
            self.is_coasting = False
            self.is_returning_to_center = False
            self.patrol_enabled = False
            self.synced = []
            self.next_cmd = (1.1, -0.4)
            self.next_box = None

        def sync_turret_pose(self, pan, tilt, force=False):
            self.synced.append((pan, tilt, force))

        def select_best_target(self, boxes, cx, cy, dt=0.0, allowed_class_ids=None):
            return self.next_box

        def update(self, *args, **kwargs):
            return self.next_cmd

    class StubEng:
        def __init__(self):
            self.last_abort_reason = None
            self.state = SimpleNamespace(
                is_physical_firing=False,
                fcs_fire_cmd_state=STATE_TRACKING,
                slew_factor=1.0,
                phase="IDLE",
            )

        def update(self, now, is_locked=False, target_present=False):
            return self.state

    hud = TurretHUD()
    monkeypatch.setattr(hud, "log_event", lambda msg, color=(255, 255, 255): hud_events.append(msg))
    fcs_stub = StubFCS()
    eng_stub = StubEng()
    telemetry_stub = SimpleNamespace(
        log_event=lambda cat, msg: logged_events.append((cat, msg)),
        log_frame=lambda **kw: logged_frames.append((kw["pan_cmd"], kw["tilt_cmd"], kw["fcs_state"])),
    )
    bundle = SimpleNamespace(
        model=SimpleNamespace(track=lambda *a, **kw: [SimpleNamespace(boxes=[])]),
        allowed_class_ids=[0],
        fcs=fcs_stub,
        engagement=eng_stub,
        telemetry=telemetry_stub,
        hud=hud,
        presenter=SimpleNamespace(render=lambda **kw: None),
        is_estop=True,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. E-Stop oncelikli: (0,0,ESTOP,0) ve force sync
    launcher._step_fcs(bundle, frame, 1, 0.033, 30.0, 1.0)
    assert sent[-1] == (0.0, 0.0, int(STATE_ESTOP), 0)
    assert fcs_stub.synced[-1] == (-5.0, -2.0, True)

    # 2. Target detected: pan_invert=True -> STM'e -1.1 gider, telemetriye mantiksal +1.1 yazilir + abort forward edilir
    bundle.is_estop = False
    fcs_stub.next_box = [100, 100, 140, 140, 0.9, 0]
    eng_stub.last_abort_reason = "TARGET LOST DURING SPINUP"
    launcher._step_fcs(bundle, frame, 2, 0.033, 30.0, 2.0)
    assert sent[-1] == (-1.1, -0.4, int(STATE_TRACKING), mission_launcher.FCS_CONFIG.flywheel.duty_pct)
    assert logged_frames[-1] == (1.1, -0.4, int(STATE_TRACKING))
    assert eng_stub.last_abort_reason is None
    assert any("TARGET LOST DURING SPINUP" in m for m in hud_events)
    assert any("TARGET LOST DURING SPINUP" in m for _, m in logged_events)

    # 3. RTB aktifken FLAG_SMOOTH ve speed_pwm=0
    fcs_stub.next_box = None
    fcs_stub.is_returning_to_center = True
    fcs_stub.next_cmd = (0.6, 0.2)
    launcher._step_fcs(bundle, frame, 3, 0.033, 30.0, 3.0)
    assert sent[-1] == (-0.6, 0.2, int(STATE_TRACKING) | int(FLAG_SMOOTH), 0)

    # 4. Physical firing (hedef yoksa bile flywheel duty + fcs_fire_cmd_state)
    fcs_stub.is_returning_to_center = False
    eng_stub.state = SimpleNamespace(
        is_physical_firing=True,
        fcs_fire_cmd_state=STATE_FIRING,
        slew_factor=0.0,
        phase="FIRING",
    )
    launcher._step_fcs(bundle, frame, 4, 0.033, 30.0, 4.0)
    assert sent[-1] == (0.0, 0.0, int(STATE_FIRING), mission_launcher.FCS_CONFIG.flywheel.duty_pct)

    # 5. Patrol FLAG_SMOOTH
    eng_stub.state = SimpleNamespace(
        is_physical_firing=False,
        fcs_fire_cmd_state=STATE_TRACKING,
        slew_factor=1.0,
        phase="IDLE",
    )
    fcs_stub.patrol_enabled = True
    fcs_stub.next_cmd = (-0.5, 0.1)
    launcher._step_fcs(bundle, frame, 5, 0.033, 30.0, 5.0)
    assert sent[-1] == (0.5, 0.1, int(STATE_TRACKING) | int(FLAG_SMOOTH), 0)

    # 6. Bos TRACKING
    fcs_stub.patrol_enabled = False
    launcher._step_fcs(bundle, frame, 6, 0.033, 30.0, 6.0)
    assert sent[-1] == (0.0, 0.0, int(STATE_TRACKING), 0)


def test_unified_multimission_pure_rl_pre_aim_ready_arm_and_safety():
    """Basket ve Dart gorevlerinin SharedCommAdapter uzerinden 0-wrapper PRE_AIM->READY->ARM ve guvenlik akisini dogrular."""
    from pathlib import Path
    from turret_basket.basket_manager import BasketManager
    from turret_basket.rl_tracker import DEFAULT_CUP_TRACKER_POLICY_PATH
    from turret_basket.yolo.cup_detector import CupDetection, CupDetector
    from turret_dart.dart_manager import DartManager
    from turret_dart.rl_tracker import DEFAULT_DART_TRACKER_POLICY_PATH
    from turret_dart.yolo.dart_detector import DartDetection, DartDetector
    from turret_fcs.protocol import STATE_ESTOP, STATE_FIRING, STATE_LOCKED

    class _FakeSTM:
        def __init__(self, dist_cm: float):
            self.port = "COM_TEST"
            self.is_connected = True
            self.is_luna_online = True
            self.dist_cm = dist_cm
            self.tilt_deg = 0.0
            self.sent = []

        def send(self, pan, tilt, state, speed_pwm=0):
            self.sent.append((float(pan), float(tilt), int(state), int(speed_pwm)))

        def get_luna_data(self):
            return (self.dist_cm, 1200)

        def get_servo_angles(self):
            return (0.0, self.tilt_deg)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. Basket: 0-wrapper tracker + direct_ppo ballistics + PRE_AIM->READY (volan kapali) -> ARM (volan acik)
    stm_b = _FakeSTM(dist_cm=155.0)
    adapter_b = mission_launcher.SharedCommAdapter(stm_b)
    b_det = CupDetector(model_path=None)
    b_det.detect = lambda f, tilt_deg=0.0: CupDetection(
        detected=True, bbox=(280, 200, 360, 280), center_px=(320, 240),
        confidence=0.92, err_pan_deg=0.0, err_tilt_deg=0.0,
    )
    bm = BasketManager(comm=adapter_b, detector=b_det)
    assert bm.tracker.zero_wrapper is True
    assert Path(bm.tracker.rl.model_path) == DEFAULT_CUP_TRACKER_POLICY_PATH
    assert bm.ballistics.policy_type == "direct_ppo"

    t_b = 1.0
    for _ in range(bm.MAX_LOCK_FRAMES + 10):
        t_b += 0.033
        st_b = bm.step(frame, dt=0.033, now=t_b)
        if bm.engagement.is_active and not st_b.is_ready:
            stm_b.tilt_deg = bm.engagement.applied_super_elevation
        if st_b.is_ready:
            break
    assert st_b.eng_phase == "READY" and st_b.is_ready is True and st_b.firing is False
    assert all(s == int(STATE_TRACKING) and pwm == 0 for _, _, s, pwm in stm_b.sent)

    assert bm.trigger_throw(now=t_b) is True
    st_b_arm = bm.step(frame, dt=0.033, now=t_b + 0.05)
    assert st_b_arm.eng_phase == "ARMED" and st_b_arm.is_armed is True
    assert stm_b.sent[-1][2] == int(STATE_LOCKED) and stm_b.sent[-1][3] > 0

    # [N] Iptal -> volan derhal sifirlanmali
    bm.abort_throw(now=t_b + 0.06)
    assert stm_b.sent[-1][2] == int(STATE_TRACKING) and stm_b.sent[-1][3] == 0

    # 2. Dart: 0-wrapper + 27-D standalone fire + PRE_AIM->READY -> ARM -> RL FIRE
    stm_d = _FakeSTM(dist_cm=165.0)
    adapter_d = mission_launcher.SharedCommAdapter(stm_d)
    d_det = DartDetector(model_path=None)
    d_det.detect = lambda f, tilt_deg=0.0: DartDetection(
        detected=True, bbox=(170, 90, 470, 390), center_px=(320, 240),
        confidence=0.94, err_pan_deg=0.0, err_tilt_deg=0.0, board_radius_px=150.0,
    )
    dm = DartManager(comm=adapter_d, detector=d_det, moving_target_mode=True)
    assert dm.tracker.zero_wrapper is True
    assert Path(dm.tracker.rl.model_path) == DEFAULT_DART_TRACKER_POLICY_PATH
    assert dm.tracker.has_standalone_fire is True

    t_d = 1.0
    for _ in range(dm.MAX_LOCK_FRAMES + 10):
        t_d += 0.033
        st_d = dm.step(frame, dt=0.033, now=t_d)
        if dm.engagement.is_active and not st_d.is_ready:
            stm_d.tilt_deg = dm.engagement.applied_super_elevation
        if st_d.is_ready:
            break
    assert st_d.eng_phase == "READY" and st_d.is_ready is True and st_d.firing is False
    assert all(s == int(STATE_TRACKING) and pwm == 0 for _, _, s, pwm in stm_d.sent)

    assert dm.trigger_throw(now=t_d) is True
    dm.tracker.predict_fire = lambda: (True, 0.95)
    st_d_fire = dm.step(frame, dt=0.033, now=t_d + dm.engagement.spinup_time_s + 0.02)
    assert st_d_fire.eng_phase == "FIRING"
    assert stm_d.sent[-1][2] == int(STATE_FIRING) and stm_d.sent[-1][3] > 0

    stm_d.sent.clear()
    assert dm.toggle_estop() is True
    assert [s for _, _, s, _ in stm_d.sent] == [int(STATE_ESTOP), int(STATE_ESTOP)]
    assert all(pwm == 0 for _, _, _, pwm in stm_d.sent)
