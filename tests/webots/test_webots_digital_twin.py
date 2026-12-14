"""
================================================================================
TEST KATEGORISI 6: WEBOTS DIJITAL IKIZ (SIM-TO-REAL) BILESEN DOGRULAMASI
================================================================================
Kapsam:
- actuator_plant.WebotsActuatorPlant (kuantalama, 30 ms ZOH, 1.61 deg backlash,
  96 ms gozlem gecikme kuyrugu ve ideal mod bayragi)
- actuator_plant.compute_quadratic_drag_force (karesel surukleme ve substep olcegi)
- webots_virtual_ballistics.VirtualBallisticsEvaluator (cift gecikme kaldirimi)
- webots_telemetry_logger.WebotsTelemetryLogger (KAFA_BLOGU + zaman hizali GT/poz)
- .wbt dunya dosyalarindaki tilt limitleri ve .gitignore runtime.ini kurallari
================================================================================
"""

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from turret_fcs.ballistics import compute_rk4_drop
from turret_fcs.config import CONFIG
from webots.controllers.webots_turret_fcs.actuator_plant import (
    WebotsActuatorPlant,
    apply_backlash,
    compute_quadratic_drag_force,
)
from webots.controllers.webots_turret_fcs.webots_telemetry_logger import WebotsTelemetryLogger
from webots.controllers.webots_turret_fcs.webots_virtual_ballistics import VirtualBallisticsEvaluator


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_webots_actuator_plant_dynamics_and_delay():
    plant = WebotsActuatorPlant(
        dt=0.032,
        servo_tau=0.030,
        backlash_deg=1.61,
        quant_step_deg=0.10,
        obs_delay_s=0.096,
        ideal=False,
    )

    # 1. Ilk adimda 0.1 deg kuantalama + 30 ms ZOH lag + merkezlenmis (+/-0.805 deg) backlash uygulanmali
    half_bl = 0.5 * 1.61
    act_pan, act_tilt = plant.step_command(3.04, 0.0)
    assert act_pan > 0.0
    assert act_pan < 3.04 - half_bl + 0.1
    assert act_tilt == 0.0

    # 2. Cok adimda ileri yonde motor cmd - 0.5*backlash degerine yakinsamali
    for _ in range(30):
        act_pan, _ = plant.step_command(5.0, 0.0)
    assert math.isclose(act_pan, 5.0 - half_bl, abs_tol=0.05)

    # 3. Yon degisimi tam backlash bandi (1.61 deg) icinde oldugu surece cikis sabit kalmali (anti-chattering)
    held_pan, _ = plant.step_command(4.2, 0.0)
    assert math.isclose(held_pan, act_pan, abs_tol=1e-6)

    # 4. apply_backlash tek basina merkezlenmis (+/-0.5*bl) histerezis vermeli
    assert math.isclose(apply_backlash(10.0, 0.0, 1.61), 10.0 - half_bl, abs_tol=1e-6)
    assert apply_backlash(9.0, 10.0 - half_bl, 1.61) == 10.0 - half_bl

    # 5. 96 ms gozlem kuyrugu t >= 0.096 iken ~96 ms onceki kareyi donmeli
    for i in range(5):
        t = i * 0.032
        obs_t, obs_val = plant.push_and_get_observation(t, f"f{i}")
    assert abs(obs_t - 0.032) < 1e-6 and obs_val == "f1"

    plant.reset()
    assert len(plant.observation_queue) == 0
    assert plant.backlash_pan_out == 0.0

    # 6. Ideal mod bayragi sifir gecikme ve sifir backlash vermeli
    ideal_plant = WebotsActuatorPlant(dt=0.032, ideal=True)
    ip, it = ideal_plant.step_command(4.321, -2.5)
    assert ip == 4.321 and it == -2.5
    ot, ov = ideal_plant.push_and_get_observation(0.10, "latest")
    assert ot == 0.10 and ov == "latest"


def test_quadratic_drag_force_and_virtual_ballistics_no_double_delay():
    # 1. Karesel surukleme kuvveti hizin karesiyle ve substep ile olceklenmeli
    f = compute_quadratic_drag_force((0.0, 10.0, 0.0), mass_kg=0.0012, k_drag=0.035, substeps=8)
    expected_fy = -0.0012 * 0.035 * 100.0 * 8
    assert f[0] == 0.0 and f[2] == 0.0
    assert math.isclose(f[1], expected_fy, rel_tol=1e-6)

    # 2. VirtualBallisticsEvaluator ucus suresine tekrar system_latency_s eklememeli
    ev = VirtualBallisticsEvaluator(bullet_speed=CONFIG.ballistics.projectile_speed_mps, supervisor=None)
    ev.fire_shot(dist_m=2.0, sim_time=5.0)
    dist_center = 2.0 + CONFIG.lock.target_radius_m
    _, expected_t_flight = compute_rk4_drop(
        dist_center,
        v0=CONFIG.ballistics.projectile_speed_mps,
        g=CONFIG.ballistics.gravity_accel,
        k=CONFIG.ballistics.drag_k,
    )
    assert math.isclose(ev.last_shot["flight_time_s"], expected_t_flight, abs_tol=1e-6)
    assert math.isclose(ev.last_shot["impact_sim_time"], 5.0 + expected_t_flight, abs_tol=1e-6)


def test_webots_telemetry_logger_kafa_blogu_and_aligned_obs(tmp_path):
    queried_defs = []

    class DummyNode:
        def __init__(self, pos):
            self._pos = pos

        def getPosition(self):
            return list(self._pos)

    class DummySupervisor:
        def getFromDef(self, name):
            queried_defs.append(name)
            if name == "BALLOON":
                return DummyNode([0.033, 2.385, 0.745])
            if name == "KAFA_BLOGU":
                return DummyNode([0.0, 0.0, 1.000])
            return None

    logger = WebotsTelemetryLogger(supervisor=DummySupervisor(), output_dir=tmp_path)
    assert "KAFA_BLOGU" in queried_defs
    assert "KAFA" not in queried_defs
    assert logger.kafa_node is not None

    hw = SimpleNamespace(
        cmd_pan_deg=1.2,
        cmd_tilt_deg=0.4,
        has_obs=True,
        last_obs_sim_t=0.0,
        last_obs_pan_deg=0.1,
        last_obs_tilt_deg=0.05,
        last_obs_dist_cm=195,
        last_obs_strength=1500,
    )
    fcs = SimpleNamespace(
        target_conf=0.92,
        last_pan_err_deg=0.2,
        last_tilt_err_deg=-0.1,
        tracker=SimpleNamespace(sigma_a=CONFIG.kalman.sigma_a),
        range_valid=True,
        range_stable=True,
        range_jump=False,
        range_geom_m=1.95,
        last_valid_target_dist_m=1.95,
        gravity_comp_deg=1.0,
        control_mode="P",
        is_locked=False,
        lock_counter=3,
        lock_mgr=SimpleNamespace(compute_dynamic_threshold=lambda _v: 10),
        target_velocity=(0.0, 0.0),
        hit_probability=85.0,
    )
    logger.log(1, 0.096, 0.032, 31, fcs, hw, best_box=(630.0, 350.0, 650.0, 370.0))
    row = logger.records[-1]
    assert row[17] == 195  # dist_cm
    assert math.isclose(row[31], 0.1, abs_tol=1e-4)  # turret_pan_deg (gecikme-hizali)
    assert math.isclose(row[33], 0.0, abs_tol=1e-4)  # gt_x
    assert math.isclose(row[34], 2.0, abs_tol=1e-4)  # gt_y


def test_webots_worlds_tilt_limits_and_portable_runtime_ini():
    basket_wbt = (REPO_ROOT / "webots" / "worlds" / "turret_basket.wbt").read_text(encoding="utf-8")
    dart_wbt = (REPO_ROOT / "webots" / "worlds" / "turret_dart.wbt").read_text(encoding="utf-8")
    fcs_wbt = (REPO_ROOT / "webots" / "worlds" / "turret_fcs.wbt").read_text(encoding="utf-8")
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    balloon_profile = json.loads((REPO_ROOT / "webots" / "balloon_profile.json").read_text(encoding="utf-8"))

    assert "maxPosition 0.7854" in basket_wbt
    assert "maxPosition 0.5236" not in basket_wbt
    assert "maxPosition 0.7854" in dart_wbt
    assert "maxPosition 0.5236" not in dart_wbt
    assert "DEF KAFA_BLOGU Solid" in fcs_wbt
    assert "webots/controllers/*/runtime.ini" in gitignore
    assert "active_profile" in balloon_profile and len(balloon_profile["profiles"]) >= 9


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


def test_webots_telemetry_opt_in_and_date_folder():
    from webots.controllers.webots_turret_fcs.webots_telemetry_logger import (
        WebotsTelemetryLogger,
        is_webots_telemetry_enabled,
    )

    assert is_webots_telemetry_enabled({}) is False
    assert is_webots_telemetry_enabled({"WEBOTS_TELEMETRY_ENABLED": "0"}) is False
    assert is_webots_telemetry_enabled({"WEBOTS_TELEMETRY_ENABLED": "1"}) is True
    assert is_webots_telemetry_enabled({"WEBOTS_TELEMETRY_ENABLED": "true"}) is True
    assert is_webots_telemetry_enabled({"WEBOTS_TELEMETRY_PATH": "C:/tmp/out.csv"}) is True

    default_dir = WebotsTelemetryLogger.default_log_dir("2026-11-28")
    assert default_dir.parts[-3:] == ("webots", "logs", "2026-11-28")


def test_virtual_ballistics_3d_sphere_interpolation_and_mesh_scale():
    """VirtualBallisticsEvaluator: 3B kure + hareket enterpolasyonu + 1.8x mesh olcegi."""
    class _StubNode:
        def __init__(self, pos, rot=None):
            self._pos = list(pos)
            self._rot = list(rot or [1, 0, 0, 0, 1, 0, 0, 0, 1])
            self.custom_data = ""

        def getPosition(self):
            return list(self._pos)

        def getOrientation(self):
            return list(self._rot)

        def setCustomData(self, val):
            self.custom_data = val

    class _StubSup:
        def __init__(self, balloon_pos, head_pos, head_rot):
            self.balloon = _StubNode(balloon_pos)
            self.head = _StubNode(head_pos, head_rot)

        def getFromDef(self, name):
            if name == "BALLOON":
                return self.balloon
            if name == "KAFA_BLOGU":
                return self.head
            return None

    # 1. 25 deg pan acisinda gercek 3B kure kenari (0.145m < 0.15m) isabet almali (cos(25) daraltmasi olmamali)
    pan_rad = math.radians(25.0)
    fx, fy, fz = math.sin(pan_rad), math.cos(pan_rad), 0.0
    head_rot = [math.cos(pan_rad), fx, 0.0, -math.sin(pan_rad), fy, 0.0, 0.0, 0.0, 1.0]
    dist_c = 1.80
    drop_m, t_fl = compute_rk4_drop(
        dist_c, v0=CONFIG.ballistics.projectile_speed_mps, g=CONFIG.ballistics.gravity_accel, k=CONFIG.ballistics.drag_k
    )
    muzzle = (0.0 + fx * 0.075, 0.0 + fy * 0.075, 1.0131 + 0.0256)
    imp_x = muzzle[0] + fx * dist_c
    imp_y = muzzle[1] + fy * dist_c
    imp_z = muzzle[2] + fz * dist_c - drop_m
    # Merkeze dik (yanal) 0.142 m kayma -> gercek 3B mesafe 0.142 m <= 0.15 m
    # Dunya merkezinin balloon_node pozisyonuna ters donusumu: [+0.033, +0.385, -0.255]
    sup = _StubSup(
        balloon_pos=[imp_x + 0.142 * math.cos(pan_rad) + 0.033, imp_y - 0.142 * math.sin(pan_rad) + 0.385, imp_z - 0.255],
        head_pos=[0.0, 0.0, 1.0131],
        head_rot=head_rot,
    )
    ev = VirtualBallisticsEvaluator(bullet_speed=CONFIG.ballistics.projectile_speed_mps, supervisor=sup)
    ev.fire_shot(dist_m=dist_c - 0.15, sim_time=1.0, muzzle_pos=muzzle, dir_vec=(fx, fy, fz))
    sim_t = 1.0
    while sim_t < 1.0 + t_fl + 0.10:
        sim_t += 0.032
        ev.update(sim_t)
        if ev.last_hit is not None:
            break
    assert ev.last_hit is True
    assert ev.last_miss_cm <= 14.6
    assert sup.balloon.custom_data == "POP"

    # 2. Hizli hareket eden balon iki 32 ms kare arasindan gecerken enterpolasyonla yakalanmali
    sup2 = _StubSup([0.033, 2.0 + 0.385, 1.0387 - drop_m - 0.255], [0.0, 0.0, 1.0131], [1, 0, 0, 0, 1, 0, 0, 0, 1])
    ev2 = VirtualBallisticsEvaluator(bullet_speed=CONFIG.ballistics.projectile_speed_mps, supervisor=sup2)
    muzzle2 = (0.0, 0.075, 1.0387)
    d2 = 2.0 - 0.075
    drop2, t_fl2 = compute_rk4_drop(d2, v0=10.0, g=CONFIG.ballistics.gravity_accel, k=CONFIG.ballistics.drag_k)
    sup2.balloon._pos[2] = (1.0387 - drop2) - 0.255
    # Balon carpisma aninda tam x=0'dan gecsin: t=t_fl2 aninda x=0, hiz=0.45 m/s
    sup2.balloon._pos[0] = -0.45 * t_fl2 + 0.033
    ev2.fire_shot(dist_m=d2 - 0.15, sim_time=0.0, muzzle_pos=muzzle2, dir_vec=(0.0, 1.0, 0.0))
    t_now = 0.0
    for _ in range(12):
        t_now += 0.032
        sup2.balloon._pos[0] = 0.45 * (t_now - t_fl2) + 0.033
        ev2.update(t_now)
        if ev2.last_hit is not None:
            break
    assert ev2.last_hit is True
    assert ev2.last_miss_cm < 2.0

    # 3. z=-20 gizleme/teleport sahte isabet uretmemeli
    sup3 = _StubSup([0.033, 2.0 + 0.385, -20.0], [0.0, 0.0, 1.0131], [1, 0, 0, 0, 1, 0, 0, 0, 1])
    ev3 = VirtualBallisticsEvaluator(bullet_speed=10.0, supervisor=sup3)
    ev3.update(0.032)
    sup3.balloon._pos[2] = 0.80  # z=-20'den yukari teleport
    ev3.fire_shot(dist_m=1.80, sim_time=0.032, muzzle_pos=(0.0, 0.075, 1.0387), dir_vec=(0.0, 1.0, 0.0))
    ev3.update(0.064)
    assert ev3.last_hit is None

    # 4. turret_fcs.wbt balon gorsel olcegi (1.8x) ve flywheel launcher drag sozlesmesi
    fcs_wbt = (REPO_ROOT / "webots" / "worlds" / "turret_fcs.wbt").read_text(encoding="utf-8")
    launcher_src = (
        REPO_ROOT / "webots" / "controllers" / "webots_turret_fcs" / "webots_flywheel_launcher.py"
    ).read_text(encoding="utf-8")
    assert "scale 1.8 1.8 1.8" in fcs_wbt
    assert "linear 0.0" in launcher_src
    assert "def pop_spawned_events" in launcher_src


def test_webots_flywheel_launcher_hal_miss_and_telemetry_csv_runtime(monkeypatch, tmp_path):
    """WebotsFlywheelLauncher, WebotsHardwareInterface, MISS/HUD ve TelemetryLogger save() akisini dogrular."""
    import collections
    import csv
    import sys
    import types
    import numpy as np
    from webots.controllers.webots_turret_fcs.webots_flywheel_launcher import (
        WebotsFlywheelLauncher,
        rot_matrix_to_axis_angle,
    )
    from webots.controllers.webots_turret_fcs.webots_telemetry_logger import WebotsTelemetryLogger
    from webots.controllers.webots_turret_fcs.webots_virtual_ballistics import VirtualBallisticsEvaluator

    # 1. rot_matrix_to_axis_angle 0 ve 180 deg sinirlari
    assert rot_matrix_to_axis_angle([[1, 0, 0], [0, 1, 0], [0, 0, 1]]) == "0 0 1 0"
    # 180 deg Y-donusu -> trace = -1 -> norm < 1e-6 guvenli donus
    assert rot_matrix_to_axis_angle([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]) == "0 0 1 0"

    # 2. WebotsFlywheelLauncher: spinup/stop, solenoid FSM, stuck-sensor fallback (0.15s), drag & cleanup (>2.5s), emergency_stop
    class _FakeMotor:
        def __init__(self):
            self.pos = None
            self.vel = None

        def setPosition(self, p):
            self.pos = p

        def setVelocity(self, v):
            self.vel = v

    class _FakeSensor:
        def __init__(self, val=0.0):
            self.val = val
            self.enabled = None

        def enable(self, ts):
            self.enabled = ts

        def getValue(self):
            return self.val

    class _FakeNode:
        def __init__(self, pos=(0.0, 0.0, 1.0131)):
            self._pos = list(pos)
            self._rot = [1, 0, 0, 0, 1, 0, 0, 0, 1]
            self.vel = None
            self.forces = []
            self.removed = False

        def getPosition(self):
            return list(self._pos)

        def getOrientation(self):
            return list(self._rot)

        def setVelocity(self, v):
            self.vel = v

        def getVelocity(self):
            return [0.0, 10.0, 0.0, 0.0, 0.0, 0.0]

        def addForce(self, f, rel):
            self.forces.append((f, rel))

        def remove(self):
            self.removed = True

    class _FakeChildren:
        def __init__(self):
            self.nodes = []

        def importMFNodeFromString(self, idx, s):
            self.nodes.append(_FakeNode())

        def getMFNode(self, idx):
            return self.nodes[idx]

    class _FakeRobot:
        def __init__(self):
            self.t = 0.0
            self.fw_l = _FakeMotor()
            self.fw_r = _FakeMotor()
            self.sol = _FakeMotor()
            self.sol_s = _FakeSensor(0.0)
            self.kafa = _FakeNode()
            self.children = _FakeChildren()

        def getTime(self):
            return self.t

        def getBasicTimeStep(self):
            return 4

        def getRoot(self):
            return types.SimpleNamespace(getField=lambda name: self.children)

        def getFromDef(self, name):
            return self.kafa if name == "KAFA_BLOGU" else None

        def getDevice(self, name):
            return {
                "flywheel_left": self.fw_l,
                "flywheel_right": self.fw_r,
                "solenoid": self.sol,
                "solenoid_sensor": self.sol_s,
            }.get(name)

    rob = _FakeRobot()
    launcher = WebotsFlywheelLauncher(rob)
    launcher.start_spinup()
    assert launcher.is_spinning is True and rob.fw_l.vel == launcher.TARGET_RAD_S

    # Normal FSM: pushing -> holding -> spawn -> retracting -> idle
    rob.t = 1.0
    launcher.trigger()
    assert launcher.solenoid_state == "pushing"
    rob.sol_s.val = 0.045
    rob.t = 1.032
    launcher.update(rob.t)
    assert launcher.solenoid_state == "holding"
    evts = launcher.pop_spawned_events()
    assert len(evts) == 1 and launcher.pop_spawned_events() == []
    assert rob.children.nodes[0].forces  # karesel drag addForce uygulandi

    rob.t = 1.12
    launcher.update(rob.t)
    assert launcher.solenoid_state == "retracting"
    rob.sol_s.val = 0.0
    launcher.update(1.15)
    assert launcher.solenoid_state == "idle"

    # Stuck sensor (> 0.15s) fallback still spawns dart & retracts
    rob.t = 2.0
    launcher.trigger()
    rob.sol_s.val = 0.0  # sensor ilerlemiyor!
    launcher.update(2.20)
    assert launcher.solenoid_state == "retracting"
    assert len(launcher.pop_spawned_events()) == 1

    # > 2.5s eski dartlar temizlenmeli; emergency_stop her seyi sifirlamali
    launcher.update(5.0)
    assert launcher.active_dart_nodes == []
    assert all(n.removed for n in rob.children.nodes)
    launcher.trigger()
    launcher.emergency_stop()
    assert launcher.is_spinning is False and launcher.solenoid_state == "idle" and launcher.pending_dart_spawn is False

    # 3. WebotsHardwareInterface: get_observation 3-kare gecikme kuyrugu, LiDAR kapi, invert ve set_neutral
    fake_cam = types.SimpleNamespace(
        enable=lambda ts: None,
        getWidth=lambda: 4,
        getHeight=lambda: 4,
        getImage=lambda: bytes([128] * (4 * 4 * 4)),
    )
    fake_lidar = types.SimpleNamespace(enable=lambda ts: None, getValue=lambda: 2.1)
    fake_pan_m = _FakeMotor()
    fake_tilt_m = _FakeMotor()
    fake_pan_s = _FakeSensor(math.radians(5.0))
    fake_tilt_s = _FakeSensor(math.radians(-3.0))

    class _HalSup:
        t = 0.0

        def getBasicTimeStep(self):
            return 4

        def getTime(self):
            return self.t

        def getDevice(self, name):
            return {
                "pan_motor": fake_pan_m,
                "tilt_motor": fake_tilt_m,
                "pan_sensor": fake_pan_s,
                "tilt_sensor": fake_tilt_s,
                "c270": fake_cam,
                "tf_luna": fake_lidar,
            }.get(name)

    fake_sup = _HalSup()
    monkeypatch.setenv("WEBOTS_OBS_DELAY_S", "0.50")  # 0.12'ye kirpilmali
    monkeypatch.setitem(sys.modules, "controller", types.SimpleNamespace(Supervisor=lambda: fake_sup))
    sys.modules.pop("webots.controllers.webots_turret_fcs.webots_hardware_interface", None)
    from webots.controllers.webots_turret_fcs.webots_hardware_interface import WebotsHardwareInterface

    hal = WebotsHardwareInterface()
    assert hal.observation_delay_s == pytest.approx(0.12)
    assert hal.get_distance_and_strength() == (210, 1500)
    hal.pan_invert = True
    hal.tilt_invert = False
    assert hal.get_motor_positions_deg()[0] == pytest.approx(-5.0)

    # Zaman ilerledikce eski ornekten okuyup sonradan yeni ornege gecmeli
    fake_sup.t = 0.00
    hal.get_observation()
    fake_pan_s.val = math.radians(10.0)
    fake_sup.t = 0.05
    _, p_old, _, _, _ = hal.get_observation()
    assert p_old == pytest.approx(-5.0)
    fake_sup.t = 0.20
    _, p_new, _, _, _ = hal.get_observation()
    assert p_new == pytest.approx(-10.0)

    hal.apply_delta_commands(2.0, 1.0, is_firing=True)
    assert fake_pan_m.pos is not None and fake_tilt_m.pos is not None
    hal.set_neutral()
    assert isinstance(hal.observation_queue, collections.deque) and len(hal.observation_queue) == 0
    assert hal.cmd_pan_deg == 0.0 and hal.cmd_tilt_deg == 0.0

    # 4. VirtualBallisticsEvaluator MISS (POP gondermemeli) ve HUD DISPLAY_DURATION zaman asimi
    miss_balloon = _FakeNode(pos=[3.0, 5.0, 0.5])
    miss_sup = types.SimpleNamespace(getFromDef=lambda name: miss_balloon if name == "BALLOON" else _FakeNode())
    ev_miss = VirtualBallisticsEvaluator(bullet_speed=10.0, supervisor=miss_sup)
    ev_miss.fire_shot(dist_m=1.80, sim_time=0.0, muzzle_pos=(0.0, 0.075, 1.0), dir_vec=(0.0, 1.0, 0.0))
    for k in range(1, 36):
        ev_miss.update(k * 0.032)
    assert ev_miss.last_hit is False
    assert getattr(miss_balloon, "custom_data", None) is None
    assert ev_miss.get_hud_result(ev_miss.last_result_sim_time + 0.1)[0] is not None
    assert ev_miss.get_hud_result(ev_miss.last_result_sim_time + ev_miss.DISPLAY_DURATION + 0.1) == (None, None)

    # 5. WebotsTelemetryLogger save() CSV satir/baslik eslesmesi
    from turret_fcs.fcs_manager import FCSManager

    monkeypatch.delenv("WEBOTS_TELEMETRY_PATH", raising=False)
    tlog = WebotsTelemetryLogger(output_dir=tmp_path)
    tlog.log(
        frame_id=1,
        sim_t=0.032,
        dt=0.032,
        fps=30.0,
        fcs=FCSManager("P"),
        hw=hal,
        best_box=None,
    )
    tlog.save()
    tlog.save()  # ikinci cagri idempotent
    with tlog.csv_path.open(encoding="utf-8") as fh:
        csv_rows = list(csv.reader(fh))
    assert len(csv_rows) == 2
    assert len(csv_rows[0]) == len(WebotsTelemetryLogger.HEADERS) == len(csv_rows[1])
    assert isinstance(np.zeros(1), np.ndarray)


def test_webots_dart_and_basket_pure_rl_contracts():
    """Webots Dart ve Basket kontrolculerinin sifir-RK4 AST, 0-wrapper, PRE_AIM/RL_FIRE ve guvenlik sozlesmelerini dogrular."""
    import ast

    dart_ctrl_path = REPO_ROOT / "webots" / "controllers" / "webots_turret_dart" / "webots_turret_dart.py"
    basket_ctrl_path = REPO_ROOT / "webots" / "controllers" / "webots_turret_basket" / "webots_turret_basket.py"
    dart_src = dart_ctrl_path.read_text(encoding="utf-8")
    basket_src = basket_ctrl_path.read_text(encoding="utf-8")

    # 1. AST/Import sifir-RK4 ve sifir analitik ILC kontrolu
    def _collect_refs(source: str) -> set[str]:
        tree = ast.parse(source)
        refs: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    refs.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    refs.add(alias.name)
            elif isinstance(node, ast.Name):
                refs.add(node.id)
            elif isinstance(node, ast.Attribute):
                refs.add(node.attr)
        return refs

    dart_refs = _collect_refs(dart_src)
    for forbidden in (
        "solve_rk4_dart_trajectory",
        "solve_rk4_launch",
        "solve_webots_3d_launch",
        "_predict_crosswind_drift_m",
    ):
        assert forbidden not in dart_refs, f"webots_turret_dart.py icinde yasakli referans: {forbidden}"

    basket_refs = _collect_refs(basket_src)
    for forbidden in ("solve_basket_baseline", "solve_rk4_trajectory"):
        assert forbidden not in basket_refs, f"webots_turret_basket.py icinde yasakli referans: {forbidden}"

    # 2. 0-wrapper varsayilan takipci + PRE_AIM -> READY (volan kapali) -> ARM -> RL FIRE sozlesmesi
    assert "DartTracker() if tuning_json is None" in dart_src
    assert "CupTracker() if tuning_json is None" in basket_src
    assert "engagement.begin_pre_aim(" in dart_src
    assert "engagement.begin_pre_aim(" in basket_src
    assert "active=(eng_step.cmd_state in (STATE_LOCKED, STATE_FIRING))" in dart_src
    assert "active=(eng_step.cmd_state in (STATE_LOCKED, STATE_FIRING))" in basket_src
    assert "DART_ROTATING_SPEED_DPS" in dart_src
    assert "tracker.predict_fire()" in dart_src
    assert "engagement.arm(" in dart_src and "engagement.cancel(" in dart_src
    assert "engagement.arm(" in basket_src and "engagement.cancel(" in basket_src

    # 3. Dunya dosyalari beklenen hedef dugumlerini icermeli
    dart_wbt = (REPO_ROOT / "webots" / "worlds" / "turret_dart.wbt").read_text(encoding="utf-8")
    basket_wbt = (REPO_ROOT / "webots" / "worlds" / "turret_basket.wbt").read_text(encoding="utf-8")
    assert "DEF DARTBOARD Solid" in dart_wbt and "DEF DART_DESK Desk" in dart_wbt
    assert "DEF CUP Robot" in basket_wbt and "DEF CUP_DESK Desk" in basket_wbt
    assert 'controller "webots_turret_dart"' in dart_wbt
    assert 'controller "webots_turret_basket"' in basket_wbt

    # 4. Cift cos_tilt carpimi olmamali, Basket plant.backlash_pan_out oracle'ini okumamali,
    #    Dart gecikmeli obs_board_rot_deg ve tracker.is_rotating_mode kullanmali
    assert "* cos_tilt" not in dart_src
    assert "* cos_tilt" not in basket_src
    assert "plant.backlash_pan_out" not in basket_src
    assert "obs_board_rot_deg" in dart_src
    assert "engagement.moving_mode = is_moving_detected" in dart_src
