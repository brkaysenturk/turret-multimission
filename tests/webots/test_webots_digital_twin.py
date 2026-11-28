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

import math
from pathlib import Path
from types import SimpleNamespace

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

    assert "maxPosition 0.7854" in basket_wbt
    assert "maxPosition 0.5236" not in basket_wbt
    assert "maxPosition 0.7854" in dart_wbt
    assert "maxPosition 0.5236" not in dart_wbt
    assert "DEF KAFA_BLOGU Solid" in fcs_wbt
    assert "webots/controllers/*/runtime.ini" in gitignore


def test_webots_vff_f_key_toggle_in_p_mode_only():
    from turret_fcs.engagement import EngagementManager
    from turret_fcs.fcs_manager import FCSManager
    from turret_fcs.keymap import process_key_event

    fcs = FCSManager(control_mode="P")
    eng = EngagementManager()
    logs = []

    def log_cb(msg, color=(255, 255, 255)):
        logs.append((msg, color))

    # 1. allow_vff_toggle=False: 'F'/'f' yok sayilir
    initial_enabled = fcs.vff.enabled
    process_key_event(ord("f"), fcs, eng, False, 1.0, True, log_event_cb=log_cb)
    process_key_event(ord("F"), fcs, eng, False, 1.1, True, log_event_cb=log_cb)
    assert fcs.vff.enabled is initial_enabled
    assert logs == []

    # 2. allow_vff_toggle=True ve P modunda: darbesiz gecis (last_vff sifirlanir)
    fcs.vff.set_enabled(True)
    fcs.vff.last_vff_pan_deg_s = 4.5
    fcs.vff.last_vff_tilt_deg_s = -2.0

    process_key_event(ord("f"), fcs, eng, False, 1.2, True, log_event_cb=log_cb, allow_vff_toggle=True)
    assert fcs.vff.enabled is False
    assert fcs.vff.last_vff_pan_deg_s == 0.0
    assert fcs.vff.last_vff_tilt_deg_s == 0.0
    assert "DISABLED" in logs[-1][0]

    process_key_event(ord("F"), fcs, eng, False, 1.3, True, log_event_cb=log_cb, allow_vff_toggle=True)
    assert fcs.vff.enabled is True
    assert "ENABLED" in logs[-1][0]

    # 3. RL modunda F tusu VFF durumunu degistirmemeli
    fcs.control_mode = "RL"
    prev_vff = fcs.vff.enabled
    process_key_event(ord("f"), fcs, eng, False, 1.4, True, log_event_cb=log_cb, allow_vff_toggle=True)
    assert fcs.vff.enabled is prev_vff
    assert "ONLY AVAILABLE IN P MODE" in logs[-1][0]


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
