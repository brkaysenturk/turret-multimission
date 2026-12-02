"""SSOT konfigurasyon tutarliligi: parametreler, C basliklari ve dosya yollari."""
import math

from turret_fcs.config import CONFIG
from turret_fcs.p_controller import PController
from turret_fcs.lock_manager import LockManager
from turret_fcs.kalman_filter import KalmanFilter
from turret_fcs.rl_controller import RLController
from turret_fcs.rl.turret_env import TurretEnv
from turret_fcs.velocity_ff import VelocityFeedforward


def test_config_ssot_and_component_defaults():
    """Tum alt bilesenlerin (P, VFF, RL, Kalman, Lock, Env, Optik) CONFIG SSOT degerlerini dogru okudugunu dogrular."""
    p = PController()
    vff = VelocityFeedforward()
    lm = LockManager()
    kf = KalmanFilter()
    rl = RLController(auto_load=False)
    env = TurretEnv(enable_randomization=False)

    # 1. P Kontrolcu SSOT
    assert math.isclose(p.kp_frame_pan, CONFIG.control.kp_pan, abs_tol=1e-5)
    assert math.isclose(p.kp_frame_tilt, CONFIG.control.kp_tilt, abs_tol=1e-5)
    assert math.isclose(p.deadband_pan, CONFIG.control.deadband_pan_deg, abs_tol=1e-5)
    assert math.isclose(p.deadband_tilt, CONFIG.control.deadband_tilt_deg, abs_tol=1e-5)
    assert math.isclose(p.max_output, CONFIG.control.max_output_deg, abs_tol=1e-5)
    assert math.isclose(p.alpha, CONFIG.control.alpha_filter, abs_tol=1e-5)
    assert math.isclose(p.cmd_accel_pan_deg_s2, CONFIG.control.cmd_accel_pan_deg_s2, abs_tol=1e-6)
    assert math.isclose(p.cmd_accel_tilt_deg_s2, CONFIG.control.cmd_accel_tilt_deg_s2, abs_tol=1e-6)
    assert vff.enabled == CONFIG.control.vff_enabled
    assert math.isclose(vff.gain, CONFIG.control.vff_gain, abs_tol=1e-6)
    assert math.isclose(vff.deadband_low_deg_s, CONFIG.control.vff_deadband_low_deg_s, abs_tol=1e-6)
    assert math.isclose(vff.deadband_high_deg_s, CONFIG.control.vff_deadband_high_deg_s, abs_tol=1e-6)
    assert math.isclose(vff.max_speed_deg_s, CONFIG.control.max_vff_speed_deg_s, abs_tol=1e-6)

    # 2. LockManager & Kalman SSOT
    assert lm.lock_threshold_frames == CONFIG.lock.lock_threshold_frames
    assert math.isclose(lm.lock_exit_margin_deg, CONFIG.lock.lock_exit_margin_deg, abs_tol=1e-5)
    assert math.isclose(kf.sigma_a, CONFIG.kalman.sigma_a, abs_tol=1e-5)
    assert math.isclose(kf.outlier_jump_px, CONFIG.kalman.outlier_jump_px, abs_tol=1e-5)
    assert kf.reacquire_frames == CONFIG.kalman.reacquire_frames
    assert math.isclose(CONFIG.kalman.outlier_jump_px, 100.0, abs_tol=1e-5)
    assert CONFIG.kalman.reacquire_frames == 3
    assert CONFIG.control.cmd_accel_pan_deg_s2 > CONFIG.control.cmd_accel_tilt_deg_s2 > 0.0
    assert CONFIG.mount.servo_tau <= CONFIG.control.ego_tau_s <= 0.08
    assert math.isclose(CONFIG.control.lead_time_max_s, 0.40, abs_tol=1e-5)

    # Capraz gorev (cross-mission) fiziksel SSOT tutarliligi
    from turret_basket.config import CONFIG as BASKET_CONFIG
    from turret_dart.config import CONFIG as DART_CONFIG

    assert math.isclose(
        CONFIG.ballistics.projectile_cross_area_m2,
        BASKET_CONFIG.ballistics.cross_area_m2,
        abs_tol=1e-9,
    )
    assert math.isclose(
        BASKET_CONFIG.ballistics.cross_area_m2,
        DART_CONFIG.ballistics.cross_area_m2,
        abs_tol=1e-9,
    )
    assert BASKET_CONFIG.ballistics.min_speed_mps == BASKET_CONFIG.rl.speed_min_mps
    assert DART_CONFIG.ballistics.min_speed_mps == DART_CONFIG.rl.speed_min_mps

    # 3. RL Kontrolcu & Egitim Ortami SSOT
    assert rl.soft_deadband_enabled == CONFIG.rl.soft_deadband_enabled
    assert math.isclose(rl.reversal_damping, CONFIG.rl.reversal_damping, abs_tol=1e-6)
    assert math.isclose(rl.taper_pan_deg, CONFIG.rl.taper_pan_deg, abs_tol=1e-6)
    assert math.isclose(rl.taper_tilt_deg, CONFIG.rl.taper_tilt_deg, abs_tol=1e-6)
    assert math.isclose(rl.cmd_accel_pan_deg_s2, CONFIG.rl.cmd_accel_pan_deg_s2, abs_tol=1e-6)
    assert math.isclose(rl.cmd_accel_tilt_deg_s2, CONFIG.rl.cmd_accel_tilt_deg_s2, abs_tol=1e-6)
    assert math.isclose(rl.dist_min_m, CONFIG.rl.dist_min_m, abs_tol=1e-6)
    assert math.isclose(rl.dist_max_m, CONFIG.rl.dist_max_m, abs_tol=1e-6)
    assert math.isclose(rl.deadband_pan_deg, CONFIG.rl.deadband_pan_deg, abs_tol=1e-6)
    assert math.isclose(rl.deadband_tilt_deg, CONFIG.rl.deadband_tilt_deg, abs_tol=1e-6)

    for obj in (rl, env):
        assert math.isclose(obj.max_step_pan_deg, CONFIG.actuator.max_step_pan_deg, abs_tol=1e-5)
        assert math.isclose(obj.max_step_tilt_deg, CONFIG.actuator.max_step_tilt_deg, abs_tol=1e-5)
    assert math.isclose(env.d_err_scale, CONFIG.rl.d_err_scale, abs_tol=1e-6)
    assert math.isclose(env.d_err_ema_alpha, CONFIG.rl.d_err_ema_alpha, abs_tol=1e-6)
    assert math.isclose(env.dist_min_m, CONFIG.rl.dist_min_m, abs_tol=1e-6)
    assert math.isclose(env.dist_max_m, CONFIG.rl.dist_max_m, abs_tol=1e-6)
    assert math.isclose(env.yolo_noise_std, CONFIG.rl.yolo_noise_std, abs_tol=1e-6)
    assert env.max_steps == CONFIG.rl.episode_steps
    assert math.isclose(env.servo_deadband, CONFIG.actuator.servo_deadband_deg, abs_tol=1e-5)
    assert math.isclose(env.backlash_deg, CONFIG.actuator.backlash_deg, abs_tol=1e-5)
    assert math.isclose(env.lambda_u, CONFIG.rl.lambda_u, abs_tol=1e-6)
    assert math.isclose(env.mu_du, CONFIG.rl.mu_du, abs_tol=1e-6)
    assert math.isclose(env.progress_gain, CONFIG.rl.progress_gain, abs_tol=1e-6)
    assert math.isclose(env.error_gain, CONFIG.rl.error_gain, abs_tol=1e-6)

    # 5. Optik ve Model Yollari
    assert CONFIG.optics.compute_fx(1280) > 1000.0
    assert CONFIG.optics.compute_fy(720) > 1000.0
    assert CONFIG.optics.h_fov_deg > CONFIG.optics.v_fov_deg
    assert CONFIG.paths.yolo_model.endswith(".pt")

    # 6. Webots Virtual Ballistics SSOT
    from webots.controllers.webots_turret_fcs import webots_virtual_ballistics as vball

    evaluator = vball.VirtualBallisticsEvaluator(bullet_speed=10.0)
    assert math.isclose(
        evaluator.DISPLAY_DURATION,
        CONFIG.ballistics.eval_display_time_s,
        abs_tol=1e-6,
    )


def test_every_config_field_is_read():
    """SSOT: her CONFIG alani uretim kodunda AST duzeyinde en az bir kez okunmali (yorum/ilgisiz sinif disi)."""
    import ast
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    cfg_text = (root / "turret_fcs" / "config.py").read_text(encoding="utf-8")
    sections: dict[str, list[str]] = {}
    section = None
    for line in cfg_text.splitlines():
        match = re.match(r"class (\w+)Config", line)
        if match:
            sec_name = match.group(1)
            section = None if sec_name == "Turret" else sec_name.lower()
            if section:
                sections.setdefault(section, [])
            continue
        field = re.match(r"\s+(\w+):\s", line)
        if field and section:
            sections[section].append(field.group(1))

    valid_sections = set(sections.keys()) | {"paths"}
    used_pairs: set[tuple[str, str]] = set()
    used_root_attrs: set[str] = set()

    for pattern in ("turret_fcs/**/*.py", "webots/controllers/**/*.py", "analysis/turret_fcs/**/*.py"):
        for path in root.glob(pattern):
            if path.name == "config.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
            aliases: dict[str, str] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
                    if node.value.attr in valid_sections:
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                aliases[target.id] = node.value.attr
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    if isinstance(node.value, ast.Attribute):
                        used_pairs.add((node.value.attr, node.attr))
                    elif isinstance(node.value, ast.Name):
                        if node.value.id in aliases:
                            used_pairs.add((aliases[node.value.id], node.attr))
                        elif node.value.id in ("CONFIG", "cfg"):
                            used_root_attrs.add(node.attr)

    unused = []
    for sec, fields in sections.items():
        alt_sec = "paths" if sec == "path" else sec
        for name in fields:
            if (sec, name) not in used_pairs and (alt_sec, name) not in used_pairs:
                unused.append(f"{sec}.{name}")
    assert unused == [], f"unused CONFIG fields: {unused}"


def test_python_and_c_protocol_headers_match():
    """Python protocol.py modulleri ile birlesik stm32/Core/Inc/protocol.h uyumu."""
    import re
    from pathlib import Path
    import turret_fcs.protocol as p_fcs
    import turret_basket.protocol as p_basket
    import turret_dart.protocol as p_dart

    root = Path(__file__).resolve().parents[2]
    macro_re = re.compile(r"#define\s+(\w+)\s+(0x[0-9A-Fa-f]+|\d+(?:\.\d+)?)[uUfF]*")

    hdr_path = root / "stm32" / "Core" / "Inc" / "protocol.h"
    text = hdr_path.read_text(encoding="utf-8")
    macros = {}
    for name, raw_val in macro_re.findall(text):
        macros[name] = float(raw_val) if "." in raw_val else int(raw_val, 0)

    for py_mod in (p_fcs, p_basket, p_dart):
        assert macros["PROTO_PC_TO_STM_HEADER"] == py_mod.PC_TO_STM_HEADER
        assert macros["PROTO_STM_TO_PC_HEADER"] == py_mod.STM_TO_PC_HEADER
        assert macros["PROTO_LUNA_HEADER"] == py_mod.LUNA_HEADER
        assert macros["PROTO_CMD_FRAME_LEN"] == py_mod.CMD_FRAME_LEN
        assert macros["PROTO_TLM_FRAME_LEN"] == py_mod.TLM_FRAME_LEN
        assert macros["PROTO_LUNA_FRAME_LEN"] == py_mod.LUNA_FRAME_LEN
        assert math.isclose(macros["PROTO_ANGLE_SCALE"], py_mod.ANGLE_SCALE, abs_tol=1e-6)
        assert math.isclose(macros["PROTO_ANGLE_OFFSET_DEG"], py_mod.ANGLE_OFFSET_DEG, abs_tol=1e-6)
        assert macros["PROTO_STATE_TRACKING"] == py_mod.STATE_TRACKING
        assert macros["PROTO_STATE_LOCKED"] == py_mod.STATE_LOCKED
        assert macros["PROTO_STATE_FIRING"] == py_mod.STATE_FIRING
        assert macros["PROTO_STATE_ESTOP"] == py_mod.STATE_ESTOP
        assert macros["PROTO_STATE_MASK"] == py_mod.STATE_MASK
        assert macros["PROTO_FLAG_SMOOTH"] == py_mod.FLAG_SMOOTH

    for attr in (
        "PC_TO_STM_HEADER", "STM_TO_PC_HEADER", "LUNA_HEADER",
        "CMD_FRAME_LEN", "TLM_FRAME_LEN", "LUNA_FRAME_LEN",
        "ANGLE_SCALE", "ANGLE_OFFSET_DEG",
        "STATE_TRACKING", "STATE_LOCKED", "STATE_FIRING", "STATE_ESTOP",
        "STATE_MASK", "FLAG_SMOOTH",
        "CMD_FORMAT", "TLM_FORMAT",
    ):
        assert getattr(p_fcs, attr) == getattr(p_basket, attr) == getattr(p_dart, attr)

    servo_hdr = (root / "stm32" / "Core" / "Inc" / "servo_driver.h").read_text(encoding="utf-8")
    servo_macros = {
        name: float(val) if "." in val else int(val, 0)
        for name, val in macro_re.findall(servo_hdr)
    }
    assert math.isclose(servo_macros["TILT_MAX_DEG"], 135.0, abs_tol=1e-5)
    assert math.isclose(servo_macros["MAX_STEP_TILT_DEG"], 1.5, abs_tol=1e-5)
    assert math.isclose(servo_macros["MAX_RATE_PAN_DPS"], 60.0, abs_tol=1e-5)
    assert math.isclose(servo_macros["MAX_RATE_TILT_DPS"], 60.0, abs_tol=1e-5)

    from turret_basket.config import CONFIG as BASKET_CONFIG
    from turret_dart.config import CONFIG as DART_CONFIG
    from analysis.turret_basket.calibration.pwm_fire_test import MIN_FIRE_PWM

    assert math.isclose(servo_macros["PAN_MIN_DEG"], BASKET_CONFIG.hardware.pan_min_deg, abs_tol=1e-5)
    assert math.isclose(servo_macros["PAN_MAX_DEG"], BASKET_CONFIG.hardware.pan_max_deg, abs_tol=1e-5)
    assert math.isclose(servo_macros["TILT_MIN_DEG"], BASKET_CONFIG.hardware.tilt_min_deg, abs_tol=1e-5)
    assert math.isclose(servo_macros["PAN_MIN_DEG"], DART_CONFIG.hardware.pan_min_deg, abs_tol=1e-5)
    assert math.isclose(servo_macros["PAN_MAX_DEG"], DART_CONFIG.hardware.pan_max_deg, abs_tol=1e-5)
    assert math.isclose(servo_macros["TILT_MIN_DEG"], DART_CONFIG.hardware.tilt_min_deg, abs_tol=1e-5)
    assert math.isclose(servo_macros["MAX_STEP_PAN_DEG"], CONFIG.actuator.max_step_pan_deg, abs_tol=1e-5)
    assert macros["PROTO_ESTOP_CONFIRM_FRAMES"] == 2

    fw_hdr = (root / "stm32" / "Core" / "Inc" / "flywheel_solenoid.h").read_text(encoding="utf-8")
    fw_macros = {
        name: float(val) if "." in val else int(val, 0)
        for name, val in macro_re.findall(fw_hdr)
    }
    assert fw_macros["FLYWHEEL_DEFAULT_DUTY_PCT"] == CONFIG.flywheel.duty_pct
    assert fw_macros["FLYWHEEL_MIN_FIRE_DUTY"] == MIN_FIRE_PWM
    assert math.isclose(
        fw_macros["SOLENOID_PULSE_MS"] / 1000.0,
        CONFIG.ballistics.firing_pulse_s,
        abs_tol=1e-6,
    )
    assert math.isclose(
        fw_macros["SOLENOID_PULSE_MS"] / 1000.0,
        BASKET_CONFIG.ballistics.firing_pulse_s,
        abs_tol=1e-6,
    )
    assert math.isclose(
        fw_macros["SOLENOID_PULSE_MS"] / 1000.0,
        DART_CONFIG.ballistics.firing_pulse_s,
        abs_tol=1e-6,
    )
