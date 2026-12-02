#!/usr/bin/env python3
"""
================================================================================
MODUL: SSOT PARAMETRE DISA AKTARICISI (PYTHON -> MATLAB, TURRET MULTI-MISSION)
================================================================================
turret_fcs.config.CONFIG, turret_basket.config.CONFIG ve turret_dart.config.CONFIG
icindeki tum optik, kontrol (Tip-1 P / Kalman VFF / 15-D PPO RL), eyleyici,
Kalman, balistik, volan, kilit ve CAD v10 fizik parametrelerini tek kaynak (SSOT)
olarak analysis/turret_fcs/system/matlab/ssot_params.json dosyasina aktarir.
================================================================================
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_basket.config import CONFIG as BASKET_CONFIG  # noqa: E402
from turret_dart.config import CONFIG as DART_CONFIG  # noqa: E402
from turret_fcs.config import CONFIG as FCS_CONFIG  # noqa: E402
from turret_fcs.rl.sysid_profile import load_sysid_profile  # noqa: E402


def _compute_discrete_actuator_zoh(
    k_nom: float, tau_s: float, ts_s: float
) -> tuple[list[list[float]], list[list[float]]]:
    """
    Type-1 servo actuator state-space for step input u_step [deg/frame]:
      theta_dot = omega
      omega_dot = -(1/tau)*omega + (K / (tau * Ts)) * u_step
    Returns exact ZOH (A_d, B_d) matching MATLAB c2d(tf(K/Ts, [tau, 1, 0]), Ts, 'zoh').
    """
    a_c = np.array([[0.0, 1.0], [0.0, -1.0 / tau_s]], dtype=float)
    b_c = np.array([[0.0], [k_nom / (tau_s * ts_s)]], dtype=float)
    aug = np.zeros((3, 3), dtype=float)
    aug[:2, :2] = a_c * ts_s
    aug[:2, 2:3] = b_c * ts_s
    exp_aug = expm(aug)
    a_d = exp_aug[:2, :2]
    b_d = exp_aug[:2, 2:3]
    return a_d.tolist(), b_d.tolist()


def export_ssot_params(output_path: Path | None = None, use_sysid_plant: bool = False) -> Path:
    """Tum gorev CONFIG agaclarini ve ayrik eyleyici referans matrislerini JSON aktarir."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "ssot_params.json"

    sysid_profile, sysid_loaded = load_sysid_profile()

    fps = float(FCS_CONFIG.optics.default_fps)
    ts_s = 1.0 / fps
    if use_sysid_plant and sysid_loaded:
        k_nom = float(sysid_profile.gain_pan)
        tau_s = float(sysid_profile.tau_pan_s)
        theta_s = float(sysid_profile.delay_mean_s)
        delay_frames = max(1, int(round(theta_s * fps)))
    else:
        k_nom = 0.985
        tau_s = float(FCS_CONFIG.mount.servo_tau)
        theta_s = float(FCS_CONFIG.ballistics.system_latency_s)
        delay_frames = int(FCS_CONFIG.control.ego_delay_frames)
    a_d, b_d = _compute_discrete_actuator_zoh(k_nom, tau_s, ts_s)

    fcs_optics = {
        **asdict(FCS_CONFIG.optics),
        "fx": FCS_CONFIG.optics.compute_fx(FCS_CONFIG.optics.default_width),
        "fy": FCS_CONFIG.optics.compute_fy(FCS_CONFIG.optics.default_height),
    }
    fcs_ballistics = {
        **asdict(FCS_CONFIG.ballistics),
        "drag_k": FCS_CONFIG.ballistics.drag_k,
    }
    basket_ballistics = {
        **asdict(BASKET_CONFIG.ballistics),
        "drag_k": BASKET_CONFIG.ballistics.drag_k,
    }
    dart_ballistics = {
        **asdict(DART_CONFIG.ballistics),
        "drag_k": DART_CONFIG.ballistics.drag_k,
    }

    payload = {
        "schema_version": "1.0",
        "source": "turret_fcs/config.py + turret_basket/config.py + turret_dart/config.py",
        "fcs": {
            "optics": fcs_optics,
            "control": asdict(FCS_CONFIG.control),
            "actuator": asdict(FCS_CONFIG.actuator),
            "kalman": asdict(FCS_CONFIG.kalman),
            "ballistics": fcs_ballistics,
            "rl": asdict(FCS_CONFIG.rl),
            "flywheel": asdict(FCS_CONFIG.flywheel),
            "lidar": asdict(FCS_CONFIG.lidar),
            "mount": asdict(FCS_CONFIG.mount),
            "lock": asdict(FCS_CONFIG.lock),
            "patrol": asdict(FCS_CONFIG.patrol),
        },
        "basket": {
            "cup": {
                "mouth_diameter_m": BASKET_CONFIG.cup.mouth_diameter_m,
                "inner_mouth_diameter_m": BASKET_CONFIG.cup.inner_mouth_diameter_m,
                "inner_mouth_radius_cm": 0.5 * BASKET_CONFIG.cup.inner_mouth_diameter_m * 100.0,
                "height_m": BASKET_CONFIG.cup.height_m,
                "target_distance_min_m": BASKET_CONFIG.cup.target_distance_min_m,
                "target_distance_max_m": BASKET_CONFIG.cup.target_distance_max_m,
            },
            "ballistics": basket_ballistics,
            "cad_offsets": {
                "cam_forward_m": 0.055,
                "cam_down_m": 0.0314,
                "mouth_rim_offset_m": 0.011,
                "muzzle_arm_m": 0.075,
                "muzzle_up_m": 0.0256,
            },
        },
        "dart": {
            "board": {
                "board_diameter_m": DART_CONFIG.board.board_diameter_m,
                "bullseye_radius_m": DART_CONFIG.board.bullseye_radius_m,
                "outer_bull_radius_m": DART_CONFIG.board.outer_bull_radius_m,
                "board_radius_m": DART_CONFIG.board.board_radius_m,
                "target_distance_min_m": DART_CONFIG.board.target_distance_min_m,
                "target_distance_max_m": DART_CONFIG.board.target_distance_max_m,
                "nominal_distance_m": DART_CONFIG.board.nominal_distance_m,
            },
            "ballistics": dart_ballistics,
            "ilc_pan_gain": 0.75,
        },
        "plant": {
            "fps": fps,
            "ts_s": ts_s,
            "k_nom": k_nom,
            "tau_s": tau_s,
            "delay_frames": delay_frames,
            "theta_s": theta_s,
            "max_tilt_vff_speed_deg_s": 18.0,
            "A_d": a_d,
            "B_d": b_d,
        },
        "sysid": {
            "loaded": bool(sysid_loaded),
            **asdict(sysid_profile),
        },
        "cad_v10": {
            "gravity": float(FCS_CONFIG.ballistics.gravity_accel),
            "m_fork_kg": 0.16,
            "dim_fork_m": [0.171, 0.118, 0.210],
            "com_fork_m": [-0.0188, 0.0, 0.0954],
            "m_head_kg": 0.44,
            "dim_head_m": [0.118, 0.180, 0.149],
            "com_head_m": [0.0, 0.0196, 0.004],
            "z_pan_m": 0.1152,
            "z_tilt_m": 0.1879,
            "mg996r_stall_nm": 1.08,
            "mg996r_cont_nm": 0.32,
            "half_backlash_deg": 0.5 * float(FCS_CONFIG.actuator.backlash_deg),
            "rad_to_deg": 180.0 / math.pi,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export SSOT parameters to MATLAB JSON.")
    parser.add_argument("--output", type=str, default=None, help="Optional output JSON path.")
    parser.add_argument(
        "--use-sysid-plant",
        action="store_true",
        help="Use loaded sysid_profile.json values for nominal plant ZOH matrices.",
    )
    args = parser.parse_args(argv)
    out_path = export_ssot_params(
        output_path=Path(args.output) if args.output else None,
        use_sysid_plant=bool(args.use_sysid_plant),
    )
    print(f"Turret SSOT parameters exported to: {out_path}")


if __name__ == "__main__":
    main()
