"""
================================================================================
MODUL: WEBOTS KAPALI CEVRIM DIJITAL IKIZ DOGRULAMA PAKETI (DART & BASKET)
================================================================================
Gercek Webots dunya dosyalarini (`turret_dart.wbt`, `turret_basket.wbt`) ve
tam kapali cevrim denetleyicilerini (`webots_turret_dart.py`,
`webots_turret_basket.py`) sirali olarak (`--batch --minimize --no-rendering`)
calistirarak `PRE_AIM -> READY -> ARM -> (RL FIRE) -> FIRING -> RECOVER`
akisini dogrular ve sonuclari ozetler:

  1. turret_dart (ruzgarsiz, +2.0/-2.5 m/s bilinmeyen ruzgarli 4-atis, donen hedef RL FIRE)
  2. turret_basket (farkli mesafe ve masa yukseklikleri: 1.2 m .. 2.6 m)

KULLANIM:
  .\\venv\\Scripts\\python.exe -B analysis/eval_webots_closed_loop.py
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DART_WORLD = PROJECT_ROOT / "webots" / "worlds" / "turret_dart.wbt"
BASKET_WORLD = PROJECT_ROOT / "webots" / "worlds" / "turret_basket.wbt"
DART_CTRL = PROJECT_ROOT / "webots" / "controllers" / "webots_turret_dart" / "webots_turret_dart.py"
BASKET_CTRL = PROJECT_ROOT / "webots" / "controllers" / "webots_turret_basket" / "webots_turret_basket.py"


def _load_runtime():
    fcs_dir = str(PROJECT_ROOT / "analysis" / "turret_fcs")
    if fcs_dir not in sys.path:
        sys.path.insert(0, fcs_dir)
    import webots_optuna_runtime as rt

    return rt


def _build_controller_env(rt, extern_url: str, extra_env: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    webots_py = str(rt.WEBOTS_ROOT / "lib" / "controller" / "python")
    dll_dirs = [
        str(rt.WEBOTS_ROOT / "lib" / "controller"),
        str(rt.WEBOTS_ROOT / "msys64" / "mingw64" / "bin"),
    ]
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{webots_py}{os.pathsep}{PROJECT_ROOT}{os.pathsep}{old_pp}" if old_pp else f"{webots_py}{os.pathsep}{PROJECT_ROOT}"
    env["PATH"] = os.pathsep.join([d for d in dll_dirs if os.path.exists(d)] + [env.get("PATH", "")])
    env["WEBOTS_HOME"] = str(rt.WEBOTS_ROOT)
    env["WEBOTS_CONTROLLER_URL"] = extern_url
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    env.update(extra_env)
    return env


def _analyze_telemetry_phases(csv_path: Path) -> dict[str, Any]:
    """Telemetri CSV'sinden ilk kilit, PRE_AIM->READY yerlesme ve takip hatasini cikarir."""
    if not csv_path.exists():
        return {"frames": 0}
    rows: list[dict[str, float]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "t": float(row["sim_time_sec"]),
                    "det": float(row["target_detected"]),
                    "ep": float(row["err_pan"]),
                    "et": float(row["err_tilt"]),
                    "lk": float(row["is_locked"]),
                    "cp": float(row["cmd_pan_deg"]),
                    "ct": float(row["cmd_tilt_deg"]),
                }
            )
    if not rows:
        return {"frames": 0}

    first_lock_idx = next((i for i, r in enumerate(rows) if r["lk"] >= 0.5), None)
    t_first_lock = rows[first_lock_idx]["t"] if first_lock_idx is not None else None
    t_ready_est = None
    pre_aim_settle_s = None

    if first_lock_idx is not None:
        # Kilit anindan sonra PRE_AIM balistik aciya kayip durdugu ilk kare READY gecisidir
        moved_in_pre_aim = False
        for i in range(first_lock_idx + 1, len(rows)):
            dtilt = abs(rows[i]["ct"] - rows[i - 1]["ct"])
            dpan = abs(rows[i]["cp"] - rows[i - 1]["cp"])
            if dtilt > 0.03 or dpan > 0.03:
                moved_in_pre_aim = True
            elif moved_in_pre_aim and dtilt <= 0.02 and dpan <= 0.02:
                t_ready_est = rows[i]["t"]
                pre_aim_settle_s = round(max(0.0, t_ready_est - t_first_lock), 3)
                break
            elif not moved_in_pre_aim and (i - first_lock_idx) >= 2:
                t_ready_est = rows[i]["t"]
                pre_aim_settle_s = round(max(0.0, t_ready_est - t_first_lock), 3)
                break
        if t_ready_est is None:
            t_ready_est = t_first_lock
            pre_aim_settle_s = 0.0

    det_rows = [r for r in rows[: (first_lock_idx + 1 if first_lock_idx is not None else len(rows))] if r["det"] >= 0.5]
    mean_abs_err = (
        float(np.mean([np.hypot(r["ep"], r["et"]) for r in det_rows]))
        if det_rows
        else None
    )
    return {
        "frames": len(rows),
        "t_first_lock_s": round(t_first_lock, 3) if t_first_lock is not None else None,
        "t_ready_est_s": round(t_ready_est, 3) if t_ready_est is not None else None,
        "pre_aim_settle_s": pre_aim_settle_s,
        "pre_lock_mean_err_deg": round(mean_abs_err, 3) if mean_abs_err is not None else None,
    }


def _patch_basket_world_pose(world_path: Path, tx: float, ty: float, table_dz: float) -> None:
    text = world_path.read_text(encoding="utf-8")
    cup_z = 0.71 + float(table_dz)
    text = re.sub(
        r"(DEF CUP_DESK Desk\s*\{\s*translation\s+)([^\n]+)",
        rf"\g<1>0 {ty:.4f} {table_dz:.4f}",
        text,
        count=1,
    )
    text = re.sub(
        r"(DEF CUP Robot\s*\{\s*translation\s+)([^\n]+)",
        rf"\g<1>{tx:.4f} {ty:.4f} {cup_z:.4f}",
        text,
        count=1,
    )
    world_path.write_text(text, encoding="utf-8")


def run_dart_scenario(
    rt,
    *,
    name: str,
    target_x: float,
    target_y: float,
    target_z: float = 1.05,
    wind_mps: float = 0.0,
    target_spec: str = "BULL",
    rotating_dps: float = 0.0,
    max_sim_time_s: float = 20.0,
    port: int = 1380,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Tek bir turret_dart Webots kapali cevrim senaryosunu calistirir."""
    tmp_dir = Path(tempfile.gettempdir()) / "turret_webots_closed_loop"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    world_copy = rt.create_extern_world(
        orig_world=DART_WORLD,
        worlds_dir=PROJECT_ROOT / "webots" / "worlds",
        out_path=tmp_dir / f"dart_{name}_{port}.wbt",
        asset_folders=("turret_cad_v10", "tf_luna", "logitech_c270", "textures"),
        extern_controller="webots_turret_dart",
    )
    csv_path = tmp_dir / f"dart_{name}_{port}.csv"
    if csv_path.exists():
        csv_path.unlink()

    proc = None
    t0 = time.perf_counter()
    try:
        proc, extern_url = rt.launch_webots_extern(world_copy, port=port, robot_name="turret_fcs")
        env_overrides = {
            "DART_HEADLESS": "1",
            "DART_AUTO_FIRE": "1",
            "DART_MAX_SIM_TIME": f"{max_sim_time_s:.2f}",
            "DART_TARGET_X": f"{target_x:.3f}",
            "DART_TARGET_Y": f"{target_y:.3f}",
            "DART_TARGET_Z": f"{target_z:.3f}",
            "DART_WIND_MPS": f"{wind_mps:.2f}",
            "DART_TARGET": target_spec,
            "DART_ROTATING_SPEED_DPS": f"{rotating_dps:.2f}",
            "DART_TELEMETRY_CSV": str(csv_path),
        }
        if extra_env:
            env_overrides.update(extra_env)
        env = _build_controller_env(rt, extern_url, env_overrides)
        res = subprocess.run(
            [sys.executable, "-B", str(DART_CTRL)],
            cwd=str(DART_CTRL.parent),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
    finally:
        rt.cleanup_webots(None, proc)

    wall_s = time.perf_counter() - t0
    stdout = res.stdout or ""
    fires = [float(m.group(2)) for m in re.finditer(r"\[FIRE\] Dart #(\d+) released! Velocity: ([\d.]+) m/s", stdout)]
    impacts = []
    for m in re.finditer(
        r"\[IMPACT\] (\w+) \(\+(\d+) pts\) \[(TARGET HIT|OFF-TARGET)\] \| Target: (\w+) \| "
        r"dX: ([+-]?[\d.]+) cm \| dZ: ([+-]?[\d.]+) cm \| 2D Trim: pan=([+-]?[\d.]+) tilt=([+-]?[\d.]+) deg",
        stdout,
    ):
        dx_cm = float(m.group(5))
        dz_cm = float(m.group(6))
        impacts.append(
            {
                "ring": m.group(1),
                "score": int(m.group(2)),
                "target_hit": m.group(3) == "TARGET HIT",
                "dx_cm": dx_cm,
                "dz_cm": dz_cm,
                "radial_err_cm": round(float(np.hypot(dx_cm, dz_cm)), 2),
                "pan_trim_deg": float(m.group(7)),
                "tilt_trim_deg": float(m.group(8)),
            }
        )
    misses = len(re.findall(r"\[MISS\] Dart missed dartboard\.", stdout))
    phase_info = _analyze_telemetry_phases(csv_path)

    n_shots = len(impacts) + misses
    scores = [imp["score"] for imp in impacts] + [0] * misses
    radial_errs = [imp["radial_err_cm"] for imp in impacts]
    bull_count = sum(1 for imp in impacts if imp["ring"] in ("BULLSEYE", "OUTER_BULL"))
    target_hits = sum(1 for imp in impacts if imp["target_hit"])

    return {
        "name": name,
        "returncode": res.returncode,
        "wall_s": round(wall_s, 1),
        "target_x_m": target_x,
        "target_y_m": target_y,
        "target_z_m": target_z,
        "wind_mps": wind_mps,
        "target_spec": target_spec,
        "rotating_dps": rotating_dps,
        "fired_count": len(fires),
        "impact_count": len(impacts),
        "miss_count": misses,
        "mean_score": round(float(np.mean(scores)), 1) if scores else 0.0,
        "bullseye_pct": round(100.0 * bull_count / max(1, n_shots), 1) if n_shots else 0.0,
        "target_hit_pct": round(100.0 * target_hits / max(1, n_shots), 1) if n_shots else 0.0,
        "mean_radial_err_cm": round(float(np.mean(radial_errs)), 2) if radial_errs else None,
        "shot1_radial_err_cm": radial_errs[0] if radial_errs else None,
        "shots2_plus_radial_err_cm": round(float(np.mean(radial_errs[1:])), 2) if len(radial_errs) > 1 else None,
        "impacts": impacts,
        "phase_info": phase_info,
        "stderr_tail": (res.stderr or "").splitlines()[-5:],
    }


def run_basket_scenario(
    rt,
    *,
    name: str,
    target_x: float,
    target_y: float,
    table_dz: float = 0.0,
    max_sim_time_s: float = 7.5,
    port: int = 1385,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Tek bir turret_basket Webots kapali cevrim senaryosunu calistirir."""
    tmp_dir = Path(tempfile.gettempdir()) / "turret_webots_closed_loop"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    world_copy = rt.create_extern_world(
        orig_world=BASKET_WORLD,
        worlds_dir=PROJECT_ROOT / "webots" / "worlds",
        out_path=tmp_dir / f"basket_{name}_{port}.wbt",
        asset_folders=("turret_cad_v10", "tf_luna", "logitech_c270", "cup_mug"),
        extern_controller="webots_turret_basket",
    )
    _patch_basket_world_pose(world_copy, target_x, target_y, table_dz)
    csv_path = tmp_dir / f"basket_{name}_{port}.csv"
    if csv_path.exists():
        csv_path.unlink()

    proc = None
    t0 = time.perf_counter()
    try:
        proc, extern_url = rt.launch_webots_extern(world_copy, port=port, robot_name="turret_fcs")
        env_overrides = {
            "CUP_HEADLESS": "1",
            "CUP_AUTO_FIRE": "1",
            "CUP_MAX_SIM_TIME": f"{max_sim_time_s:.2f}",
            "CUP_TELEMETRY_CSV": str(csv_path),
        }
        if extra_env:
            env_overrides.update(extra_env)
        env = _build_controller_env(rt, extern_url, env_overrides)
        res = subprocess.run(
            [sys.executable, "-B", str(BASKET_CTRL)],
            cwd=str(BASKET_CTRL.parent),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
    finally:
        rt.cleanup_webots(None, proc)

    wall_s = time.perf_counter() - t0
    stdout = res.stdout or ""
    fire_m = re.search(
        r"\[FIRE\] Dart #(\d+) released! Launch Velocity: ([\d.]+) m/s, Actual Pitch: ([+-]?[\d.]+) deg",
        stdout,
    )
    goal_m = re.search(r"\[GOAL!\] BASKET SCORED! Dart settled inside cup \(radial off: ([\d.]+) cm\)", stdout)
    miss_m = re.search(r"\[MISS\] (.+)", stdout)
    phase_info = _analyze_telemetry_phases(csv_path)

    return {
        "name": name,
        "returncode": res.returncode,
        "wall_s": round(wall_s, 1),
        "target_x_m": target_x,
        "target_y_m": target_y,
        "table_dz_m": table_dz,
        "fired": fire_m is not None,
        "launch_speed_mps": float(fire_m.group(2)) if fire_m else None,
        "launch_pitch_deg": float(fire_m.group(3)) if fire_m else None,
        "scored": goal_m is not None,
        "radial_off_cm": float(goal_m.group(1)) if goal_m else None,
        "miss_reason": miss_m.group(1) if miss_m else None,
        "phase_info": phase_info,
        "stderr_tail": (res.stderr or "").splitlines()[-5:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Webots kapali cevrim Dart & Basket dogrulama paketi")
    parser.add_argument("--dart-only", action="store_true")
    parser.add_argument("--basket-only", action="store_true")
    parser.add_argument("--port-base", type=int, default=1380)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rt = _load_runtime()
    results: dict[str, Any] = {"dart": [], "basket": []}

    if not args.basket_only:
        dart_scenarios = [
            {"name": "dart_windless_165cm", "target_x": 0.0, "target_y": 1.65, "target_z": 1.05, "wind_mps": 0.0, "target_spec": "BULL", "rotating_dps": 0.0, "max_sim_time_s": 15.0},
            {"name": "dart_wind_pos20_200cm", "target_x": 0.10, "target_y": 2.00, "target_z": 1.12, "wind_mps": 2.0, "target_spec": "BULL", "rotating_dps": 0.0, "max_sim_time_s": 21.0},
            {"name": "dart_wind_neg25_180cm", "target_x": -0.08, "target_y": 1.80, "target_z": 0.98, "wind_mps": -2.5, "target_spec": "BULL", "rotating_dps": 0.0, "max_sim_time_s": 21.0},
            {"name": "dart_rotating_t20_165cm", "target_x": 0.0, "target_y": 1.65, "target_z": 1.05, "wind_mps": 0.0, "target_spec": "T20", "rotating_dps": 45.0, "max_sim_time_s": 13.0},
        ]
        print("=" * 106)
        print("WEBOTS KAPALI CEVRIM DOGRULAMASI: TURRET DART (PRE_AIM -> READY -> ARM -> RL FIRE)")
        print("=" * 106)
        for idx, sc in enumerate(dart_scenarios):
            res = run_dart_scenario(rt, port=args.port_base + idx, **sc)
            results["dart"].append(res)
            pi = res["phase_info"]
            print(
                f"{res['name']:<24} | wind={res['wind_mps']:+.1f} | rot={res['rotating_dps']:>4.1f} | "
                f"shots={res['impact_count']}/{res['fired_count']} (miss={res['miss_count']}) | "
                f"score={res['mean_score']:>4.1f} | rad={res['mean_radial_err_cm']} cm "
                f"(s1={res['shot1_radial_err_cm']}, s2+={res['shots2_plus_radial_err_cm']}) | "
                f"lock={pi.get('t_first_lock_s')}s pre_aim={pi.get('pre_aim_settle_s')}s | {res['wall_s']}s"
            )

    if not args.dart_only:
        basket_scenarios = [
            {"name": "cup_120cm_dz_neg10", "target_x": -0.08, "target_y": 1.20, "table_dz": -0.10},
            {"name": "cup_155cm_dz_000", "target_x": 0.00, "target_y": 1.55, "table_dz": 0.00},
            {"name": "cup_200cm_dz_pos10", "target_x": 0.12, "target_y": 2.00, "table_dz": 0.10},
            {"name": "cup_240cm_dz_neg15", "target_x": -0.10, "target_y": 2.40, "table_dz": -0.15},
            {"name": "cup_260cm_dz_000", "target_x": 0.06, "target_y": 2.60, "table_dz": 0.00},
        ]
        print("\n" + "=" * 106)
        print("WEBOTS KAPALI CEVRIM DOGRULAMASI: TURRET BASKET (PRE_AIM -> READY -> ARM -> FIRING)")
        print("=" * 106)
        for idx, sc in enumerate(basket_scenarios):
            res = run_basket_scenario(rt, port=args.port_base + 10 + idx, **sc)
            results["basket"].append(res)
            pi = res["phase_info"]
            status = "BASKET" if res["scored"] else ("MISS" if res["fired"] else "NO_FIRE")
            print(
                f"{res['name']:<24} | Y={res['target_y_m']:.2f}m dZ={res['table_dz_m']:+.2f}m | "
                f"{status:<6} | off={res['radial_off_cm']} cm | "
                f"v0={res['launch_speed_mps']} m/s @ {res['launch_pitch_deg']} deg | "
                f"lock={pi.get('t_first_lock_s')}s pre_aim={pi.get('pre_aim_settle_s')}s | {res['wall_s']}s"
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
