"""
================================================================================
DART CHALLENGE: STATIK DART TAHTASI ICIN OPTUNA TPE HASSAS TAKIP ON TARAMASI
================================================================================
38 cm Hsport cirt cirtli dart tahtasi icin 9 kanonik senaryoda:
- 3 Farkli Mesafe: 1.0m (Yakin), 2.0m (Nominal), 3.0m (Uzak)
- 3 Farkli Aci/Konum: Sol (X = -0.35m), Merkez (X = 0.0m), Sag (X = +0.35m)

1. Model (RLTracker / PPO) 8D sarmalayici katsayilarini Optuna TPE ile tarar ve
izole presweep JSON dosyasina kaydeder; uretim `dart_tracker_params.json`
yalnizca `--apply` bayragi verilirse guncellenir.
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import optuna

try:
    from turret_core.models import DEFAULT_TRACKER_POLICY_PATH
except ModuleNotFoundError:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from turret_core.models import DEFAULT_TRACKER_POLICY_PATH
from turret_core.optuna_utils import recommended_startup_trials
from turret_core.static_tracker_scoring import (
    STATIC_TRACKER_SCENARIO_DURATION_S,
    score_static_tracker_arrays,
)
from turret_dart.config import CONFIG as DART_CONFIG
from turret_dart.rl_tracker import RLTracker
from turret_fcs.config import CONFIG as FCS_CONFIG

optuna.logging.set_verbosity(optuna.logging.WARNING)


class StaticDartboardSimulator:
    """MG996R motor dinamigi, disli boslugu ve C270 kamera optigini iceren statik simulator."""

    def __init__(self):
        self.cam_w = DART_CONFIG.camera.width
        self.cam_h = DART_CONFIG.camera.height
        self.cx0 = self.cam_w / 2.0
        self.cy0 = self.cam_h / 2.0
        self.fx = DART_CONFIG.camera.fx
        self.fy = DART_CONFIG.camera.fy

        self.tau = float(FCS_CONFIG.mount.servo_tau)
        self.backlash_deg = float(FCS_CONFIG.actuator.backlash_deg)
        self.servo_deadband = float(FCS_CONFIG.actuator.servo_deadband_deg)
        self.turret_z = 0.9817
        self.board_z = 1.050

    def _apply_backlash(self, target_angle: float, last_output: float) -> float:
        delta = float(target_angle) - float(last_output)
        half_bl = 0.5 * self.backlash_deg
        if delta > half_bl:
            return float(target_angle) - half_bl
        if delta < -half_bl:
            return float(target_angle) + half_bl
        return float(last_output)

    def run_scenario(
        self,
        board_x: float,
        board_y: float,
        tracker: RLTracker,
        sim_duration_s: float = STATIC_TRACKER_SCENARIO_DURATION_S,
        dt: float = 0.032,
        weight: float = 1.0,
    ) -> tuple[float, dict]:
        """Belirtilen tahta konumunda (X, Y) taretin kapali cevrim bullseye takibini kosturur."""
        tracker.reset()

        cmd_pan_deg = 0.0
        cmd_tilt_deg = 0.0
        lag_pan_deg = 0.0
        lag_tilt_deg = 0.0
        act_pan_deg = 0.0
        act_tilt_deg = 0.0
        backlash_pan = 0.0
        backlash_tilt = 0.0
        lock_thr = int(DART_CONFIG.board.lock_threshold_frames)
        lock_counter = 0

        delay_frames = 3
        history = []
        time_steps = int(sim_duration_s / dt)
        det_t, det_ep, det_et, det_lk, det_cp, det_ct = [], [], [], [], [], []

        for step in range(time_steps):
            t = step * dt
            target_pan_deg = math.degrees(math.atan2(board_x, board_y))
            target_tilt_deg = math.degrees(math.atan2(self.board_z - self.turret_z, board_y))

            err_pan = target_pan_deg - act_pan_deg
            err_tilt = target_tilt_deg - act_tilt_deg

            px = self.cx0 + math.tan(math.radians(err_pan)) * self.fx
            py = self.cy0 - math.tan(math.radians(err_tilt)) * self.fy

            history.append((px, py, board_y, err_pan, err_tilt))
            if len(history) > delay_frames:
                delayed_px, delayed_py, delayed_dist, del_ep, del_et = history[-(delay_frames + 1)]
            else:
                delayed_px, delayed_py, delayed_dist, del_ep, del_et = history[0]

            d_p, d_t, locked_cand = tracker.compute(
                cx=delayed_px,
                cy=delayed_py,
                center_x=self.cx0,
                center_y=self.cy0,
                screen_w=self.cam_w,
                screen_h=self.cam_h,
                distance_m=delayed_dist,
                dt=dt,
            )

            cmd_pan_deg = float(np.clip(cmd_pan_deg + d_p, -75.0, 75.0))
            cmd_tilt_deg = float(np.clip(cmd_tilt_deg + d_t, -25.0, 35.0))

            q_pan = round(cmd_pan_deg / self.servo_deadband) * self.servo_deadband
            q_tilt = round(cmd_tilt_deg / self.servo_deadband) * self.servo_deadband

            alpha_m = 1.0 - math.exp(-dt / max(1e-4, self.tau))
            lag_pan_deg += alpha_m * (q_pan - lag_pan_deg)
            lag_tilt_deg += alpha_m * (q_tilt - lag_tilt_deg)

            act_pan_deg = self._apply_backlash(lag_pan_deg, backlash_pan)
            backlash_pan = act_pan_deg
            act_tilt_deg = self._apply_backlash(lag_tilt_deg, backlash_tilt)
            backlash_tilt = act_tilt_deg

            if locked_cand:
                lock_counter = min(lock_thr, lock_counter + 1)
            else:
                lock_counter = max(0, lock_counter - 1)
            is_locked = lock_counter >= lock_thr

            det_t.append(t)
            det_ep.append(del_ep)
            det_et.append(del_et)
            det_lk.append(1 if is_locked else 0)
            det_cp.append(cmd_pan_deg)
            det_ct.append(cmd_tilt_deg)

        return score_static_tracker_arrays(
            sim_t=np.asarray(det_t, dtype=float),
            err_pan=np.asarray(det_ep, dtype=float),
            err_tilt=np.asarray(det_et, dtype=float),
            is_locked=np.asarray(det_lk, dtype=int),
            cmd_pan=np.asarray(det_cp, dtype=float),
            cmd_tilt=np.asarray(det_ct, dtype=float),
            weight=weight,
        )


TEST_SCENARIOS = [
    (-0.35, 1.0, "1m_Sol", 1.2),
    (0.00, 1.0, "1m_Merkez", 1.3),
    (+0.35, 1.0, "1m_Sag", 1.2),
    (-0.35, 2.0, "2m_Sol", 1.0),
    (0.00, 2.0, "2m_Merkez", 1.1),
    (+0.35, 2.0, "2m_Sag", 1.0),
    (-0.35, 3.0, "3m_Sol", 0.9),
    (0.00, 3.0, "3m_Merkez", 1.0),
    (+0.35, 3.0, "3m_Sag", 0.9),
]

DEFAULT_8D = {
    "deadband_pan_deg": 0.0656,
    "deadband_tilt_deg": 0.1440,
    "taper_pan_deg": 0.5169,
    "taper_tilt_deg": 2.5824,
    "in_flight_damping": 0.6752,
    "reversal_damping": 0.7168,
    "cmd_accel_pan_deg_s2": 192.8647,
    "cmd_accel_tilt_deg_s2": 158.4116,
}


def _load_active_baseline(space: dict[str, tuple[float, float]]) -> tuple[dict[str, float], dict[str, float]]:
    baseline_path = Path(__file__).resolve().parent / "models" / "dart_tracker_params.json"
    raw = {}
    if baseline_path.exists():
        try:
            raw = json.loads(baseline_path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
    base_8d = {}
    for k, (lo, hi) in space.items():
        base_8d[k] = float(np.clip(float(raw.get(k, DEFAULT_8D[k])), lo, hi))
    fixed = {
        "d_err_ema_alpha": float(raw.get("d_err_ema_alpha", FCS_CONFIG.rl.d_err_ema_alpha)),
        "aim_center_ratio": 0.50,
    }
    return base_8d, fixed


def _evaluate_params(params: dict[str, float], fixed: dict[str, float], policy_path: Path) -> float:
    params_full = dict(fixed)
    params_full.update(params)
    tracker = RLTracker(model_path=str(policy_path), params=params_full)
    sim = StaticDartboardSimulator()
    scenario_costs = []
    for board_x, board_y, _, weight in TEST_SCENARIOS:
        cost, _ = sim.run_scenario(board_x=board_x, board_y=board_y, tracker=tracker, weight=weight)
        scenario_costs.append(cost)
    return float(np.mean(scenario_costs) + 0.30 * np.max(scenario_costs))


def run_optimization(
    n_trials: int | None = None,
    out_path: Path | None = None,
    apply_prod: bool = False,
) -> dict:
    from analysis.optuna_registry import extract_top_k_distinct, get_study_spec, save_presweep_result

    spec = get_study_spec("dart_tracker")
    space = spec.search_space
    if n_trials is None:
        n_trials = spec.default_presweep_trials

    policy_path = DEFAULT_TRACKER_POLICY_PATH
    baseline_8d, fixed = _load_active_baseline(space)
    base_cost = _evaluate_params(baseline_8d, fixed, policy_path)

    print("=" * 70, flush=True)
    print("DART CHALLENGE: 38 CM TAHTA ICIN OPTUNA TPE TAKIP ON TARAMASI", flush=True)
    print(f"Toplam Deneme Sayisi: {n_trials} | 9 Kanonik Senaryo (1.0m, 2.0m, 3.0m)", flush=True)
    print(f"Baseline Cost: {base_cost:.4f}", flush=True)
    print("=" * 70, flush=True)

    def objective(trial: optuna.Trial) -> float:
        params = {k: trial.suggest_float(k, *space[k]) for k in space}
        return _evaluate_params(params, fixed, policy_path)

    n_startup = recommended_startup_trials(len(space), n_trials)
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=n_startup, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(baseline_8d)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    print("\n" + "=" * 70, flush=True)
    print(f"ON TARAMA TAMAMLANDI! (Trial #{study.best_trial.number})", flush=True)
    print(f"Robust Maliyet: {base_cost:.4f} -> {study.best_value:.4f}", flush=True)
    print("=" * 70, flush=True)
    for k, v in best_params.items():
        print(f"  {k:22s}: {v:.4f} (eski: {baseline_8d[k]:.4f})", flush=True)

    saved_path = save_presweep_result(
        "dart_tracker",
        n_trials=n_trials,
        best_trial_number=study.best_trial.number,
        baseline_cost=base_cost,
        best_cost=float(study.best_value),
        baseline_params=baseline_8d,
        best_params=best_params,
        top_k_params=extract_top_k_distinct(study, space, k=3),
        extra={"fixed_params": fixed},
        out_path=out_path,
    )
    print(f"\n[+] Presweep kaydedildi: {saved_path}", flush=True)

    if apply_prod:
        prod_path = Path(__file__).resolve().parent / "models" / "dart_tracker_params.json"
        prod_path.parent.mkdir(parents=True, exist_ok=True)
        prod_payload = dict(fixed)
        prod_payload.update(best_params)
        prod_path.write_text(json.dumps(prod_payload, indent=2), encoding="utf-8")
        print(f"[+] Uretim dosyasi guncellendi (--apply): {prod_path}", flush=True)

    print("=" * 70, flush=True)
    return {"best_trial": study.best_trial.number, "best_params": best_params, "out_path": str(saved_path)}


def main() -> None:
    from analysis.optuna_registry import get_study_spec

    spec = get_study_spec("dart_tracker")
    parser = argparse.ArgumentParser(description="Dart Bullseye Tracker Optuna TPE On Tarama")
    parser.add_argument("trials_pos", nargs="?", type=int, default=None, help="Deneme sayisi (konumsal)")
    parser.add_argument("--trials", type=int, default=spec.default_presweep_trials, help="Optuna deneme sayisi")
    parser.add_argument("--out", type=Path, default=None, help="Ozel presweep JSON cikti yolu")
    parser.add_argument("--apply", action="store_true", help="Uretim dart_tracker_params.json dosyasini guncelle")
    args = parser.parse_args()
    n_trials = args.trials_pos if args.trials_pos is not None else args.trials
    run_optimization(n_trials=n_trials, out_path=args.out, apply_prod=args.apply)


if __name__ == "__main__":
    main()
