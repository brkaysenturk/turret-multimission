"""
================================================================================
DART CHALLENGE: STATIK DART TAHTASI ICIN OPTUNA TPE HASSAS TAKIP OPTIMIZASYONU
================================================================================
38 cm Hsport cirt cirtli dart tahtasi icin 9 kanonik senaryoda:
- 3 Farkli Mesafe: 1.0m (Yakin), 2.0m (Nominal), 3.0m (Uzak)
- 3 Farkli Aci/Konum: Sol (X = -0.35m), Merkez (X = 0.0m), Sag (X = +0.35m)

1. Model (RLTracker / PPO) katsayilarini (deadband, taper, in_flight_damping,
reversal_damping) Optuna TPE ile optimize eder ve sonuclari
`turret_dart/rl/models/dart_tracker_params.json` dosyasina kaydeder.
================================================================================
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from turret_fcs.config import CONFIG as FCS_CONFIG
from turret_fcs.rl_controller import RLController
from turret_dart.config import CONFIG as DART_CONFIG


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
        tracker: RLController,
        sim_duration_s: float = 2.8,
        dt: float = 0.032,
    ) -> dict:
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

        delay_frames = 3
        history = []

        time_steps = int(sim_duration_s / dt)
        err_records = []
        err_pan_records = []
        err_tilt_records = []
        cmd_pan_history = []
        cmd_tilt_history = []

        time_to_lock = None
        LOCK_THRESHOLD_DEG = 0.70

        for step in range(time_steps):
            t = step * dt

            target_pan_deg = math.degrees(math.atan2(board_x, board_y))
            target_tilt_deg = math.degrees(math.atan2(self.board_z - self.turret_z, board_y))

            err_pan = target_pan_deg - act_pan_deg
            err_tilt = target_tilt_deg - act_tilt_deg

            px = self.cx0 + math.tan(math.radians(err_pan)) * self.fx
            py = self.cy0 - math.tan(math.radians(err_tilt)) * self.fy

            history.append((px, py, board_y))
            if len(history) > delay_frames:
                delayed_px, delayed_py, delayed_dist = history[-(delay_frames + 1)]
            else:
                delayed_px, delayed_py, delayed_dist = history[0]

            d_p, d_t = tracker.predict_angles(
                bx=delayed_px,
                by=delayed_py,
                center_x=self.cx0,
                center_y=self.cy0,
                screen_w=self.cam_w,
                screen_h=self.cam_h,
                vx=0.0,
                vy=0.0,
                dist_m=delayed_dist,
                dt=dt,
            )

            cmd_pan_deg = float(np.clip(cmd_pan_deg + d_p, -75.0, 75.0))
            cmd_tilt_deg = float(np.clip(cmd_tilt_deg + d_t, -25.0, 35.0))
            cmd_pan_history.append(cmd_pan_deg)
            cmd_tilt_history.append(cmd_tilt_deg)

            q_pan = round(cmd_pan_deg / self.servo_deadband) * self.servo_deadband
            q_tilt = round(cmd_tilt_deg / self.servo_deadband) * self.servo_deadband

            alpha_m = 1.0 - math.exp(-dt / max(1e-4, self.tau))
            lag_pan_deg += alpha_m * (q_pan - lag_pan_deg)
            lag_tilt_deg += alpha_m * (q_tilt - lag_tilt_deg)

            act_pan_deg = self._apply_backlash(lag_pan_deg, backlash_pan)
            backlash_pan = act_pan_deg
            act_tilt_deg = self._apply_backlash(lag_tilt_deg, backlash_tilt)
            backlash_tilt = act_tilt_deg

            tot_err = math.hypot(err_pan, err_tilt)
            err_records.append(tot_err)
            err_pan_records.append(err_pan)
            err_tilt_records.append(err_tilt)

            if tot_err < LOCK_THRESHOLD_DEG and time_to_lock is None:
                time_to_lock = t

        ss_steps = int(1.0 / dt)
        ss_errs = err_records[-ss_steps:]
        steady_state_rms = float(np.sqrt(np.mean(np.square(ss_errs))))

        pan_diffs = np.diff(cmd_pan_history[-ss_steps:])
        tilt_diffs = np.diff(cmd_tilt_history[-ss_steps:])
        pan_revs = np.sum((pan_diffs[:-1] * pan_diffs[1:]) < -1e-5)
        tilt_revs = np.sum((tilt_diffs[:-1] * tilt_diffs[1:]) < -1e-5)
        hunting_ratio = float((pan_revs + tilt_revs) / (2.0 * max(1, ss_steps)))

        settling = time_to_lock if time_to_lock is not None else sim_duration_s
        ep_arr = np.asarray(err_pan_records, dtype=float)
        et_arr = np.asarray(err_tilt_records, dtype=float)
        init_sp = float(np.sign(ep_arr[0])) if abs(ep_arr[0]) > 1.0 else 0.0
        init_st = float(np.sign(et_arr[0])) if abs(et_arr[0]) > 1.0 else 0.0
        over_p = float(np.max(np.maximum(0.0, -init_sp * ep_arr))) if init_sp != 0.0 else 0.0
        over_t = float(np.max(np.maximum(0.0, -init_st * et_arr))) if init_st != 0.0 else 0.0
        overshoot_deg = max(over_p, over_t)

        return {
            "settling_time_s": settling,
            "steady_state_rms_deg": steady_state_rms,
            "hunting_ratio": hunting_ratio,
            "final_err_deg": err_records[-1],
            "overshoot_deg": overshoot_deg,
        }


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


def objective(trial: optuna.Trial) -> float:
    """Optuna TPE amac fonksiyonu: 9 kanonik senaryoda sifir-overshoot agirlikli maliyeti minimize eder."""
    deadband_pan = trial.suggest_float("deadband_pan_deg", 0.06, 0.25)
    deadband_tilt = trial.suggest_float("deadband_tilt_deg", 0.06, 0.25)
    taper_pan = trial.suggest_float("taper_pan_deg", 1.20, 3.80)
    taper_tilt = trial.suggest_float("taper_tilt_deg", 0.80, 2.80)
    in_flight_damping = trial.suggest_float("in_flight_damping", 0.90, 1.75)
    reversal_damping = trial.suggest_float("reversal_damping", 0.25, 0.75)
    cmd_accel_pan = trial.suggest_float("cmd_accel_pan_deg_s2", 90.0, 240.0)
    cmd_accel_tilt = trial.suggest_float("cmd_accel_tilt_deg_s2", 70.0, 180.0)

    policy_path = ROOT / "turret_dart" / "rl" / "models" / "dart_tracker_policy.npz"
    controller = RLController(
        model_path=str(policy_path),
        deadband_pan_deg=deadband_pan,
        deadband_tilt_deg=deadband_tilt,
        taper_pan_deg=taper_pan,
        taper_tilt_deg=taper_tilt,
        in_flight_damping=in_flight_damping,
        reversal_damping=reversal_damping,
        cmd_accel_pan_deg_s2=cmd_accel_pan,
        cmd_accel_tilt_deg_s2=cmd_accel_tilt,
        soft_deadband_enabled=True,
    )

    sim = StaticDartboardSimulator()
    scenario_costs = []

    for board_x, board_y, _, weight in TEST_SCENARIOS:
        res = sim.run_scenario(
            board_x=board_x,
            board_y=board_y,
            tracker=controller,
        )
        cost = (
            0.35 * res["settling_time_s"]
            + 6.0 * res["steady_state_rms_deg"]
            + 25.0 * res["overshoot_deg"]
            + 40.0 * (res["overshoot_deg"] ** 2)
            + 20.0 * res["hunting_ratio"]
            + 4.0 * res["final_err_deg"]
        ) * weight
        scenario_costs.append(cost)

    mean_cost = float(np.mean(scenario_costs))
    worst_cost = float(np.max(scenario_costs))
    return mean_cost + 0.30 * worst_cost


def main(n_trials: int = 100):
    print("=" * 70)
    print("DART CHALLENGE: 38 CM TAHTA ICIN OPTUNA TPE TAKIP OPTIMIZASYONU")
    print(f"Toplam Deneme Sayisi: {n_trials} | 9 Kanonik Senaryo (1.0m, 2.0m, 3.0m)")
    print("=" * 70)

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    best_params["aim_center_ratio"] = 0.50

    print("\n" + "=" * 70)
    print("OPTIMIZASYON TAMAMLANDI!")
    print(f"En Iyi Robust Maliyet: {study.best_value:.4f}")
    print("=" * 70)
    print("BULUNAN EN IYI RL TAKIP KATSAYILARI:")
    for k, v in best_params.items():
        print(f"  {k:22s}: {v:.4f}")

    out_dir = Path(__file__).resolve().parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dart_tracker_params.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)

    print(f"\n[OK] En iyi parametreler kaydedildi: {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    main(trials)
