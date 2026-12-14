"""
================================================================================
DART CHALLENGE: ESKI RK4+ILC VS SAF RL (500-EPISODE KARSILASTIRMA)
================================================================================
500 rastgele 4-atislik episode uzerinde (250 ruzgarsiz + 250 bilinmeyen yan
ruzgarli [-3.0, +3.0] m/s, tam fizik domain randomization ile):
  1. Eski Yontem: Cevrimdisi RK4 ikili arama + 2B analitik ILC
  2. Yeni Yontem: Calisma zamaninda sifir RK4 ve sifir ILC kullanan
     Saf RL NumPy MLP (dart_ballistic_policy.npz)

kafa kafaya karsilastirilir ve 1. atis bullseye %, 2-4. atis bullseye %,
ortalama puan, cm hata ve cikarim gecikmesi (ms) raporlanir.
================================================================================
"""

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from turret_dart.config import CONFIG
from turret_dart.rl.dart_env import BallisticDartEnv, solve_rk4_dart_trajectory
from turret_dart.rl_ballistics import RLBallistics


def _legacy_predict_crosswind_drift_m(wind_mps: float, dist_m: float, speed_mps: float) -> float:
    safe_dist = max(0.30, float(dist_m))
    safe_v = max(1.0, float(speed_mps))
    w = float(wind_mps)
    w_abs = abs(w)
    if w_abs < 1e-6:
        return 0.0
    v_avg = max(1.0, safe_v * math.exp(-0.5 * CONFIG.ballistics.drag_k * safe_dist))
    t_f = safe_dist / v_avg
    k_side = max(1e-4, float(CONFIG.ballistics.wind_side_drag_k))
    dx = w_abs * t_f - math.log1p(k_side * w_abs * t_f) / k_side
    return float(math.copysign(dx, w))


def _legacy_solve_rk4_launch(
    dist_m: float,
    delta_z_m: float,
    tilt_min: float = CONFIG.rl.tilt_offset_min_deg,
    tilt_max: float = CONFIG.rl.tilt_offset_max_deg,
    speed_min: float = CONFIG.rl.speed_min_mps,
    speed_max: float = CONFIG.rl.speed_max_mps,
    nominal_speed_mps: float = 10.0,
    dt_search: float = 0.002,
) -> Tuple[float, float]:
    eff_k_drag = float(CONFIG.ballistics.drag_k)
    eff_gravity = float(CONFIG.ballistics.gravity)
    nominal_v = float(np.clip(nominal_speed_mps, speed_min, speed_max))

    def eval_y(th_deg: float, v0: float) -> float:
        y, *_ = solve_rk4_dart_trajectory(
            dist_m=dist_m,
            v0=v0,
            theta_launch_rad=math.radians(th_deg),
            target_rel_y=delta_z_m,
            g=eff_gravity,
            k_drag=eff_k_drag,
            dt=dt_search,
        )
        return y

    th_low = float(tilt_min) + 0.5
    th_high = float(tilt_max) - 0.5
    if th_low > th_high:
        th_low, th_high = float(tilt_min), float(tilt_max)

    y_low = eval_y(th_low, nominal_v)
    y_high = eval_y(th_high, nominal_v)
    if y_low <= delta_z_m <= y_high:
        for _ in range(20):
            th_mid = 0.5 * (th_low + th_high)
            if eval_y(th_mid, nominal_v) < delta_z_m:
                th_low = th_mid
            else:
                th_high = th_mid
        return float(0.5 * (th_low + th_high)), nominal_v

    if delta_z_m > y_high:
        fixed_th = th_high
        v_low, v_high = nominal_v, float(speed_max)
    else:
        fixed_th = th_low
        v_low, v_high = float(speed_min), nominal_v

    for _ in range(20):
        v_mid = 0.5 * (v_low + v_high)
        if eval_y(fixed_th, v_mid) < delta_z_m:
            v_low = v_mid
        else:
            v_high = v_mid
    return float(fixed_th), float(0.5 * (v_low + v_high))


class LegacyRK4ILCBallistics:
    """Eski RK4 + 2B analitik ILC referans degerlendiricisi (yalnizca cevrimdisi kiyaslama)."""

    def __init__(self):
        self.tilt_min = float(CONFIG.rl.tilt_offset_min_deg)
        self.tilt_max = float(CONFIG.rl.tilt_offset_max_deg)
        self.speed_min = float(CONFIG.rl.speed_min_mps)
        self.speed_max = float(CONFIG.rl.speed_max_mps)
        self.effective_wind_mps = 0.0
        self.feedback_tilt_trim_deg = 0.0
        self.feedback_pan_trim_deg = 0.0
        self._cache_key: Optional[Tuple[int, int]] = None
        self._cache_base: Optional[Tuple[float, float]] = None

    def reset_feedback(self):
        self.effective_wind_mps = 0.0
        self.feedback_tilt_trim_deg = 0.0
        self.feedback_pan_trim_deg = 0.0

    def compute_pan_trim_deg(
        self,
        dist_m: float,
        speed_mps: float = CONFIG.ballistics.default_speed_mps,
        external_wind_mps: float = 0.0,
    ) -> float:
        safe_dist = max(0.50, float(dist_m))
        safe_v = max(1.0, float(speed_mps))
        total_wind = float(self.effective_wind_mps) + float(external_wind_mps)
        dx_wind = _legacy_predict_crosswind_drift_m(total_wind, safe_dist, safe_v)
        trim_deg = -math.degrees(math.atan2(dx_wind, safe_dist))
        return float(np.clip(trim_deg, -12.0, 12.0))

    def record_shot_feedback(
        self,
        vertical_err_m: float,
        dist_m: float,
        gain: float = 0.60,
        horizontal_err_m: float = 0.0,
        pan_gain: float = 0.75,
        speed_mps: Optional[float] = None,
        external_wind_mps: float = 0.0,
    ):
        safe_dist = max(0.50, float(dist_m))
        safe_v = max(1.0, float(CONFIG.ballistics.default_speed_mps if speed_mps is None else speed_mps))
        err_tilt_deg = math.degrees(math.atan2(float(vertical_err_m), safe_dist))
        self.feedback_tilt_trim_deg = float(
            np.clip(self.feedback_tilt_trim_deg - gain * err_tilt_deg, -6.0, 6.0)
        )
        if abs(float(horizontal_err_m)) > 1e-5:
            cur_total = float(self.effective_wind_mps) + float(external_wind_mps)
            target_dx = _legacy_predict_crosswind_drift_m(cur_total, safe_dist, safe_v) + float(pan_gain) * float(horizontal_err_m)
            w_lo, w_hi = -10.0, 10.0
            for _ in range(18):
                w_mid = 0.5 * (w_lo + w_hi)
                if _legacy_predict_crosswind_drift_m(w_mid, safe_dist, safe_v) < target_dx:
                    w_lo = w_mid
                else:
                    w_hi = w_mid
            new_total = 0.5 * (w_lo + w_hi)
            self.effective_wind_mps = float(np.clip(new_total - float(external_wind_mps), -10.0, 10.0))
            self.feedback_pan_trim_deg = self.compute_pan_trim_deg(
                safe_dist, safe_v, external_wind_mps=external_wind_mps
            )

    def compute_launch_parameters(self, dist_m: float, delta_z_m: float = 0.0) -> Tuple[float, float]:
        safe_dist = max(0.30, float(dist_m))
        safe_dz = float(delta_z_m)
        cache_key = (round(safe_dist * 1000.0), round(safe_dz * 1000.0))
        if cache_key == self._cache_key and self._cache_base is not None:
            base_tilt, base_speed = self._cache_base
        else:
            base_tilt, base_speed = _legacy_solve_rk4_launch(
                dist_m=safe_dist,
                delta_z_m=safe_dz,
                tilt_min=self.tilt_min,
                tilt_max=self.tilt_max,
                speed_min=self.speed_min,
                speed_max=self.speed_max,
            )
            self._cache_key = cache_key
            self._cache_base = (base_tilt, base_speed)

        target_tilt = float(np.clip(base_tilt + self.feedback_tilt_trim_deg, self.tilt_min, self.tilt_max))
        target_spd = float(np.clip(base_speed, self.speed_min, self.speed_max))
        return target_tilt, target_spd


def _params_to_action(tilt_deg: float, speed_mps: float, pan_trim_deg: float) -> np.ndarray:
    t_lo, t_hi = float(CONFIG.rl.tilt_offset_min_deg), float(CONFIG.rl.tilt_offset_max_deg)
    s_lo, s_hi = float(CONFIG.rl.speed_min_mps), float(CONFIG.rl.speed_max_mps)
    p_lo, p_hi = float(CONFIG.rl.pan_trim_min_deg), float(CONFIG.rl.pan_trim_max_deg)
    a0 = 2.0 * (tilt_deg - t_lo) / (t_hi - t_lo) - 1.0
    a1 = 2.0 * (speed_mps - s_lo) / (s_hi - s_lo) - 1.0
    a2 = 2.0 * (pan_trim_deg - p_lo) / (p_hi - p_lo) - 1.0
    return np.clip(np.array([a0, a1, a2], dtype=np.float32), -1.0, 1.0)


@dataclass
class EvalMetrics:
    label: str
    n_episodes: int
    shot1_bullseye_pct: float
    shots24_bullseye_pct: float
    overall_mean_score: float
    shot1_mean_err_cm: float
    shots24_mean_err_cm: float
    latency_ms: float


def _run_controller_eval(
    label: str,
    controller,
    is_legacy: bool,
    n_windless: int = 250,
    n_windy: int = 250,
    base_seed: int = 10000,
) -> Dict[str, EvalMetrics]:
    env = BallisticDartEnv(domain_randomization=True)
    buckets = {
        "windless": {"s1_bull": 0, "s24_bull": 0, "s1_err": [], "s24_err": [], "scores": [], "n_ep": 0},
        "windy": {"s1_bull": 0, "s24_bull": 0, "s1_err": [], "s24_err": [], "scores": [], "n_ep": 0},
        "all": {"s1_bull": 0, "s24_bull": 0, "s1_err": [], "s24_err": [], "scores": [], "n_ep": 0},
    }
    infer_times_s: List[float] = []

    total_eps = n_windless + n_windy
    for ep in range(total_eps):
        is_windless = ep < n_windless
        opts = {"wind_mps": 0.0} if is_windless else None
        obs, _ = env.reset(seed=base_seed + ep, options=opts)
        _ = obs
        controller.reset_feedback()
        dist_m = env.board_distance_m
        delta_z_m = env.board_height_offset_m

        done = False
        while not done:
            t0 = time.perf_counter()
            if is_legacy:
                tilt_deg, speed_mps = controller.compute_launch_parameters(dist_m, delta_z_m=delta_z_m)
                pan_trim_deg = controller.compute_pan_trim_deg(dist_m, speed_mps, external_wind_mps=0.0)
            else:
                lp = controller.compute_launch_parameters(dist_m, delta_z_m=delta_z_m)
                tilt_deg = lp.tilt_offset_deg
                speed_mps = lp.speed_mps
                pan_trim_deg = controller.compute_pan_trim_deg(dist_m, speed_mps, external_wind_mps=0.0)
            infer_times_s.append(time.perf_counter() - t0)

            action = _params_to_action(tilt_deg, speed_mps, pan_trim_deg)
            _, _, term, trunc, info = env.step(action)
            done = term or trunc

            controller.record_shot_feedback(
                vertical_err_m=info["meas_dz_m"],
                dist_m=dist_m,
                horizontal_err_m=info["meas_dx_m"],
                speed_mps=speed_mps,
                external_wind_mps=0.0,
            )

            keys = ("windless", "all") if is_windless else ("windy", "all")
            for k in keys:
                b = buckets[k]
                b["scores"].append(info["score"])
                if info["shot_idx"] == 0:
                    b["n_ep"] += 1
                    b["s1_err"].append(info["miss_dist_m"])
                    if info["bullseye"]:
                        b["s1_bull"] += 1
                else:
                    b["s24_err"].append(info["miss_dist_m"])
                    if info["bullseye"]:
                        b["s24_bull"] += 1

    mean_lat_ms = float(np.mean(infer_times_s) * 1000.0)
    out: Dict[str, EvalMetrics] = {}
    for k, b in buckets.items():
        n_ep = max(1, b["n_ep"])
        out[k] = EvalMetrics(
            label=label,
            n_episodes=n_ep,
            shot1_bullseye_pct=100.0 * b["s1_bull"] / n_ep,
            shots24_bullseye_pct=100.0 * b["s24_bull"] / max(1, n_ep * 3),
            overall_mean_score=float(np.mean(b["scores"])),
            shot1_mean_err_cm=float(np.mean(b["s1_err"]) * 100.0),
            shots24_mean_err_cm=float(np.mean(b["s24_err"]) * 100.0),
            latency_ms=mean_lat_ms,
        )
    return out


def run_comparison(n_windless: int = 250, n_windy: int = 250, base_seed: int = 10000):
    legacy = LegacyRK4ILCBallistics()
    pure_rl = RLBallistics()

    res_leg = _run_controller_eval("Legacy RK4+ILC", legacy, is_legacy=True, n_windless=n_windless, n_windy=n_windy, base_seed=base_seed)
    res_rl = _run_controller_eval("Pure RL (8-D PPO)", pure_rl, is_legacy=False, n_windless=n_windless, n_windy=n_windy, base_seed=base_seed)

    print("=" * 98)
    print("DART POLICY 2 KARSILASTIRMASI: ESKI RK4+ILC vs SAF RL (500 EPISODE = 2000 ATIS)")
    print("=" * 98)
    for split, title in [
        ("all", "TOPLAM (500 Episode: 250 Ruzgarsiz + 250 Ruzgarli)"),
        ("windless", "RUZGARSIZ ALT KUME (250 Episode, wind=0.0 m/s)"),
        ("windy", "RUZGARLI ALT KUME (250 Episode, wind in [-3.0, +3.0] m/s)"),
    ]:
        l_m = res_leg[split]
        r_m = res_rl[split]
        print(f"\n--- {title} ---")
        print(f"{'Metrik':<30} | {'Legacy RK4+ILC':>16} | {'Pure RL (.npz)':>16} | {'Fark (RL-Leg)':>16}")
        print("-" * 88)
        print(f"{'Shot 1 Bullseye (%)':<30} | {l_m.shot1_bullseye_pct:>15.2f}% | {r_m.shot1_bullseye_pct:>15.2f}% | {r_m.shot1_bullseye_pct - l_m.shot1_bullseye_pct:>+15.2f}%")
        print(f"{'Shots 2-4 Bullseye (%)':<30} | {l_m.shots24_bullseye_pct:>15.2f}% | {r_m.shots24_bullseye_pct:>15.2f}% | {r_m.shots24_bullseye_pct - l_m.shots24_bullseye_pct:>+15.2f}%")
        print(f"{'Overall Mean Score (pts)':<30} | {l_m.overall_mean_score:>16.2f} | {r_m.overall_mean_score:>16.2f} | {r_m.overall_mean_score - l_m.overall_mean_score:>+16.2f}")
        print(f"{'Mean Radial Err Shot 1 (cm)':<30} | {l_m.shot1_mean_err_cm:>16.2f} | {r_m.shot1_mean_err_cm:>16.2f} | {r_m.shot1_mean_err_cm - l_m.shot1_mean_err_cm:>+16.2f}")
        print(f"{'Mean Radial Err Shots 2-4 (cm)':<30} | {l_m.shots24_mean_err_cm:>16.2f} | {r_m.shots24_mean_err_cm:>16.2f} | {r_m.shots24_mean_err_cm - l_m.shots24_mean_err_cm:>+16.2f}")
        print(f"{'Inference Latency (ms/shot)':<30} | {l_m.latency_ms:>16.4f} | {r_m.latency_ms:>16.4f} | {r_m.latency_ms - l_m.latency_ms:>+16.4f}")
    print("=" * 98)
    return res_leg, res_rl


if __name__ == "__main__":
    run_comparison()
