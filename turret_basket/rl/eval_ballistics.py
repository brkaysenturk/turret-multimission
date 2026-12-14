"""
================================================================================
BASKET CHALLENGE: 2. MODEL - ESKI RK4+REZIDUEL PPO VE SAF DIRECT PPO KIYASLAMASI
================================================================================
Bu betik; 500 rastgele (domain_randomization=True) ve 500 deterministik
(domain_randomization=False) atista:
  1. Eski Karesel RK4 + Reziduel PPO (migrasyon oncesi olculen referans)
  2. Cevrimdisi Saf RK4 Taban Cozucusu (solve_basket_baseline)
  3. Yeni Saf Direct PPO (cup_ballistic_policy.npz, calisma zamaninda sifir RK4)
modellerini ayni hedefler ve metriklerle (Basket %, Yatay Sapma cm,
Dudak/Masa Carpismasi %, Giris Hizi |vy| m/s, Cikarim Gecikmesi ms) karsilastirir.

KULLANIM:
  .\\venv\\Scripts\\python.exe turret_basket/rl/eval_ballistics.py
================================================================================
"""

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_basket.config import CONFIG  # noqa: E402
from turret_basket.rl.cup_env import simulate_cup_shot, solve_basket_baseline  # noqa: E402
from turret_basket.rl_ballistics import RLBallistics  # noqa: E402

RESIDUAL_TILT_SPAN_DEG: float = 2.0
RESIDUAL_SPEED_SPAN_MPS: float = 0.30


@dataclass(frozen=True)
class EvalMetrics:
    """500 atislik balistik degerlendirme ozet metrikleri."""

    label: str
    mode: str
    n_shots: int
    basket_rate_pct: float
    mean_miss_cm: float
    collision_rate_pct: float
    mean_entry_vy_mps: float
    mean_latency_ms: float


# Migrasyon oncesi mevcut cup_ballistic_policy.npz (policy_type="residual_ppo") uzerinden
# ayni 500-atis seed=42 protokoluyle dogrudan olculen kesin taban cizgisi.
LEGACY_RESIDUAL_PPO_SNAPSHOT: Dict[str, EvalMetrics] = {
    "DR": EvalMetrics(
        label="Legacy RK4+Residual PPO (Historical Snapshot)",
        mode="DR=True",
        n_shots=500,
        basket_rate_pct=92.00,
        mean_miss_cm=1.98,
        collision_rate_pct=4.40,
        mean_entry_vy_mps=2.64,
        mean_latency_ms=3.6304,
    ),
    "DET": EvalMetrics(
        label="Legacy RK4+Residual PPO (Historical Snapshot)",
        mode="DR=False",
        n_shots=500,
        basket_rate_pct=100.00,
        mean_miss_cm=0.49,
        collision_rate_pct=0.00,
        mean_entry_vy_mps=2.68,
        mean_latency_ms=4.5222,
    ),
}


def _evaluate_policy(
    label: str,
    predict_fn: Callable[[float, float], Tuple[float, float]],
    domain_randomization: bool,
    n_shots: int = 500,
    seed: int = 42,
) -> EvalMetrics:
    """Verilen (dist_m, delta_z_m) -> (tilt_deg, speed_mps) fonksiyonunu n_shots atista olcer."""
    rng = np.random.default_rng(seed)
    baskets = 0
    collisions = 0
    miss_cm_list = []
    entry_vy_list = []
    latency_ms_list = []

    for _ in range(n_shots):
        dist_m = float(rng.uniform(1.15, 2.85))
        height_offset_m = float(rng.uniform(-0.45, 0.45))
        cur_table_y = -0.3287 + height_offset_m
        cur_rim_y = -0.2222 + height_offset_m

        t0 = time.perf_counter()
        tilt_deg, speed_mps = predict_fn(dist_m, cur_rim_y)
        latency_ms_list.append((time.perf_counter() - t0) * 1000.0)

        v0 = float(speed_mps)
        k_drag = float(CONFIG.ballistics.drag_k)
        if domain_randomization:
            v0 += float(rng.normal(0.0, 0.035))
            k_drag *= float(np.clip(1.0 + rng.normal(0.0, 0.02), 0.92, 1.08))

        is_basket, horiz_miss_m, _, vy_rim, hit_table, hit_front_lip = simulate_cup_shot(
            dist_m=dist_m,
            v0=max(0.5, v0),
            theta_launch_rad=math.radians(float(tilt_deg)),
            table_rel_y=cur_table_y,
            rim_rel_y=cur_rim_y,
            k_drag=k_drag,
            dt=0.002,
        )

        baskets += int(is_basket)
        miss_cm_list.append(horiz_miss_m * 100.0)
        # Temiz agiz gecisi yapip kupa icine dusen atislar carpisma degildir
        collided = bool(hit_front_lip or (hit_table and not is_basket))
        collisions += int(collided)
        entry_vy_list.append(abs(float(vy_rim)))

    return EvalMetrics(
        label=label,
        mode="DR=True" if domain_randomization else "DR=False",
        n_shots=n_shots,
        basket_rate_pct=100.0 * baskets / float(n_shots),
        mean_miss_cm=float(np.mean(miss_cm_list)),
        collision_rate_pct=100.0 * collisions / float(n_shots),
        mean_entry_vy_mps=float(np.mean(entry_vy_list)),
        mean_latency_ms=float(np.mean(latency_ms_list)),
    )


def _make_legacy_residual_predictor(legacy_npz_path: Path) -> Callable[[float, float], Tuple[float, float]]:
    """Eski RK4 + Reziduel PPO (.npz) dosyasini karsilastirma icin yukler."""
    data = np.load(str(legacy_npz_path), allow_pickle=False)
    w1, b1 = data["w1"], data["b1"]
    w2, b2 = data["w2"], data["b2"]
    w3, b3 = data["w3"], data["b3"]
    span_t = float(data["res_tilt_span"]) if "res_tilt_span" in data else RESIDUAL_TILT_SPAN_DEG
    span_s = float(data["res_speed_span"]) if "res_speed_span" in data else RESIDUAL_SPEED_SPAN_MPS
    tilt_min = float(CONFIG.rl.tilt_offset_min_deg)
    tilt_max = float(CONFIG.rl.tilt_offset_max_deg)
    spd_min = float(CONFIG.rl.speed_min_mps)
    spd_max = float(CONFIG.rl.speed_max_mps)

    def _predict(dist_m: float, delta_z_m: float) -> Tuple[float, float]:
        norm_dist = np.clip((dist_m - 2.05) / 1.05, -1.0, 1.0)
        norm_h = np.clip((delta_z_m - (-0.25)) / 0.60, -1.0, 1.0)
        obs = np.array([norm_dist, norm_h], dtype=np.float32)
        h1 = np.tanh(np.dot(w1, obs) + b1)
        h2 = np.tanh(np.dot(w2, h1) + b2)
        act = np.clip(np.dot(w3, h2) + b3, -1.0, 1.0)
        base_t, base_s = solve_basket_baseline(dist_m=dist_m, delta_z_m=delta_z_m)
        t_deg = float(np.clip(base_t + float(act[0]) * span_t, tilt_min, tilt_max))
        s_mps = float(np.clip(base_s + float(act[1]) * span_s, spd_min, spd_max))
        return t_deg, s_mps

    return _predict


def run_comparison(
    n_shots: int = 500,
    seed: int = 42,
    legacy_npz: Optional[Path] = None,
    capture_legacy_only: bool = False,
) -> Dict[str, EvalMetrics]:
    """500 DR + 500 deterministik atista eski ve yeni balistik politikalarini kiyaslar."""
    results: Dict[str, EvalMetrics] = {}

    if capture_legacy_only:
        model_path = legacy_npz or (Path(__file__).resolve().parent / "models" / "cup_ballistic_policy.npz")
        leg_fn = _make_legacy_residual_predictor(model_path)
        results["legacy_dr"] = _evaluate_policy("Legacy RK4+Residual PPO", leg_fn, True, n_shots, seed)
        results["legacy_det"] = _evaluate_policy("Legacy RK4+Residual PPO", leg_fn, False, n_shots, seed)
        print_comparison_table(list(results.values()))
        return results

    if legacy_npz is not None and legacy_npz.exists():
        leg_fn = _make_legacy_residual_predictor(legacy_npz)
        results["legacy_dr"] = _evaluate_policy("Legacy RK4+Residual PPO", leg_fn, True, n_shots, seed)
        results["legacy_det"] = _evaluate_policy("Legacy RK4+Residual PPO", leg_fn, False, n_shots, seed)
    else:
        results["legacy_dr"] = LEGACY_RESIDUAL_PPO_SNAPSHOT["DR"]
        results["legacy_det"] = LEGACY_RESIDUAL_PPO_SNAPSHOT["DET"]

    results["rk4_dr"] = _evaluate_policy(
        "Offline RK4 Baseline Only",
        lambda d, dz: solve_basket_baseline(dist_m=d, delta_z_m=dz),
        True,
        n_shots,
        seed,
    )
    results["rk4_det"] = _evaluate_policy(
        "Offline RK4 Baseline Only",
        lambda d, dz: solve_basket_baseline(dist_m=d, delta_z_m=dz),
        False,
        n_shots,
        seed,
    )

    ballistics = RLBallistics()
    # Isinma cagirisi (NumPy cache / CPU frekans stabilizasyonu)
    ballistics.compute_launch_parameters(2.0, -0.2222)

    def _direct_fn(dist_m: float, delta_z_m: float) -> Tuple[float, float]:
        lp = ballistics.compute_launch_parameters(dist_m=dist_m, delta_z_m=delta_z_m)
        return float(lp.tilt_offset_deg), float(lp.speed_mps)

    results["direct_dr"] = _evaluate_policy(
        f"Pure Direct PPO ({ballistics.policy_type})", _direct_fn, True, n_shots, seed
    )
    results["direct_det"] = _evaluate_policy(
        f"Pure Direct PPO ({ballistics.policy_type})", _direct_fn, False, n_shots, seed
    )

    print_comparison_table(
        [
            results["legacy_dr"],
            results["rk4_dr"],
            results["direct_dr"],
            results["legacy_det"],
            results["rk4_det"],
            results["direct_det"],
        ]
    )
    return results


def print_comparison_table(rows):
    """Karsilastirma tablosunu duz metin olarak yazdirir."""
    print("=" * 102)
    print("BASKET POLICY 2: KAFA KAFAYA KARSILASTIRMA (500 DR + 500 DETERMINISTIK)")
    print("=" * 102)
    header = (
        f"{'Model':<30} | {'Mod':<8} | {'Basket %':>8} | {'Sapma cm':>8} | "
        f"{'Carpisma %':>10} | {'|vy| m/s':>8} | {'Gecikme ms':>10}"
    )
    print(header)
    print("-" * 102)
    for r in rows:
        print(
            f"{r.label:<30} | {r.mode:<8} | {r.basket_rate_pct:>7.2f}% | {r.mean_miss_cm:>8.2f} | "
            f"{r.collision_rate_pct:>9.2f}% | {r.mean_entry_vy_mps:>8.2f} | {r.mean_latency_ms:>10.4f}"
        )
    print("=" * 102)


def main():
    parser = argparse.ArgumentParser(description="Basket Policy 2 500-atis karsilastirma betigi")
    parser.add_argument("--shots", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--legacy-npz", type=Path, default=None)
    parser.add_argument("--capture-legacy-only", action="store_true")
    args = parser.parse_args()
    run_comparison(
        n_shots=args.shots,
        seed=args.seed,
        legacy_npz=args.legacy_npz,
        capture_legacy_only=args.capture_legacy_only,
    )


if __name__ == "__main__":
    main()
