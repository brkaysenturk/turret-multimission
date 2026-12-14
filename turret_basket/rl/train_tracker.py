"""
================================================================================
BASKET CHALLENGE: 1. MODEL - 21-D 0-WRAPPER KUPA TAKIPCISI EGITIMI (CAPSPPO)
================================================================================
`CupTrackerEnv` (21-D ham gozlem + 9-D Privileged Critic, statik kupa
kilitleme odulu) uzerinde:
  1. Asama (Warm-Start BC): Coklu mesafe/aci/backlash senaryolarinda simetrik
     aktor + kritik baslangic kalibrasyonu,
  2. Asama (CAPSPPO RL): `SymmetricTurretPolicy` (`hidden_dim=96`,
     `vf_hidden_dim=256`, `actor_obs_dim=21`) uzerinde uzamsal + zamansal
     puruzsuzluk (L_S, L_T) ile 0-wrapper ince ayar
yaparak `cup_tracker_policy.zip` + `cup_tracker_policy.npz`
(`arch="equivariant_film_v1"`) olarak disa aktarir.

KULLANIM:
  .\\venv\\Scripts\\python.exe turret_basket/rl/train_tracker.py --timesteps 240000
================================================================================
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_basket.rl.cup_tracker_env import CupTrackerEnv  # noqa: E402
from turret_basket.rl.optimize_cup_tracker import StaticCupSimulator  # noqa: E402
from turret_basket.rl_tracker import RLTracker as CupTracker  # noqa: E402
from turret_core.models import DEFAULT_TRACKER_POLICY_PATH  # noqa: E402
from turret_core.static_tracker_scoring import (  # noqa: E402
    STATIC_TRACKER_SCENARIO_DURATION_S,
    score_static_tracker_arrays,
)
from turret_fcs.rl.symmetric_policy import (  # noqa: E402
    CAPSPPO,
    SymmetricTurretPolicy,
    extract_equivariant_weights,
)
from turret_fcs.rl_controller import (  # noqa: E402
    _NumpyPolicy,
    make_axis_symmetry_masks,
)

LEGACY_PARAMS_PATH = Path(__file__).resolve().parent / "models" / "cup_tracker_params.json"

SIX_DIST_SCENARIOS: list[tuple[float, float, float, float]] = [
    (-0.16, 1.00, STATIC_TRACKER_SCENARIO_DURATION_S, 1.3),
    (+0.20, 1.40, STATIC_TRACKER_SCENARIO_DURATION_S, 1.1),
    (-0.18, 1.80, STATIC_TRACKER_SCENARIO_DURATION_S, 1.2),
    (+0.22, 2.20, STATIC_TRACKER_SCENARIO_DURATION_S, 1.0),
    (-0.14, 2.60, STATIC_TRACKER_SCENARIO_DURATION_S, 1.2),
    (+0.18, 3.00, STATIC_TRACKER_SCENARIO_DURATION_S, 1.1),
]

# Egitim/checkpoint secimi icin held-out test senaryolarindan ayrik validasyon kumesi
VAL_DIST_SCENARIOS: list[tuple[float, float, float, float]] = [
    (+0.14, 1.15, STATIC_TRACKER_SCENARIO_DURATION_S, 1.2),
    (-0.19, 1.55, STATIC_TRACKER_SCENARIO_DURATION_S, 1.1),
    (+0.17, 1.95, STATIC_TRACKER_SCENARIO_DURATION_S, 1.2),
    (-0.21, 2.35, STATIC_TRACKER_SCENARIO_DURATION_S, 1.0),
    (+0.15, 2.75, STATIC_TRACKER_SCENARIO_DURATION_S, 1.1),
    (-0.16, 2.95, STATIC_TRACKER_SCENARIO_DURATION_S, 1.1),
]


def make_cosine_lr(base_lr: float, floor_lr: float = 5e-6):
    """Kosinus ogrenme orani programi olusturur."""
    base = float(base_lr)
    floor = min(float(floor_lr), base)

    def _sched(progress_remaining: float) -> float:
        p = max(0.0, min(1.0, float(progress_remaining)))
        return floor + 0.5 * (base - floor) * (1.0 + math.cos(math.pi * (1.0 - p)))

    return _sched


def _collect_warmstart_rollouts(n_episodes: int = 400, seed: int = 101) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CupTrackerEnv icinde 6-mesafe ogretmen politikasindan BC veri seti toplar."""
    import json

    teacher_params: dict[str, float] = {}
    if LEGACY_PARAMS_PATH.exists():
        teacher_params = dict(json.loads(LEGACY_PARAMS_PATH.read_text(encoding="utf-8")))
    teacher_params["in_flight_damping"] = max(1.18, float(teacher_params.get("in_flight_damping", 1.08)))
    teacher_params["deadband_pan_deg"] = 0.085
    teacher_params["deadband_tilt_deg"] = 0.085
    teacher = CupTracker(
        model_path=str(DEFAULT_TRACKER_POLICY_PATH),
        params=teacher_params,
        zero_wrapper=False,
    )
    env = CupTrackerEnv(enable_randomization=True, max_steps=135)
    obs_buf: list[np.ndarray] = []
    act_buf: list[np.ndarray] = []
    ret_buf: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        teacher.reset()
        ep_obs: list[np.ndarray] = []
        ep_act: list[np.ndarray] = []
        ep_rew: list[float] = []

        max_p = float(env.max_step_pan_deg)
        max_t = float(env.max_step_tilt_deg)

        done = False
        while not done:
            err_x = float(obs[0])
            err_y = float(obs[1])
            dist_norm = float(obs[12])
            dist_m = env.dist_min_m + 0.5 * (dist_norm + 1.0) * (env.dist_max_m - env.dist_min_m)
            cx = env.center_x + err_x * (env.screen_w / 2.0)
            cy = env.center_y + err_y * (env.screen_h / 2.0)

            d_pan, d_tilt, _ = teacher.compute(
                cx=cx,
                cy=cy,
                center_x=env.center_x,
                center_y=env.center_y,
                screen_w=env.screen_w,
                screen_h=env.screen_h,
                distance_m=dist_m,
                dt=env.dt,
            )
            act_norm = np.clip(
                np.array([d_pan / max(1e-6, max_p), d_tilt / max(1e-6, max_t)], dtype=np.float32),
                -1.0,
                1.0,
            )
            ep_obs.append(obs.copy())
            ep_act.append(act_norm)
            obs, rew, term, trunc, _ = env.step(act_norm)
            ep_rew.append(float(rew))
            done = bool(term or trunc)

        g = 0.0
        ep_ret = [0.0] * len(ep_rew)
        for i in range(len(ep_rew) - 1, -1, -1):
            g = ep_rew[i] + 0.99 * g
            ep_ret[i] = g

        obs_buf.extend(ep_obs)
        act_buf.extend(ep_act)
        ret_buf.extend(ep_ret)

    env.close()
    return (
        np.asarray(obs_buf, dtype=np.float32),
        np.asarray(act_buf, dtype=np.float32),
        np.asarray(ret_buf, dtype=np.float32),
    )


def _warmstart_policy_bc(
    model: CAPSPPO,
    obs_data: np.ndarray,
    act_data: np.ndarray,
    ret_data: np.ndarray,
    actor_epochs: int = 220,
    critic_epochs: int = 100,
    batch_size: int = 512,
) -> tuple[float, float]:
    """SymmetricTurretPolicy aktor ve kritik aglarini BC ile ilklendirir."""
    policy = model.policy
    ext = policy.mlp_extractor
    head = policy.action_net
    vf_head = policy.value_net

    x_all = torch.from_numpy(obs_data)
    y_act_all = torch.from_numpy(act_data)
    y_ret_all = torch.from_numpy(ret_data).unsqueeze(-1)
    n_samples = len(x_all)

    actor_params = (
        list(ext.pan_branch.parameters())
        + list(ext.tilt_branch.parameters())
        + list(head.parameters())
    )
    act_opt = torch.optim.Adam(actor_params, lr=3e-3)
    act_sched = torch.optim.lr_scheduler.CosineAnnealingLR(act_opt, T_max=actor_epochs, eta_min=3e-5)
    huber = nn.SmoothL1Loss(beta=0.015)
    mse = nn.MSELoss()

    policy.set_training_mode(True)
    actor_loss = 0.0
    for _ in range(actor_epochs):
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        batches = 0
        for s in range(0, n_samples, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_all[idx]
            yb = y_act_all[idx]
            act_opt.zero_grad()
            latent = ext.forward_actor(xb)
            pred = head(latent)
            loss = huber(pred, yb) + 0.25 * mse(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            act_opt.step()
            ep_loss += float(loss.item())
            batches += 1
        act_sched.step()
        actor_loss = ep_loss / max(1, batches)

    critic_params = list(ext.value_net.parameters()) + list(vf_head.parameters())
    vf_opt = torch.optim.Adam(critic_params, lr=3e-3)
    vf_sched = torch.optim.lr_scheduler.CosineAnnealingLR(vf_opt, T_max=critic_epochs, eta_min=3e-5)

    critic_loss = 0.0
    for _ in range(critic_epochs):
        perm = torch.randperm(n_samples)
        ep_v = 0.0
        batches = 0
        for s in range(0, n_samples, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_all[idx]
            yb = y_ret_all[idx]
            vf_opt.zero_grad()
            v_pred = vf_head(ext.forward_critic(xb))
            loss_v = mse(v_pred, yb)
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
            vf_opt.step()
            ep_v += float(loss_v.item())
            batches += 1
        vf_sched.step()
        critic_loss = ep_v / max(1, batches)

    policy.set_training_mode(False)
    return actor_loss, critic_loss


def _run_offline_6dist_suite(
    tracker: CupTracker,
    alpha_det: float = 1.0,
    quant_px: bool = False,
) -> tuple[float, list[dict[str, Any]]]:
    """6-mesafe kupa simulatorunu ham veya Webots EMA dedektor moduyla kosturur."""
    sim = StaticCupSimulator()
    mouth_z = sim.cup_base_z + sim.cup_height * 0.95
    w_costs: list[float] = []
    metrics_list: list[dict[str, Any]] = []
    for cup_x, cup_y, dur_s, weight in VAL_DIST_SCENARIOS:
        if alpha_det >= 0.999 and not quant_px:
            w_cost, m = sim.run_scenario(
                cup_x=cup_x,
                cup_y=cup_y,
                tracker=tracker,
                aim_mouth_ratio=0.10,
                sim_duration_s=dur_s,
                dt=0.032,
                weight=weight,
            )
        else:
            tracker.reset()
            cp = ct = lp = lt = ap = at = bp = bt = 0.0
            lc = 0
            hist: list[tuple[float, float, float, float, float]] = []
            sm: tuple[float, float] | None = None
            det_t, det_ep, det_et, det_lk, det_cp, det_ct = [], [], [], [], [], []
            for k in range(int(dur_s / 0.032)):
                tp = math.degrees(math.atan2(cup_x, cup_y))
                tt = math.degrees(math.atan2(mouth_z - sim.turret_z, cup_y))
                ep, et = tp - ap, tt - at
                px = sim.cx0 + math.tan(math.radians(ep)) * sim.fx
                py = sim.cy0 - math.tan(math.radians(et)) * sim.fy
                if sm is None:
                    sm = (px, py)
                else:
                    sm = (alpha_det * px + (1.0 - alpha_det) * sm[0], alpha_det * py + (1.0 - alpha_det) * sm[1])
                px_q, py_q = (float(round(sm[0])), float(round(sm[1]))) if quant_px else sm
                hist.append((px_q, py_q, cup_y, ep, et))
                dpx, dpy, ddist, dep, det = hist[-4] if len(hist) > 3 else hist[0]
                dp, dt_s, lcand = tracker.compute(dpx, dpy, sim.cx0, sim.cy0, sim.cam_w, sim.cam_h, ddist, 0.032)
                cp = float(np.clip(cp + dp, -75.0, 75.0))
                ct = float(np.clip(ct + dt_s, -25.0, 25.0))
                qp = round(cp / sim.servo_deadband) * sim.servo_deadband
                qt = round(ct / sim.servo_deadband) * sim.servo_deadband
                a = 1.0 - math.exp(-0.032 / sim.tau)
                lp += a * (qp - lp)
                lt += a * (qt - lt)
                ap = sim._apply_backlash(lp, bp)
                bp = ap
                at = sim._apply_backlash(lt, bt)
                bt = at
                lc = min(15, lc + 1) if lcand else max(0, lc - 1)
                det_t.append(k * 0.032)
                det_ep.append(dep)
                det_et.append(det)
                det_lk.append(1 if lc >= 15 else 0)
                det_cp.append(cp)
                det_ct.append(ct)
            w_cost, m = score_static_tracker_arrays(
                sim_t=np.asarray(det_t, dtype=float),
                err_pan=np.asarray(det_ep, dtype=float),
                err_tilt=np.asarray(det_et, dtype=float),
                is_locked=np.asarray(det_lk, dtype=int),
                cmd_pan=np.asarray(det_cp, dtype=float),
                cmd_tilt=np.asarray(det_ct, dtype=float),
                weight=weight,
            )
        w_costs.append(w_cost)
        metrics_list.append(m)
    rob = float(np.mean(w_costs) + 0.30 * np.max(w_costs))
    return rob, metrics_list


def evaluate_policy_offline_6dist(policy: SymmetricTurretPolicy) -> tuple[float, dict[str, float]]:
    """Verilen politikayi Python 6-mesafe 0-wrapper kupa simulatorunde (ham + EMA=0.80) puanlar."""
    weights = extract_equivariant_weights(policy)
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_npz = Path(tmp_d) / "cand_cup.npz"
        np.savez_compressed(tmp_npz, **weights)
        tracker = CupTracker(model_path=str(tmp_npz), zero_wrapper=True)
        rob_raw, m_raw = _run_offline_6dist_suite(tracker, alpha_det=1.0, quant_px=False)
        rob_ema, m_ema = _run_offline_6dist_suite(tracker, alpha_det=0.80, quant_px=True)

    robust_cost = 0.40 * rob_raw + 0.60 * rob_ema
    all_m = m_raw + m_ema
    summary = {
        "robust_cost": round(robust_cost, 3),
        "mean_rms": round(float(np.mean([m["tail_rms"] for m in all_m])), 3),
        "mean_lock": round(float(np.mean([m["tail_lock_pct"] for m in all_m])), 1),
        "mean_over": round(float(np.mean([m["overshoot_deg"] for m in all_m])), 3),
        "mean_flip": round(float(np.mean([m["flip_rate"] for m in all_m])), 2),
        "mean_settle": round(float(np.mean([m["settling_time"] for m in all_m])), 3),
        "mean_jerk": round(float(np.mean([m["cmd_jerk"] for m in all_m])), 4),
    }
    return robust_cost, summary


class _BestCupTrackerCallback(BaseCallback):
    """Egitim boyunca 6-mesafe 0-wrapper cevrimdisi maliyetini izler ve en iyi agirliklari saklar."""

    def __init__(self, eval_freq: int = 16_384, verbose: int = 1):
        super().__init__(verbose=verbose)
        self.eval_freq = int(eval_freq)
        self.best_cost = float("inf")
        self.best_state_dict: dict[str, torch.Tensor] | None = None
        self.best_summary: dict[str, float] = {}
        self._last_eval_step = 0

    def _on_training_start(self) -> None:
        cost, summary = evaluate_policy_offline_6dist(self.model.policy)
        self.best_cost = cost
        self.best_summary = dict(summary)
        self.best_state_dict = {
            k: v.detach().cpu().clone()
            for k, v in self.model.policy.state_dict().items()
        }
        if self.verbose >= 1:
            print(
                f"  [Eval @ 0 (BC)] cost={cost:.3f} | rms={summary['mean_rms']:.3f} | "
                f"lock={summary['mean_lock']:.1f}% | over={summary['mean_over']:.3f} | "
                f"flip={summary['mean_flip']:.2f}% | settle={summary['mean_settle']:.3f}s",
                flush=True,
            )

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_eval_step) >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            cost, summary = evaluate_policy_offline_6dist(self.model.policy)
            if cost < self.best_cost:
                self.best_cost = cost
                self.best_summary = dict(summary)
                self.best_state_dict = {
                    k: v.detach().cpu().clone()
                    for k, v in self.model.policy.state_dict().items()
                }
            if self.verbose >= 1:
                print(
                    f"  [Eval @ {self.num_timesteps:,}] cost={cost:.3f} (best={self.best_cost:.3f}) | "
                    f"rms={summary['mean_rms']:.3f} | lock={summary['mean_lock']:.1f}% | "
                    f"over={summary['mean_over']:.3f} | flip={summary['mean_flip']:.2f}% | "
                    f"settle={summary['mean_settle']:.3f}s",
                    flush=True,
                )
        return True


def verify_exported_cup_policy(model: CAPSPPO, npz_path: Path) -> dict[str, float]:
    """SB3 <-> NumPy uyumu, privileged critic izolasyonu ve Klein-4 simetrisini dogrular."""
    np_pol = _NumpyPolicy(npz_path, target_obs_dim=21)
    rng = np.random.RandomState(7)
    obs_30 = rng.uniform(-1.0, 1.0, size=(32, 30)).astype(np.float32)

    expected, _ = model.predict(obs_30, deterministic=True)
    got = np.stack([np_pol.predict(row[:21], deterministic=True)[0] for row in obs_30], axis=0)
    max_parity_err = float(np.max(np.abs(got - np.clip(expected, -1.0, 1.0))))
    if max_parity_err > 1e-4:
        raise RuntimeError(f"SB3 <-> NumPy uyumsuzlugu: {max_parity_err:.3e}")

    obs_perm = obs_30.copy()
    obs_perm[:, 21:] = rng.uniform(-2.0, 2.0, size=(32, 9)).astype(np.float32)
    expected_perm, _ = model.predict(obs_perm, deterministic=True)
    priv_leak = float(np.max(np.abs(expected - expected_perm)))
    if priv_leak > 1e-6:
        raise RuntimeError(f"Privileged critic actor sizintisi: {priv_leak:.3e}")

    m_p, m_t, m_pt = make_axis_symmetry_masks(21)
    sym_errs = []
    for row in obs_30[:, :21]:
        a00, _ = np_pol.predict(row, deterministic=True)
        a10, _ = np_pol.predict(row * m_p, deterministic=True)
        a01, _ = np_pol.predict(row * m_t, deterministic=True)
        a11, _ = np_pol.predict(row * m_pt, deterministic=True)
        sym_errs.append(float(np.max(np.abs(a10 - a00 * np.array([-1.0, 1.0], dtype=np.float32)))))
        sym_errs.append(float(np.max(np.abs(a01 - a00 * np.array([1.0, -1.0], dtype=np.float32)))))
        sym_errs.append(float(np.max(np.abs(a11 + a00))))
    max_sym_err = max(sym_errs)
    if max_sym_err > 1e-5:
        raise RuntimeError(f"Simetri hatasi: {max_sym_err:.3e}")

    zero_out, _ = np_pol.predict(np.zeros(21, dtype=np.float32), deterministic=True)
    zero_norm = float(np.max(np.abs(zero_out)))
    if zero_norm > 1e-6:
        raise RuntimeError(f"Sifir hatada cikis sifir degil: {zero_norm:.3e}")

    return {
        "max_parity_err": max_parity_err,
        "priv_leak": priv_leak,
        "max_sym_err": max_sym_err,
        "zero_norm": zero_norm,
    }


def train_cup_tracker(
    timesteps: int = 160_000,
    seed: int = 42,
    n_envs: int = 8,
    threads: int = 4,
    learning_rate: float = 7e-5,
    caps_s: float = 0.08,
    caps_t: float = 0.20,
    hinge_tol_deg: float = 0.085,
    lambda_u: float = 0.030,
    mu_du: float = 0.40,
    l1_u: float = 0.012,
    l1_du: float = 0.025,
    progress_gain: float = 1.55,
    precision_gain: float = 0.55,
    ent_coef: float = 0.0001,
    bc_episodes: int = 400,
    output_stem: str = "cup_tracker_policy",
) -> dict[str, Any]:
    """21-D 0-wrapper Equivariant FiLM CAPSPPO kupa takip modelini egitir ve kaydeder."""
    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    zip_path = models_dir / f"{output_stem}.zip"
    npz_path = models_dir / f"{output_stem}.npz"

    torch.set_num_threads(max(1, int(threads)))
    torch.manual_seed(int(seed))
    n_envs = max(1, int(n_envs))

    def _make_env():
        return Monitor(
            CupTrackerEnv(
                hinge_tol_deg=hinge_tol_deg,
                lambda_u=lambda_u,
                mu_du=mu_du,
                l1_u=l1_u,
                l1_du=l1_du,
                progress_gain=progress_gain,
                precision_gain=precision_gain,
            )
        )

    vec_env = DummyVecEnv([_make_env for _ in range(n_envs)])
    model = CAPSPPO(
        policy=SymmetricTurretPolicy,
        env=vec_env,
        learning_rate=make_cosine_lr(learning_rate, floor_lr=5e-6),
        n_steps=max(256, 2048 // n_envs),
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.12,
        ent_coef=ent_coef,
        seed=int(seed),
        verbose=0,
        device="cpu",
        caps_lambda_s=float(caps_s),
        caps_lambda_t=float(caps_t),
        policy_kwargs={
            "hidden_dim": 96,
            "vf_hidden_dim": 256,
            "actor_obs_dim": 21,
            "log_std_init": -2.8,
        },
    )

    print("=" * 84)
    print(
        f"BASKET POLICY 1 // 21-D 0-WRAPPER CAPSPPO (steps={timesteps:,}, seed={seed}, "
        f"caps=({caps_s:.3f},{caps_t:.3f}), hinge={hinge_tol_deg:.3f} deg)"
    )
    print("=" * 84, flush=True)

    t0 = time.perf_counter()
    if bc_episodes > 0:
        t_bc = time.perf_counter()
        obs_ds, act_ds, ret_ds = _collect_warmstart_rollouts(n_episodes=bc_episodes, seed=seed + 100)
        act_loss, vf_loss = _warmstart_policy_bc(model, obs_ds, act_ds, ret_ds)
        print(
            f"[Asama 1] Warm-Start BC ({len(obs_ds):,} adim, {time.perf_counter() - t_bc:.1f}s) -> "
            f"ActorLoss={act_loss:.5f}, CriticMSE={vf_loss:.2f}",
            flush=True,
        )

    cb = _BestCupTrackerCallback(eval_freq=max(10_000, timesteps // 16), verbose=1)
    model.learn(total_timesteps=int(timesteps), callback=cb, progress_bar=False)
    vec_env.close()
    elapsed = time.perf_counter() - t0

    final_cost, final_summary = evaluate_policy_offline_6dist(model.policy)
    print(
        f"  [Eval @ FINAL] cost={final_cost:.3f} | rms={final_summary['mean_rms']:.3f} | "
        f"lock={final_summary['mean_lock']:.1f}% | over={final_summary['mean_over']:.3f} | "
        f"flip={final_summary['mean_flip']:.2f}%",
        flush=True,
    )
    if cb.best_state_dict is not None and cb.best_cost < final_cost:
        model.policy.load_state_dict(cb.best_state_dict)
        chosen_cost = cb.best_cost
        chosen_summary = cb.best_summary
        print(f"  [BEST CKPT] En iyi kontrol noktasi secildi (cost={chosen_cost:.3f}).", flush=True)
    else:
        chosen_cost = final_cost
        chosen_summary = final_summary

    model.save(str(zip_path))
    weights = extract_equivariant_weights(model.policy)
    np.savez_compressed(npz_path, **weights)
    checks = verify_exported_cup_policy(model, npz_path)

    print(
        f"[OK] {zip_path.name} & {npz_path.name} ({npz_path.stat().st_size} bytes) | "
        f"time={elapsed:.1f}s | parity={checks['max_parity_err']:.2e} | "
        f"sym={checks['max_sym_err']:.2e} | zero={checks['zero_norm']:.2e}",
        flush=True,
    )
    return {
        "zip_path": str(zip_path),
        "npz_path": str(npz_path),
        "elapsed_s": elapsed,
        "offline_cost": chosen_cost,
        "offline_summary": chosen_summary,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Basket 21-D 0-wrapper Cup Tracker CAPSPPO egitimi")
    parser.add_argument("--timesteps", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=7e-5)
    parser.add_argument("--caps-s", type=float, default=0.08)
    parser.add_argument("--caps-t", type=float, default=0.20)
    parser.add_argument("--hinge-tol", type=float, default=0.085)
    parser.add_argument("--lambda-u", type=float, default=0.030)
    parser.add_argument("--mu-du", type=float, default=0.40)
    parser.add_argument("--l1-u", type=float, default=0.012)
    parser.add_argument("--l1-du", type=float, default=0.025)
    parser.add_argument("--progress-gain", type=float, default=1.55)
    parser.add_argument("--precision-gain", type=float, default=0.55)
    parser.add_argument("--ent-coef", type=float, default=0.0001)
    parser.add_argument("--bc-episodes", type=int, default=400)
    parser.add_argument("--output-stem", type=str, default="cup_tracker_policy")
    args = parser.parse_args()

    train_cup_tracker(
        timesteps=args.timesteps,
        seed=args.seed,
        n_envs=args.n_envs,
        threads=args.threads,
        learning_rate=args.lr,
        caps_s=args.caps_s,
        caps_t=args.caps_t,
        hinge_tol_deg=args.hinge_tol,
        lambda_u=args.lambda_u,
        mu_du=args.mu_du,
        l1_u=args.l1_u,
        l1_du=args.l1_du,
        progress_gain=args.progress_gain,
        precision_gain=args.precision_gain,
        ent_coef=args.ent_coef,
        bc_episodes=args.bc_episodes,
        output_stem=args.output_stem,
    )


if __name__ == "__main__":
    main()
