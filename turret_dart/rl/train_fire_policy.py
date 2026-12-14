"""
================================================================================
DART CHALLENGE: SIFIR-ORACLE 27-D (36->27 ASIMETRIK) ATESLEME POLITIKASI & A/B
================================================================================
Mevcut dondurulmus 21-D Pan/Tilt takipcileri uzerinde calisan `DartFireEnv`
ortaminda:
  - Aktor (sahada calisan): 27-D sifir-oracle gozlem (`27 -> 96 -> 96 -> 2`)
    + Klein-4 (`Z_2 x Z_2`) ayna degismezlik ortalamasi
  - Critic (yalnizca egitimde): 36-D ayricalikli gozlem (`36 -> 256 -> 256 -> 1`)
mimarisiyle coklu-seed (3x400k = 1.2M adim) PPO egitimi, dogrulama esik (threshold)
kalibrasyonu ve 210 test bolumunde (Glitch ON + Clean) kafa kafaya A/B kiyaslamasi
gerceklestirir.

KULLANIM:
  .\\venv\\Scripts\\python.exe -B turret_dart/rl/train_fire_policy.py --timesteps 400000 --seeds 42,101,202
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_dart.rl.dart_fire_env import (  # noqa: E402
    DEFAULT_ROTATING_TRACKER_PATH,
    DEFAULT_STATIC_TRACKER_PATH,
    SCENARIO_GROUPS,
    DartFireEnv,
    _load_frozen_tracker,
)
from turret_dart.rl_fire import (  # noqa: E402
    ACTOR_OBS_DIM,
    DEFAULT_DART_FIRE_POLICY_PATH as DEFAULT_FIRE_POLICY_PATH,
    StandaloneFirePolicy,
    make_fire_27_symmetry_masks,
)


PRIV_CRITIC_OBS_DIM = 36
ACTOR_HIDDEN_DIM = 96
CRITIC_HIDDEN_DIM = 256
THRESHOLD_SWEEP_GRID = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


class Klein4FireMlpExtractor(nn.Module):
    """27-D Klein-4 degismez aktor (96-96) ve 36-D Privileged Critic (256-256) cikaricisi."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = ACTOR_HIDDEN_DIM,
        vf_hidden_dim: int = CRITIC_HIDDEN_DIM,
        actor_obs_dim: int = ACTOR_OBS_DIM,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.actor_obs_dim = int(actor_obs_dim)
        if self.feature_dim < self.actor_obs_dim:
            raise ValueError(f"feature_dim ({self.feature_dim}) < actor_obs_dim ({self.actor_obs_dim})")
        self.latent_dim_pi = int(hidden_dim)
        self.latent_dim_vf = int(vf_hidden_dim)

        self.policy_net = nn.Sequential(
            nn.Linear(self.actor_obs_dim, self.latent_dim_pi),
            nn.Tanh(),
            nn.Linear(self.latent_dim_pi, self.latent_dim_pi),
            nn.Tanh(),
        )
        self.value_net = nn.Sequential(
            nn.Linear(self.feature_dim, self.latent_dim_vf),
            nn.Tanh(),
            nn.Linear(self.latent_dim_vf, self.latent_dim_vf),
            nn.Tanh(),
        )
        for net in (self.policy_net, self.value_net):
            for mod in net:
                if isinstance(mod, nn.Linear):
                    nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(mod.bias)

        m_p, m_t, m_pt = make_fire_27_symmetry_masks()
        self.register_buffer("m_p", torch.from_numpy(m_p), persistent=False)
        self.register_buffer("m_t", torch.from_numpy(m_t), persistent=False)
        self.register_buffer("m_pt", torch.from_numpy(m_pt), persistent=False)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        x = features[:, : self.actor_obs_dim]
        h00 = self.policy_net(x)
        h10 = self.policy_net(x * self.m_p)
        h01 = self.policy_net(x * self.m_t)
        h11 = self.policy_net(x * self.m_pt)
        return 0.25 * (h00 + h10 + h01 + h11)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)


class SymmetricStandaloneFirePolicy(ActorCriticPolicy):
    """36-D Privileged Critic + 27-D Klein-4 degismez Discrete(2) PPO atesleme politikasi."""

    def __init__(
        self,
        *args: Any,
        hidden_dim: int = ACTOR_HIDDEN_DIM,
        vf_hidden_dim: int = CRITIC_HIDDEN_DIM,
        actor_obs_dim: int = ACTOR_OBS_DIM,
        **kwargs: Any,
    ):
        self.hidden_dim = int(hidden_dim)
        self.vf_hidden_dim = int(vf_hidden_dim)
        self.actor_obs_dim = int(actor_obs_dim)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = Klein4FireMlpExtractor(
            self.features_dim,
            hidden_dim=self.hidden_dim,
            vf_hidden_dim=self.vf_hidden_dim,
            actor_obs_dim=self.actor_obs_dim,
        )

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        if isinstance(self.action_net, nn.Linear):
            nn.init.orthogonal_(self.action_net.weight, gain=0.01)
            nn.init.zeros_(self.action_net.bias)
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )


def export_fire_policy(model: PPO, out_path: Path = DEFAULT_FIRE_POLICY_PATH, threshold: float = 0.5) -> Path:
    """SB3 SymmetricStandaloneFirePolicy aktor agirliklarini 27-D NumPy .npz olarak disa aktarir."""
    pol: SymmetricStandaloneFirePolicy = model.policy  # type: ignore[assignment]
    ext: Klein4FireMlpExtractor = pol.mlp_extractor  # type: ignore[assignment]
    head: nn.Linear = pol.action_net  # type: ignore[assignment]

    def _arr(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy().astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        arch=np.array("klein4_fire_mlp_v2_27d"),
        obs_dim=np.array([ACTOR_OBS_DIM], dtype=np.int32),
        act_dim=np.array([2], dtype=np.int32),
        w1=_arr(ext.policy_net[0].weight),
        b1=_arr(ext.policy_net[0].bias),
        w2=_arr(ext.policy_net[2].weight),
        b2=_arr(ext.policy_net[2].bias),
        w3=_arr(head.weight),
        b3=_arr(head.bias),
        fire_threshold=np.array(float(threshold), dtype=np.float32),
    )
    return out_path


def verify_fire_policy(model: PPO, npz_path: Path) -> tuple[float, float]:
    """SB3 PyTorch (36-D pad) <-> NumPy (27-D) esdegerligini ve Klein-4 simetriyi dogrular."""
    np_pol = StandaloneFirePolicy(npz_path)
    rng = np.random.default_rng(123)
    m_p, m_t, _ = make_fire_27_symmetry_masks()
    total_obs_dim = int(model.observation_space.shape[0])

    max_sb3_diff = 0.0
    max_sym_diff = 0.0
    for _ in range(32):
        obs_27 = rng.uniform(-1.0, 1.0, size=(ACTOR_OBS_DIM,)).astype(np.float32)
        obs_pad = np.zeros(total_obs_dim, dtype=np.float32)
        obs_pad[:ACTOR_OBS_DIM] = obs_27
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_pad[None, :], dtype=torch.float32, device=model.device)
            dist = model.policy.get_distribution(obs_t)
            sb3_p1 = float(dist.distribution.probs[0, 1].item())
        _, np_p1 = np_pol.predict_fire(obs_27)
        _, np_p1_p = np_pol.predict_fire(obs_27 * m_p)
        _, np_p1_t = np_pol.predict_fire(obs_27 * m_t)
        max_sb3_diff = max(max_sb3_diff, abs(sb3_p1 - np_p1))
        max_sym_diff = max(max_sym_diff, abs(np_p1 - np_p1_p), abs(np_p1 - np_p1_t))

    if max_sb3_diff >= 1e-5:
        raise AssertionError(f"SB3 <-> NumPy esdegerlik hatasi: {max_sb3_diff:.2e}")
    if max_sym_diff >= 1e-6:
        raise AssertionError(f"Klein-4 simetri hatasi: {max_sym_diff:.2e}")
    return max_sb3_diff, max_sym_diff


def make_cosine_lr(base_lr: float, min_lr: float = 3e-5):
    def _sched(progress_remaining: float) -> float:
        cos_w = 0.5 * (1.0 + math.cos(math.pi * (1.0 - float(progress_remaining))))
        return float(min_lr + (base_lr - min_lr) * cos_w)

    return _sched


def _build_episode_list(episodes_per_group: int, start_seed: int) -> list[tuple[int, str]]:
    episodes: list[tuple[int, str]] = []
    seed_cursor = int(start_seed)
    for grp in SCENARIO_GROUPS:
        for _ in range(int(episodes_per_group)):
            episodes.append((seed_cursor, grp))
            seed_cursor += 1
    return episodes


def _evaluate_policy_on_episodes(
    env: DartFireEnv,
    episodes: list[tuple[int, str]],
    decide_fn,
) -> dict[str, Any]:
    records_by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in SCENARIO_GROUPS}

    for seed_val, group_name in episodes:
        _, info = env.reset(seed=seed_val, options={"scenario_group": group_name})
        ep_reward = 0.0
        final_info = dict(info)
        step_idx = 0
        done = False
        while not done:
            fire_bool = bool(decide_fn(final_info["obs_27"], final_info, group_name, step_idx))
            _, rew, term, trunc, final_info = env.step(1 if fire_bool else 0)
            ep_reward += float(rew)
            step_idx += 1
            done = bool(term or trunc)

        rec = {
            "seed": seed_val,
            "group": group_name,
            "fired": bool(final_info["fired"]),
            "hit": bool(final_info["hit"]),
            "hit_err_cm": float(final_info["hit_err_m"] * 100.0),
            "fire_time_s": float(final_info["fire_time_s"]),
            "low_conf_fire": bool(final_info["low_conf_fire"]),
            "premature": bool(final_info["premature"]),
            "reward": float(ep_reward),
        }
        records_by_group[group_name].append(rec)

    def _agg(recs: list[dict[str, Any]]) -> dict[str, float]:
        n = max(1, len(recs))
        fired_recs = [r for r in recs if r["fired"]]
        n_fired = len(fired_recs)
        hits = sum(1 for r in recs if r["hit"])
        low_conf_fires = sum(1 for r in fired_recs if r["low_conf_fire"])
        premature_fires = sum(1 for r in fired_recs if r["premature"])
        return {
            "episodes": len(recs),
            "hit_rate_pct": round(100.0 * hits / n, 2),
            "precision_pct": round(100.0 * hits / n_fired, 2) if n_fired > 0 else 0.0,
            "fire_rate_pct": round(100.0 * n_fired / n, 2),
            "mean_err_cm": round(float(np.mean([r["hit_err_cm"] for r in fired_recs])), 3) if n_fired > 0 else 0.0,
            "mean_fire_time_s": round(float(np.mean([r["fire_time_s"] for r in fired_recs])), 3) if n_fired > 0 else 0.0,
            "glitch_fire_pct": round(100.0 * low_conf_fires / n_fired, 2) if n_fired > 0 else 0.0,
            "premature_pct": round(100.0 * premature_fires / n_fired, 2) if n_fired > 0 else 0.0,
            "mean_reward": round(float(np.mean([r["reward"] for r in recs])), 3),
        }

    all_recs = [r for grp in SCENARIO_GROUPS for r in records_by_group[grp]]
    summary = {grp: _agg(records_by_group[grp]) for grp in SCENARIO_GROUPS}
    summary["OVERALL"] = _agg(all_recs)
    return summary


class ValidationCheckpointCallback(BaseCallback):
    """Egitim sirasinda sabit 60-bolum dogrulama setinde en iyi agirligi secer."""

    def __init__(
        self,
        eval_env: DartFireEnv,
        val_episodes: list[tuple[int, str]],
        best_npz_path: Path,
        seed_label: int,
        eval_freq: int = 50_000,
    ):
        super().__init__(verbose=0)
        self.eval_env = eval_env
        self.val_episodes = val_episodes
        self.best_npz_path = Path(best_npz_path)
        self.seed_label = int(seed_label)
        self.eval_freq = int(eval_freq)
        self._next_eval_step = int(eval_freq)
        self.best_score: tuple[float, float] = (-1e9, -1e9)
        self.best_step: int = 0
        self.best_summary: dict[str, Any] = {}

    def _run_val(self, step_num: int) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_npz = Path(td) / "cand.npz"
            export_fire_policy(self.model, out_path=tmp_npz, threshold=0.5)
            cand = StandaloneFirePolicy(tmp_npz, threshold=0.5)
            res = _evaluate_policy_on_episodes(
                self.eval_env,
                self.val_episodes,
                lambda o27, info, grp, s_idx: cand.predict_fire(o27)[0],
            )
            ov = res["OVERALL"]
            score = (float(ov["mean_reward"]), float(ov["hit_rate_pct"]))
            print(
                f"  [Val seed={self.seed_label} @ {step_num:>7,}] "
                f"Hit={ov['hit_rate_pct']:>5.1f}% | Prec={ov['precision_pct']:>5.1f}% | "
                f"Fire={ov['fire_rate_pct']:>5.1f}% | Glitch={ov['glitch_fire_pct']:>4.1f}% | "
                f"Rew={ov['mean_reward']:>+6.2f}",
                flush=True,
            )
            if score > self.best_score:
                self.best_score = score
                self.best_step = int(step_num)
                self.best_summary = res
                export_fire_policy(self.model, out_path=self.best_npz_path, threshold=0.5)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_eval_step:
            self._run_val(int(self.num_timesteps))
            while self._next_eval_step <= self.num_timesteps:
                self._next_eval_step += self.eval_freq
        return True

    def _on_training_end(self) -> None:
        if int(self.num_timesteps) > self.best_step:
            self._run_val(int(self.num_timesteps))


def train_multi_seed(
    timesteps: int = 400_000,
    seeds: tuple[int, ...] = (42, 101, 202),
    n_envs: int = 4,
    out_path: Path = DEFAULT_FIRE_POLICY_PATH,
) -> tuple[Path, dict[str, Any]]:
    """3-seed x 400k Asimetrik 36->27 Klein-4 PPO egitimi + dogrulama esik kalibrasyonu."""
    torch.set_num_threads(4)
    static_tr = _load_frozen_tracker(DEFAULT_STATIC_TRACKER_PATH)
    rot_tr = _load_frozen_tracker(DEFAULT_ROTATING_TRACKER_PATH)

    val_env = DartFireEnv(
        static_tracker=static_tr,
        rotating_tracker=rot_tr,
        enable_randomization=True,
        enable_blur_bursts=True,
        terminate_on_fire=True,
        privileged_critic=True,
    )
    val_episodes = _build_episode_list(episodes_per_group=20, start_seed=400)  # 60 dogrulama bolumu

    seed_records: list[dict[str, Any]] = []
    best_overall: Optional[dict[str, Any]] = None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for seed in seeds:
            def _make_env():
                return Monitor(
                    DartFireEnv(
                        static_tracker=static_tr,
                        rotating_tracker=rot_tr,
                        enable_randomization=True,
                        enable_blur_bursts=True,
                        terminate_on_fire=False,
                        privileged_critic=True,
                    )
                )

            env = DummyVecEnv([_make_env for _ in range(max(1, int(n_envs)))])
            model = PPO(
                policy=SymmetricStandaloneFirePolicy,
                env=env,
                learning_rate=make_cosine_lr(3.2e-4, 3e-5),
                n_steps=512,
                batch_size=64,
                n_epochs=10,
                gamma=0.98,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.003,
                seed=int(seed),
                verbose=0,
                device="cpu",
            )

            best_seed_npz = tmp_root / f"best_seed_{seed}.npz"
            cb = ValidationCheckpointCallback(
                eval_env=val_env,
                val_episodes=val_episodes,
                best_npz_path=best_seed_npz,
                seed_label=seed,
                eval_freq=50_000,
            )

            print("=" * 78, flush=True)
            print(f" SEED {seed} // ASYMMETRIC 36->27 KLEIN-4 PPO (steps={timesteps:,})", flush=True)
            print("=" * 78, flush=True)
            t0 = time.perf_counter()
            model.learn(total_timesteps=int(timesteps), callback=cb, progress_bar=False)
            elapsed = time.perf_counter() - t0
            env.close()

            # Dogrulama seti (400..459) uzerinde en iyi esik (threshold) kalibrasyonu
            best_thr = 0.50
            best_thr_score = (-1e9, -1e9)
            best_thr_res: dict[str, Any] = {}
            for thr in THRESHOLD_SWEEP_GRID:
                pol_thr = StandaloneFirePolicy(best_seed_npz, threshold=thr)
                res_thr = _evaluate_policy_on_episodes(
                    val_env,
                    val_episodes,
                    lambda o27, info, grp, s_idx, p=pol_thr: p.predict_fire(o27)[0],
                )
                ov_thr = res_thr["OVERALL"]
                sc = (float(ov_thr["mean_reward"]), float(ov_thr["hit_rate_pct"]))
                if sc > best_thr_score:
                    best_thr_score = sc
                    best_thr = float(thr)
                    best_thr_res = res_thr

            # Son model uzerinden SB3 <-> NumPy tutarlilik kontrolu (gecici export)
            final_chk_npz = tmp_root / f"final_seed_{seed}.npz"
            export_fire_policy(model, out_path=final_chk_npz, threshold=best_thr)
            sb3_diff, sym_diff = verify_fire_policy(model, final_chk_npz)

            ov_cal = best_thr_res["OVERALL"]
            print(
                f"[SEED {seed} DONE in {elapsed:.1f}s] best_step={cb.best_step:,} | "
                f"best_thr={best_thr:.2f} | Val Hit={ov_cal['hit_rate_pct']:.1f}% | "
                f"Val Prec={ov_cal['precision_pct']:.1f}% | Val Rew={ov_cal['mean_reward']:+.2f} | "
                f"sb3_diff={sb3_diff:.2e} sym_diff={sym_diff:.2e}",
                flush=True,
            )

            rec = {
                "seed": int(seed),
                "best_step": int(cb.best_step),
                "best_threshold": float(best_thr),
                "val_overall": ov_cal,
                "elapsed_s": round(elapsed, 1),
                "sb3_diff": float(sb3_diff),
                "sym_diff": float(sym_diff),
            }
            seed_records.append(rec)

            cand_score = (float(ov_cal["mean_reward"]), float(ov_cal["hit_rate_pct"]))
            if best_overall is None or cand_score > best_overall["score"]:
                best_overall = {
                    "score": cand_score,
                    "seed": int(seed),
                    "threshold": float(best_thr),
                    "npz_bytes": best_seed_npz.read_bytes(),
                    "record": rec,
                }

        assert best_overall is not None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(best_overall["npz_bytes"])
        # Secilen sampiyon .npz icindeki fire_threshold alanini kalibre esikle guncelle
        with np.load(out_path, allow_pickle=False) as d:
            payload = {k: d[k] for k in d.keys()}
        payload["fire_threshold"] = np.array(float(best_overall["threshold"]), dtype=np.float32)
        np.savez(out_path, **payload)

    meta = {
        "champion_seed": int(best_overall["seed"]),
        "champion_threshold": float(best_overall["threshold"]),
        "timesteps_per_seed": int(timesteps),
        "total_timesteps": int(timesteps) * len(seeds),
        "seeds": seed_records,
    }
    print(
        f"\n[CHAMPION] seed={meta['champion_seed']} | threshold={meta['champion_threshold']:.2f} -> {out_path}",
        flush=True,
    )
    return out_path, meta


def _eval_mode(
    env: DartFireEnv,
    episodes: list[tuple[int, str]],
    standalone: StandaloneFirePolicy,
    mode_label: str,
) -> dict[str, Any]:
    res = _evaluate_policy_on_episodes(
        env,
        episodes,
        lambda obs_27, info, grp, step_idx: standalone.predict_fire(obs_27)[0],
    )

    print("\n" + "=" * 108)
    print(f"EVAL [{mode_label}] ({len(episodes)} Held-Out Bolum, 0-Oracle 27-D Standalone Fire Policy)")
    print("=" * 108)
    print(
        f"{'Politika':<34} | {'Grup':<16} | {'Hit%':>6} | {'Prec%':>6} | {'Fire%':>6} | "
        f"{'Err(cm)':>7} | {'T(s)':>5} | {'Glitch%':>7} | {'Reward':>7}"
    )
    print("-" * 108)
    label = f"Standalone 27D (thr={standalone.threshold:.2f})"
    for grp in (*SCENARIO_GROUPS, "OVERALL"):
        m = res[grp]
        print(
            f"{label:<34} | {grp:<16} | {m['hit_rate_pct']:>5.1f}% | {m['precision_pct']:>5.1f}% | "
            f"{m['fire_rate_pct']:>5.1f}% | {m['mean_err_cm']:>7.2f} | {m['mean_fire_time_s']:>5.2f} | "
            f"{m['glitch_fire_pct']:>6.1f}% | {m['mean_reward']:>7.2f}"
        )
    print("-" * 108)
    return res


def evaluate_fire_policy(
    fire_policy_path: Path = DEFAULT_FIRE_POLICY_PATH,
    episodes_per_group: int = 70,
    start_seed: int = 500,
    json_out: Optional[Path] = None,
    train_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """210 held-out bolumde hem Glitch ON hem Clean modda 27-D politikayi olcer."""
    static_tr = _load_frozen_tracker(DEFAULT_STATIC_TRACKER_PATH)
    rot_tr = _load_frozen_tracker(DEFAULT_ROTATING_TRACKER_PATH)
    episodes = _build_episode_list(episodes_per_group=episodes_per_group, start_seed=start_seed)
    standalone = StandaloneFirePolicy(fire_policy_path)

    env_glitch = DartFireEnv(
        static_tracker=static_tr,
        rotating_tracker=rot_tr,
        enable_randomization=True,
        enable_blur_bursts=True,
        terminate_on_fire=True,
        privileged_critic=False,
    )
    env_clean = DartFireEnv(
        static_tracker=static_tr,
        rotating_tracker=rot_tr,
        enable_randomization=True,
        enable_blur_bursts=False,
        terminate_on_fire=True,
        privileged_critic=False,
    )

    glitch_res = _eval_mode(env_glitch, episodes, standalone, "GLITCH/BLUR ON")
    clean_res = _eval_mode(env_clean, episodes, standalone, "CLEAN / NO-GLITCH")

    results = {
        "episodes_total": len(episodes),
        "episodes_per_group": int(episodes_per_group),
        "start_seed": int(start_seed),
        "actor_obs_dim": ACTOR_OBS_DIM,
        "critic_obs_dim": PRIV_CRITIC_OBS_DIM,
        "standalone_threshold": float(standalone.threshold),
        "train_summary": train_meta,
        "glitch_on": glitch_res,
        "clean_no_glitch": clean_res,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[SAVED] Sonuclar kaydedildi: {json_out}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Dart 27-D Sifir-Oracle Bagimsiz Fire Policy egitimi ve degerlendirmesi")
    parser.add_argument("--timesteps", type=int, default=400_000, help="Seed basina egitim adim sayisi")
    parser.add_argument("--seeds", type=str, default="42,101,202", help="Virgulle ayrilmis seed listesi")
    parser.add_argument("--eval-only", action="store_true", help="Egitim yapmadan yalnizca degerlendirme calistir")
    parser.add_argument("--episodes-per-group", type=int, default=70, help="Her senaryo grubu icin test bolumu sayisi")
    parser.add_argument("--json-out", type=Path, default=None, help="Opsiyonel JSON cikti yolu")
    args = parser.parse_args()

    train_meta: Optional[dict[str, Any]] = None
    if not args.eval_only:
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
        _, train_meta = train_multi_seed(timesteps=args.timesteps, seeds=seeds)
    evaluate_fire_policy(
        episodes_per_group=args.episodes_per_group,
        json_out=args.json_out,
        train_meta=train_meta,
    )


if __name__ == "__main__":
    main()
