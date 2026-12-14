r"""
================================================================================
BASKET CHALLENGE: 2. MODEL - WARM-START + SAF DIRECT PPO BALISTIK EGITIMI
================================================================================
Bu betik; calisma zamaninda RK4 taban cozucusu olmadan dogrudan mutlak
[tilt_offset_deg, speed_mps] ciktisi ureten Saf Direct PPO ajanini iki asamada egitir:
  Asama 1 (Warm-Start): [1.0, 3.05] m menzil ve [-0.85, +0.35] m kot farki
    izgarasi uzerinde cevrimdisi RK4 fizik ogretmeniyle davranissal klonlama (BC)
    ve kritik deger agi (vf) kalibrasyonu.
  Asama 2 (SB3 PPO): Domain randomization (surukleme ve cikis hizi gurultusu)
    altinda gamma=0.0 kontekstuel bandit PPO ile basket orani, merkez yakinligi
    ve dik inis acisi (vy < -0.30) optimizasyonu.

Ardindan agirliklar bagimsiz NumPy .npz formatina (policy_type="direct_ppo")
aktarilir, SB3 <-> NumPy uyumu (< 1e-4) ve 500 atislik basari orani dogrulanir.

KULLANIM:
  .\venv\Scripts\python.exe turret_basket/rl/train_rl.py [ppo_adim_sayisi]
================================================================================
"""

import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_basket.config import CONFIG  # noqa: E402
from turret_basket.rl.cup_env import (  # noqa: E402
    BallisticBasketEnv,
    simulate_cup_shot,
)


def _solve_centered_warmstart_target(
    dist_m: float,
    delta_z_m: float,
    target_offset_m: float = 0.004,
) -> Tuple[float, float]:
    """Asama 1 Warm-Start icin on dudak/arka duvar payini dengeleyen cevrimdisi RK4 ogretmeni."""
    safe_dist = max(0.40, float(dist_m))
    los_deg = math.degrees(math.atan2(float(delta_z_m), safe_dist))
    base_tilt_deg = float(
        np.clip(
            max(25.0 - (safe_dist - 1.2) * 1.2, los_deg + 19.0),
            max(20.0, CONFIG.rl.tilt_offset_min_deg),
            min(40.0, CONFIG.rl.tilt_offset_max_deg),
        )
    )

    def _solve_v(tilt_d: float) -> Tuple[float, float, bool, float]:
        th = math.radians(tilt_d)
        lo = float(CONFIG.rl.speed_min_mps)
        hi = float(CONFIG.rl.speed_max_mps)
        tx = safe_dist + target_offset_m
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            _, _, xr, _, ht, hl = simulate_cup_shot(
                dist_m=safe_dist,
                v0=mid,
                theta_launch_rad=th,
                table_rel_y=float(delta_z_m) - 0.50,
                rim_rel_y=float(delta_z_m),
                dt=0.004,
            )
            if hl or ht or (xr is not None and xr < tx):
                lo = mid
            else:
                hi = mid
        best_v = 0.5 * (lo + hi)
        ok, miss_m, _, _, _, _ = simulate_cup_shot(
            dist_m=safe_dist,
            v0=best_v,
            theta_launch_rad=th,
            table_rel_y=float(delta_z_m) - 0.50,
            rim_rel_y=float(delta_z_m),
            dt=0.002,
        )
        return float(tilt_d), float(best_v), bool(ok), float(miss_m)

    best_tilt, best_v, ok, best_miss = _solve_v(base_tilt_deg)
    if ok and best_miss <= 0.025:
        return best_tilt, best_v

    best_cand = (ok, -best_miss, best_tilt, best_v)
    lo_t = float(CONFIG.rl.tilt_offset_min_deg)
    hi_t = float(CONFIG.rl.tilt_offset_max_deg)
    candidates = list(np.linspace(base_tilt_deg, lo_t, 17)) + list(np.linspace(base_tilt_deg, hi_t, 9))
    for cand_t in candidates:
        cand_f = float(cand_t)
        if lo_t <= cand_f <= hi_t and abs(cand_f - base_tilt_deg) > 0.25:
            t_c, v_c, ok_c, miss_c = _solve_v(cand_f)
            score = (ok_c, -miss_c, t_c, v_c)
            if score > best_cand:
                best_cand = score
    return float(best_cand[2]), float(best_cand[3])


def _encode_obs(dist_m: float, delta_z_m: float) -> np.ndarray:
    norm_dist = np.clip((dist_m - 2.05) / 1.05, -1.0, 1.0)
    norm_h = np.clip((delta_z_m - (-0.25)) / 0.60, -1.0, 1.0)
    return np.array([norm_dist, norm_h], dtype=np.float32)


def _encode_action(tilt_deg: float, speed_mps: float) -> np.ndarray:
    tilt_min = float(CONFIG.rl.tilt_offset_min_deg)
    tilt_max = float(CONFIG.rl.tilt_offset_max_deg)
    speed_min = float(CONFIG.rl.speed_min_mps)
    speed_max = float(CONFIG.rl.speed_max_mps)
    act_t = 2.0 * (tilt_deg - tilt_min) / (tilt_max - tilt_min) - 1.0
    act_s = 2.0 * (speed_mps - speed_min) / (speed_max - speed_min) - 1.0
    return np.clip(np.array([act_t, act_s], dtype=np.float32), -1.0, 1.0)


def _build_warmstart_dataset(
    n_dist: int = 50,
    n_dz: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asama 1 Warm-Start icin [1.0, 3.05] x [-0.85, +0.35] fizik izgarasi ve odul hedefleri uretir."""
    dists = np.linspace(1.0, 3.05, n_dist)
    dzs = np.linspace(-0.85, 0.35, n_dz)

    obs_list = []
    act_list = []
    rew_list = []
    for d in dists:
        for dz in dzs:
            d_f = float(d)
            dz_f = float(dz)
            tilt_deg, speed_mps = _solve_centered_warmstart_target(dist_m=d_f, delta_z_m=dz_f)
            ok, miss_m, _, vy_rim, hit_table, hit_lip = simulate_cup_shot(
                dist_m=d_f,
                v0=speed_mps,
                theta_launch_rad=math.radians(tilt_deg),
                table_rel_y=dz_f - 0.1065,
                rim_rel_y=dz_f,
                dt=0.002,
            )
            if ok:
                speed_pen = float(CONFIG.rl.speed_penalty_weight * (speed_mps ** 2))
                center_bonus = 30.0 * math.exp(-0.5 * (miss_m / 0.015) ** 2)
                steep_bonus = min(15.0, abs(vy_rim) * 5.0)
                rew = float(CONFIG.rl.basket_reward + center_bonus + steep_bonus - speed_pen)
                obs_list.append(_encode_obs(d_f, dz_f))
                act_list.append(_encode_action(tilt_deg, speed_mps))
                rew_list.append(rew)

    return (
        np.asarray(obs_list, dtype=np.float32),
        np.asarray(act_list, dtype=np.float32),
        np.asarray(rew_list, dtype=np.float32),
    )


def _warmstart_actor_and_critic(
    model: PPO,
    obs_data: np.ndarray,
    act_data: np.ndarray,
    rew_data: np.ndarray,
    actor_epochs: int = 6000,
    critic_epochs: int = 1000,
) -> Tuple[float, float]:
    """SB3 PPO aktor ve kritik aglarini cevrimdisi BC ile ilklendirir."""
    pi_net = model.policy.mlp_extractor.policy_net
    act_net = model.policy.action_net
    vf_net = model.policy.mlp_extractor.value_net
    val_net = model.policy.value_net

    x_tensor = torch.from_numpy(obs_data)
    y_act = torch.from_numpy(act_data)
    y_rew = torch.from_numpy(rew_data).unsqueeze(-1)

    act_params = list(pi_net.parameters()) + list(act_net.parameters())
    act_opt = torch.optim.Adam(act_params, lr=5e-3)
    act_sched = torch.optim.lr_scheduler.CosineAnnealingLR(act_opt, T_max=actor_epochs, eta_min=1e-4)
    mse = nn.MSELoss()

    pi_net.train()
    act_net.train()
    actor_loss = 0.0
    for _ in range(actor_epochs):
        act_opt.zero_grad()
        pred = act_net(pi_net(x_tensor))
        loss = mse(pred, y_act)
        loss.backward()
        act_opt.step()
        act_sched.step()
        actor_loss = float(loss.item())
    pi_net.eval()
    act_net.eval()

    vf_params = list(vf_net.parameters()) + list(val_net.parameters())
    vf_opt = torch.optim.Adam(vf_params, lr=5e-3)
    vf_sched = torch.optim.lr_scheduler.CosineAnnealingLR(vf_opt, T_max=critic_epochs, eta_min=1e-4)

    vf_net.train()
    val_net.train()
    critic_loss = 0.0
    for _ in range(critic_epochs):
        vf_opt.zero_grad()
        v_pred = val_net(vf_net(x_tensor))
        loss_v = mse(v_pred, y_rew)
        loss_v.backward()
        vf_opt.step()
        vf_sched.step()
        critic_loss = float(loss_v.item())
    vf_net.eval()
    val_net.eval()

    return actor_loss, critic_loss


def _extract_actor_weights(model: PPO) -> Tuple[np.ndarray, ...]:
    pi_net = model.policy.mlp_extractor.policy_net
    act_net = model.policy.action_net
    return (
        pi_net[0].weight.detach().cpu().numpy().astype(np.float32),
        pi_net[0].bias.detach().cpu().numpy().astype(np.float32),
        pi_net[2].weight.detach().cpu().numpy().astype(np.float32),
        pi_net[2].bias.detach().cpu().numpy().astype(np.float32),
        act_net.weight.detach().cpu().numpy().astype(np.float32),
        act_net.bias.detach().cpu().numpy().astype(np.float32),
    )


def _restore_actor_weights(model: PPO, weights: Tuple[np.ndarray, ...]) -> None:
    w1, b1, w2, b2, w3, b3 = weights
    pi_net = model.policy.mlp_extractor.policy_net
    act_net = model.policy.action_net
    with torch.no_grad():
        pi_net[0].weight.copy_(torch.from_numpy(w1))
        pi_net[0].bias.copy_(torch.from_numpy(b1))
        pi_net[2].weight.copy_(torch.from_numpy(w2))
        pi_net[2].bias.copy_(torch.from_numpy(b2))
        act_net.weight.copy_(torch.from_numpy(w3))
        act_net.bias.copy_(torch.from_numpy(b3))


def _save_weights_to_npz(weights: Tuple[np.ndarray, ...], npz_path: Path) -> None:
    """NumPy MLP agirliklarini direct_ppo .npz formatinda kaydeder."""
    w1, b1, w2, b2, w3, b3 = weights
    np.savez(
        str(npz_path),
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        w3=w3,
        b3=b3,
        obs_dim=np.array([CONFIG.rl.obs_dim], dtype=np.int32),
        act_dim=np.array([CONFIG.rl.act_dim], dtype=np.int32),
        policy_type=np.array("direct_ppo"),
        tilt_min_deg=np.array(CONFIG.rl.tilt_offset_min_deg, dtype=np.float32),
        tilt_max_deg=np.array(CONFIG.rl.tilt_offset_max_deg, dtype=np.float32),
        speed_min_mps=np.array(CONFIG.rl.speed_min_mps, dtype=np.float32),
        speed_max_mps=np.array(CONFIG.rl.speed_max_mps, dtype=np.float32),
    )


def _numpy_forward(obs: np.ndarray, weights: Tuple[np.ndarray, ...]) -> np.ndarray:
    w1, b1, w2, b2, w3, b3 = weights
    h1 = np.tanh(np.dot(w1, obs) + b1)
    h2 = np.tanh(np.dot(w2, h1) + b2)
    return np.clip(np.dot(w3, h2) + b3, -1.0, 1.0).astype(np.float32)


def _eval_weights_dr(weights: Tuple[np.ndarray, ...], n_shots: int = 300, seed: int = 777) -> Tuple[float, float]:
    """Verilen NumPy MLP agirliklarinin DR altindaki basket oranini ve sapmasini olcer."""
    eval_env = BallisticBasketEnv(domain_randomization=True)
    baskets = 0
    miss_list = []
    for ep in range(n_shots):
        obs, _ = eval_env.reset(seed=seed + ep)
        action = _numpy_forward(obs, weights)
        _, _, _, _, info = eval_env.step(action)
        baskets += int(info["basket"])
        miss_list.append(float(info["miss_dist_m"]))
    return 100.0 * baskets / float(n_shots), float(np.mean(miss_list) * 100.0)


class _BestPolicyCheckpointCallback(BaseCallback):
    """PPO ince ayar sirasinda DR dogrulama skorunu izler ve en iyi agirliklari korur."""

    def __init__(self, eval_freq: int = 4096):
        super().__init__(verbose=0)
        self.eval_freq = eval_freq
        self.best_score = (-1.0, -999.0)
        self.best_weights: Tuple[np.ndarray, ...] = ()

    def _on_training_start(self) -> None:
        w = _extract_actor_weights(self.model)
        rate, miss_cm = _eval_weights_dr(w, n_shots=300, seed=777)
        self.best_score = (rate, -miss_cm)
        self.best_weights = w

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            w = _extract_actor_weights(self.model)
            rate, miss_cm = _eval_weights_dr(w, n_shots=300, seed=777)
            score = (rate, -miss_cm)
            if score > self.best_score:
                self.best_score = score
                self.best_weights = w
        return True


def _verify_sb3_numpy_parity(model: PPO, weights: Tuple[np.ndarray, ...]) -> float:
    """SB3 model.predict ile disa aktarilan NumPy MLP ciktilari arasindaki max farki dogrular."""
    rng = np.random.default_rng(123)
    max_diff = 0.0
    for _ in range(100):
        obs = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        sb3_act = np.clip(np.asarray(model.predict(obs, deterministic=True)[0], dtype=np.float32), -1.0, 1.0)
        np_act = _numpy_forward(obs, weights)
        max_diff = max(max_diff, float(np.max(np.abs(sb3_act - np_act))))
    if max_diff >= 1e-4:
        raise RuntimeError(f"SB3 vs NumPy MLP uyumsuzlugu: max_diff={max_diff:.6e} >= 1e-4")
    return max_diff


def train_ballistic_agent(
    total_timesteps: int = 61440,
    model_save_name: str = "cup_ballistic_policy",
) -> Dict[str, float]:
    output_dir = Path(__file__).resolve().parent / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"{model_save_name}.zip"
    npz_path = output_dir / f"{model_save_name}.npz"

    print("=" * 68)
    print("BASKET CHALLENGE: 2. MODEL (WARM-START + SAF DIRECT PPO)")
    print(f"PPO Egitim Adimi    : {total_timesteps:,} atis")
    print(f"Hedef Model Dosyasi : {save_path}")
    print(f"NumPy MLP Dosyasi   : {npz_path}")
    print("=" * 68)

    torch.set_num_threads(2)
    torch.manual_seed(42)

    env = DummyVecEnv(
        [
            lambda: BallisticBasketEnv(
                domain_randomization=True,
                dist_range=(1.10, 2.95),
                height_offset_range=(-0.50, 0.48),
            )
        ]
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=lambda progress: max(3e-6, 4e-5 * progress),
        n_steps=2048,
        batch_size=256,
        n_epochs=4,
        gamma=0.0,  # Tek adimlik kontekstuel bandit
        gae_lambda=0.95,
        clip_range=0.10,
        ent_coef=0.0,
        max_grad_norm=0.5,
        policy_kwargs={
            "net_arch": {"pi": [128, 128], "vf": [128, 128]},
            "activation_fn": torch.nn.Tanh,
            "log_std_init": -3.2,
        },
        seed=42,
        verbose=0,
        device="cpu",
    )

    # Asama 1: Cevrimdisi RK4 ogretmeni ile Warm-Start (aktor + kritik)
    t0 = time.perf_counter()
    obs_ds, act_ds, rew_ds = _build_warmstart_dataset(n_dist=50, n_dz=50)
    actor_loss, critic_loss = _warmstart_actor_and_critic(model, obs_ds, act_ds, rew_ds)
    bc_elapsed = time.perf_counter() - t0
    bc_rate, bc_miss = _eval_weights_dr(_extract_actor_weights(model), n_shots=300, seed=777)
    print(
        f"[Asama 1] Warm-Start BC ({len(obs_ds)} ornek, {bc_elapsed:.1f}s) -> "
        f"MSE={actor_loss:.6f}, CriticMSE={critic_loss:.2f}, DR={bc_rate:.1f}% ({bc_miss:.2f}cm)"
    )

    # Asama 2: Domain randomization altinda SB3 PPO ince ayar
    t1 = time.perf_counter()
    ckpt_cb = _BestPolicyCheckpointCallback(eval_freq=4096)
    model.learn(total_timesteps=total_timesteps, callback=ckpt_cb, progress_bar=False)
    ppo_elapsed = time.perf_counter() - t1

    if ckpt_cb.best_weights:
        _restore_actor_weights(model, ckpt_cb.best_weights)

    weights = _extract_actor_weights(model)
    model.save(str(save_path))
    _save_weights_to_npz(weights, npz_path)
    max_diff = _verify_sb3_numpy_parity(model, weights)
    print(
        f"[Asama 2] PPO egitimi {ppo_elapsed:.1f}s icinde tamamlandi -> "
        f"En iyi DR={ckpt_cb.best_score[0]:.1f}% ({-ckpt_cb.best_score[1]:.2f}cm)"
    )
    print(f"[Kontrol] SB3 vs NumPy max fark = {max_diff:.2e} (< 1e-4)")

    # 200 rastgele atista hizli dogrulama (sifir RK4)
    val_rate, val_miss = _eval_weights_dr(weights, n_shots=200, seed=1000)
    print("=" * 68)
    print(f"DOGRULAMA SONUCU: %{val_rate:.1f} BASKET | ORT SAPMA: {val_miss:.2f} cm")
    print("=" * 68)
    return {"basket_rate_pct": val_rate, "mean_miss_cm": val_miss, "max_parity_diff": max_diff}


if __name__ == "__main__":
    steps = 61440
    if len(sys.argv) > 1:
        try:
            steps = int(sys.argv[1])
        except ValueError:
            pass
    train_ballistic_agent(total_timesteps=steps)
