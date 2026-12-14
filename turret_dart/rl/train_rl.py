r"""
================================================================================
DART CHALLENGE: 2. MODEL - 4-ATISLIK SAF PPO BALISTIK EGITIMI (TRAIN RL)
================================================================================
Bu betik; tam 3B karesel hava direncli ve gizli yan ruzgarli 4-atislik
BallisticDartEnv ortaminda:
  1. Cevrimdisi RK4 + 2B adaptif ogretmen verisi ile aktor agini on-egitir
     (Supervised Warm-Start),
  2. Deger agini (Critic) Monte-Carlo getirileriyle hizalar,
  3. Stable-Baselines3 PPO (gamma=0.95, 8 -> 128 -> 128 -> 3 Tanh MLP) ile
     tam domain randomization altinda 4-atislik episodik ince ayar yapar,
  4. Agirliklari bagimsiz NumPy MLP formatina (dart_ballistic_policy.npz)
     aktarir ve SB3 deterministik ciktisi ile < 1e-4 esitligini dogrular.

KULLANIM:
  .\venv\Scripts\python.exe turret_dart/rl/train_rl.py [adim_sayisi]
================================================================================
"""

import math
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from turret_dart.config import CONFIG
from turret_dart.rl.dart_env import BallisticDartEnv, solve_rk4_dart_trajectory


def _numpy_mlp_forward(
    obs: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
) -> np.ndarray:
    """Bagimsiz 8 -> H -> H -> 3 Tanh NumPy ileri yayilimi."""
    h1 = np.tanh(obs @ w1.T + b1)
    h2 = np.tanh(h1 @ w2.T + b2)
    return np.clip(h2 @ w3.T + b3, -1.0, 1.0)


def _export_sb3_ppo_to_npz(model: PPO, npz_path: Path):
    """SB3 PPO aktor agini bagimsiz NumPy .npz dosyasina aktarir."""
    pi_net = model.policy.mlp_extractor.policy_net
    act_net = model.policy.action_net

    w1 = pi_net[0].weight.detach().cpu().numpy().astype(np.float32)
    b1 = pi_net[0].bias.detach().cpu().numpy().astype(np.float32)
    w2 = pi_net[2].weight.detach().cpu().numpy().astype(np.float32)
    b2 = pi_net[2].bias.detach().cpu().numpy().astype(np.float32)
    w3 = act_net.weight.detach().cpu().numpy().astype(np.float32)
    b3 = act_net.bias.detach().cpu().numpy().astype(np.float32)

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
        pan_trim_max_deg=np.array(CONFIG.rl.pan_trim_max_deg, dtype=np.float32),
    )
    return w1, b1, w2, b2, w3, b3


def _solve_nominal_tilt_deg(dist_m: float, delta_z_m: float, speed_mps: float) -> float:
    """Cevrimdisi RK4 ikili arama ile nominal atis acisini hesaplar (yalnizca egitim ogretmeni)."""
    lo = float(CONFIG.rl.tilt_offset_min_deg)
    hi = float(CONFIG.rl.tilt_offset_max_deg)
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        y_end, *_ = solve_rk4_dart_trajectory(
            dist_m=dist_m,
            v0=speed_mps,
            theta_launch_rad=math.radians(mid),
            target_rel_y=delta_z_m,
            dt=0.001,
        )
        if y_end < delta_z_m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _tilt_to_act(tilt_deg: float) -> float:
    lo = float(CONFIG.rl.tilt_offset_min_deg)
    hi = float(CONFIG.rl.tilt_offset_max_deg)
    return float(np.clip(2.0 * (tilt_deg - lo) / (hi - lo) - 1.0, -1.0, 1.0))


def _act_to_tilt(act0: float) -> float:
    lo = float(CONFIG.rl.tilt_offset_min_deg)
    hi = float(CONFIG.rl.tilt_offset_max_deg)
    return float(lo + 0.5 * (act0 + 1.0) * (hi - lo))


def _speed_to_act(speed_mps: float) -> float:
    lo = float(CONFIG.rl.speed_min_mps)
    hi = float(CONFIG.rl.speed_max_mps)
    return float(np.clip(2.0 * (speed_mps - lo) / (hi - lo) - 1.0, -1.0, 1.0))


def _pan_to_act(pan_deg: float) -> float:
    lo = float(CONFIG.rl.pan_trim_min_deg)
    hi = float(CONFIG.rl.pan_trim_max_deg)
    return float(np.clip(2.0 * (pan_deg - lo) / (hi - lo) - 1.0, -1.0, 1.0))


def _act_to_pan(act2: float) -> float:
    lo = float(CONFIG.rl.pan_trim_min_deg)
    hi = float(CONFIG.rl.pan_trim_max_deg)
    return float(lo + 0.5 * (act2 + 1.0) * (hi - lo))


def _generate_teacher_dataset(
    n_episodes: int = 8000,
    teacher_speed_mps: float = 11.8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cevrimdisi 4-atislik ogretmen yorungeleri ile durum-eylem veri seti olusturur.
    Atis 0 icin kesin RK4 nominal egim, Atis 1..3 icin optimal tek-adimli 2B
    hata geri besleme guncellemesi uretilir.
    """
    env = BallisticDartEnv(domain_randomization=True)
    obs_list = []
    act_list = []
    act_speed_nom = _speed_to_act(teacher_speed_mps)

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        dist_m = env.board_distance_m
        delta_z_m = env.board_height_offset_m

        # Atis 0: kor nominal RK4 cozumu
        nom_tilt = _solve_nominal_tilt_deg(dist_m, delta_z_m, teacher_speed_mps)
        act = np.array([_tilt_to_act(nom_tilt), act_speed_nom, 0.0], dtype=np.float32)

        for shot_idx in range(4):
            obs_list.append(obs.copy())
            act_list.append(act.copy())
            next_obs, _, terminated, _, info = env.step(act)
            if terminated:
                break

            # Sonraki atis icin 2B geri besleme ogretmeni (yalnizca gozlemlenen olcum hatasi)
            prev_tilt = _act_to_tilt(float(act[0]))
            prev_pan = _act_to_pan(float(act[2]))
            meas_dx = float(info["meas_dx_m"])
            meas_dz = float(info["meas_dz_m"])

            gain = 0.92 if shot_idx == 0 else (0.78 if shot_idx == 1 else 0.65)
            corr_tilt_deg = math.degrees(math.atan2(meas_dz, max(0.5, dist_m)))
            corr_pan_deg = math.degrees(math.atan2(meas_dx, max(0.5, dist_m)))

            next_tilt = prev_tilt - gain * corr_tilt_deg
            next_pan = prev_pan - gain * corr_pan_deg

            act = np.array(
                [
                    _tilt_to_act(next_tilt),
                    act_speed_nom,
                    _pan_to_act(next_pan),
                ],
                dtype=np.float32,
            )
            obs = next_obs

    # Ek genisletme: rastgele off-policy onceki hata ve aksiyon ciftleriyle genelleme guclendir
    rng = np.random.default_rng(seed + 99999)
    n_aug = n_episodes * 2
    for _ in range(n_aug):
        dist_m = float(rng.uniform(1.05, 3.00))
        delta_z_m = float(rng.uniform(-0.42, 0.42))
        shot_idx = int(rng.integers(1, 4))
        prev_dx = float(rng.uniform(-0.22, 0.22))
        prev_dz = float(rng.uniform(-0.22, 0.22))
        nom_tilt = _solve_nominal_tilt_deg(dist_m, delta_z_m, teacher_speed_mps)
        prev_tilt = float(np.clip(nom_tilt + rng.uniform(-3.0, 3.0), CONFIG.rl.tilt_offset_min_deg, CONFIG.rl.tilt_offset_max_deg))
        prev_pan = float(rng.uniform(-8.0, 8.0))
        prev_spd = float(rng.uniform(9.5, 12.0))

        prev_act_tilt = _tilt_to_act(prev_tilt)
        prev_act_spd = _speed_to_act(prev_spd)
        prev_act_pan = _pan_to_act(prev_pan)

        o = np.array(
            [
                np.clip((dist_m - 2.0) / 1.05, -1.0, 1.0),
                np.clip(delta_z_m / 0.45, -1.0, 1.0),
                np.clip((shot_idx / 3.0) * 2.0 - 1.0, -1.0, 1.0),
                np.clip(prev_dx / 0.25, -1.0, 1.0),
                np.clip(prev_dz / 0.25, -1.0, 1.0),
                prev_act_tilt,
                prev_act_spd,
                prev_act_pan,
            ],
            dtype=np.float32,
        )
        gain = 0.90 if shot_idx == 1 else (0.78 if shot_idx == 2 else 0.65)
        tgt_tilt = prev_tilt - gain * math.degrees(math.atan2(prev_dz, dist_m))
        tgt_pan = prev_pan - gain * math.degrees(math.atan2(prev_dx, dist_m))
        a = np.array([_tilt_to_act(tgt_tilt), act_speed_nom, _pan_to_act(tgt_pan)], dtype=np.float32)
        obs_list.append(o)
        act_list.append(a)

    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


def _warm_start_actor(model: PPO, obs_data: np.ndarray, act_data: np.ndarray, epochs: int = 120):
    """SB3 PPO aktor katmanlarini (8 -> H -> H -> 3 Tanh) ogretmen verisiyle on-egitir."""
    pi_net = model.policy.mlp_extractor.policy_net
    act_net = model.policy.action_net
    params = list(pi_net.parameters()) + list(act_net.parameters())
    optimizer = torch.optim.Adam(params, lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    loss_fn = nn.MSELoss()

    x_t = torch.from_numpy(obs_data)
    y_t = torch.from_numpy(act_data)
    n = x_t.shape[0]
    batch_size = 512

    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            pred = act_net(pi_net(x_t[idx]))
            loss = loss_fn(pred, y_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()


def _warm_start_critic(model: PPO, n_episodes: int = 2000, gamma: float = 0.95, seed: int = 777):
    """PPO ince ayari oncesinde deger agini (Critic) aktorun gercek getirilerine hizalar."""
    env = BallisticDartEnv(domain_randomization=True)
    obs_buf = []
    ret_buf = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_obs = []
        ep_rew = []
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            ep_obs.append(obs.copy())
            obs, rew, term, trunc, _ = env.step(action)
            ep_rew.append(float(rew))
            done = term or trunc
        g_ret = 0.0
        ep_ret = [0.0] * len(ep_rew)
        for i in range(len(ep_rew) - 1, -1, -1):
            g_ret = ep_rew[i] + gamma * g_ret
            ep_ret[i] = g_ret
        obs_buf.extend(ep_obs)
        ret_buf.extend(ep_ret)

    vf_net = model.policy.mlp_extractor.value_net
    val_head = model.policy.value_net
    params = list(vf_net.parameters()) + list(val_head.parameters())
    opt = torch.optim.Adam(params, lr=2e-3)
    loss_fn = nn.MSELoss()

    x_t = torch.from_numpy(np.asarray(obs_buf, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(ret_buf, dtype=np.float32)).unsqueeze(-1)
    n = x_t.shape[0]
    for _ in range(40):
        perm = torch.randperm(n)
        for start in range(0, n, 512):
            idx = perm[start : start + 512]
            pred = val_head(vf_net(x_t[idx]))
            loss = loss_fn(pred, y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


def _evaluate_numpy_policy(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
    n_episodes: int = 200,
    seed_offset: int = 5000,
) -> dict:
    """Egitilen bagimsiz NumPy agini 4-atislik rastgele episode'larda olcer."""
    env = BallisticDartEnv(domain_randomization=True)
    s1_bull, s24_bull = 0, 0
    s1_errs, s24_errs, all_scores = [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        while not done:
            act = _numpy_mlp_forward(obs, w1, b1, w2, b2, w3, b3)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
            all_scores.append(info["score"])
            if info["shot_idx"] == 0:
                s1_errs.append(info["miss_dist_m"])
                if info["bullseye"]:
                    s1_bull += 1
            else:
                s24_errs.append(info["miss_dist_m"])
                if info["bullseye"]:
                    s24_bull += 1
    return {
        "shot1_bullseye_pct": 100.0 * s1_bull / max(1, n_episodes),
        "shots24_bullseye_pct": 100.0 * s24_bull / max(1, n_episodes * 3),
        "mean_score": float(np.mean(all_scores)),
        "shot1_err_cm": float(np.mean(s1_errs) * 100.0),
        "shots24_err_cm": float(np.mean(s24_errs) * 100.0),
    }


def train_ballistic_agent(
    total_timesteps: int = 65536,
    model_save_name: str = "dart_ballistic_policy",
):
    output_dir = Path(__file__).resolve().parent / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"{model_save_name}.zip"
    npz_path = output_dir / f"{model_save_name}.npz"

    print("=" * 72, flush=True)
    print("DART CHALLENGE: 2. MODEL (4-ATISLIK 3B SAF PPO BALISTIK EGITIMI)", flush=True)
    print(f"PPO Ince Ayar Adimi : {total_timesteps:,} atis", flush=True)
    print(f"SB3 Kayit Dosyasi   : {save_path}", flush=True)
    print(f"NumPy MLP Dosyasi   : {npz_path}", flush=True)
    print("=" * 72, flush=True)

    torch.set_num_threads(4)
    vec_env = DummyVecEnv([lambda: BallisticDartEnv(domain_randomization=True) for _ in range(4)])

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=lambda progress: max(3e-6, 3e-5 * progress),
        n_steps=1024,
        batch_size=256,
        n_epochs=6,
        gamma=0.95,
        gae_lambda=0.95,
        clip_range=0.15,
        ent_coef=0.0002,
        policy_kwargs={
            "net_arch": {"pi": [128, 128], "vf": [128, 128]},
            "activation_fn": torch.nn.Tanh,
            "log_std_init": -2.6,
        },
        seed=42,
        verbose=0,
        device="cpu",
    )

    t0 = time.perf_counter()
    obs_data, act_data = _generate_teacher_dataset(n_episodes=6000, teacher_speed_mps=11.8, seed=42)
    _warm_start_actor(model, obs_data, act_data, epochs=120)
    _warm_start_critic(model, n_episodes=1500, gamma=0.95, seed=777)
    t_ws = time.perf_counter() - t0
    print(f"[STAGE 1] Warm-start (BC + Critic hizalama) {t_ws:.1f} s icinde tamamlandi.", flush=True)

    w1, b1, w2, b2, w3, b3 = _export_sb3_ppo_to_npz(model, npz_path)
    ws_metrics = _evaluate_numpy_policy(w1, b1, w2, b2, w3, b3, n_episodes=200, seed_offset=20000)
    print(
        f"[WARM-START] S1 Bull: {ws_metrics['shot1_bullseye_pct']:.1f}% ({ws_metrics['shot1_err_cm']:.2f} cm) | "
        f"S2-4 Bull: {ws_metrics['shots24_bullseye_pct']:.1f}% ({ws_metrics['shots24_err_cm']:.2f} cm) | "
        f"Score: {ws_metrics['mean_score']:.2f}",
        flush=True,
    )

    t_ppo_start = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    t_ppo = time.perf_counter() - t_ppo_start

    model.save(str(save_path))
    w1, b1, w2, b2, w3, b3 = _export_sb3_ppo_to_npz(model, npz_path)
    print(f"[STAGE 2] SB3 PPO ince ayari {t_ppo:.1f} s icinde tamamlandi -> {npz_path.name}", flush=True)

    # SB3 ile NumPy MLP cikti esitligi (< 1e-4) dogrulamasi
    rng = np.random.default_rng(123)
    max_diff = 0.0
    for _ in range(50):
        test_obs = rng.uniform(-1.0, 1.0, size=(CONFIG.rl.obs_dim,)).astype(np.float32)
        sb3_act, _ = model.predict(test_obs, deterministic=True)
        sb3_act = np.clip(sb3_act, -1.0, 1.0)
        np_act = _numpy_mlp_forward(test_obs, w1, b1, w2, b2, w3, b3)
        diff = float(np.max(np.abs(sb3_act - np_act)))
        if diff > max_diff:
            max_diff = diff
    if max_diff >= 1e-4:
        raise AssertionError(f"SB3 vs NumPy MLP parity hatasi: max_diff={max_diff:.6e} >= 1e-4")
    print(f"[PARITY] SB3 vs NumPy MLP max mutlak fark: {max_diff:.2e} (< 1e-4 OK)", flush=True)

    ppo_metrics = _evaluate_numpy_policy(w1, b1, w2, b2, w3, b3, n_episodes=200, seed_offset=20000)
    print("=" * 72, flush=True)
    print(
        f"[FINAL PPO] S1 Bull: {ppo_metrics['shot1_bullseye_pct']:.1f}% ({ppo_metrics['shot1_err_cm']:.2f} cm) | "
        f"S2-4 Bull: {ppo_metrics['shots24_bullseye_pct']:.1f}% ({ppo_metrics['shots24_err_cm']:.2f} cm) | "
        f"Score: {ppo_metrics['mean_score']:.2f}",
        flush=True,
    )
    print("=" * 72, flush=True)
    return ppo_metrics


if __name__ == "__main__":
    steps = 65536
    if len(sys.argv) > 1:
        try:
            steps = int(sys.argv[1])
        except ValueError:
            pass
    train_ballistic_agent(total_timesteps=steps)
