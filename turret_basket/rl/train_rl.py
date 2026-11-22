r"""
================================================================================
BASKET CHALLENGE: 2. MODEL - FIZIK + REZIDUEL PPO BALISTIK EGITIMI (TRAIN RL)
================================================================================
Bu betik; karesel hava direncli RK4 fizik tabani uzerinde calisan gercek
Stable-Baselines3 PPO (Proximal Policy Optimization) reziduel balistik ajanini
egitir, aktor agirliklarini hafif NumPy MLP formatina (.npz) aktarir ve
200 rastgele atista basket basari oranini dogrular.

KULLANIM:
  .\venv\Scripts\python.exe turret_basket/rl/train_rl.py [adim_sayisi]
================================================================================
"""

import sys
import time
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from turret_basket.rl.cup_env import (
    BallisticBasketEnv,
    RESIDUAL_SPEED_SPAN_MPS,
    RESIDUAL_TILT_SPAN_DEG,
)


def _export_sb3_ppo_to_npz(model: PPO, npz_path: Path):
    """SB3 PPO aktor agini (2-64-64-2 Tanh MLP) bagimsiz NumPy .npz dosyasina aktarir."""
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
        policy_type=np.array("residual_ppo"),
        res_tilt_span=np.array(RESIDUAL_TILT_SPAN_DEG, dtype=np.float32),
        res_speed_span=np.array(RESIDUAL_SPEED_SPAN_MPS, dtype=np.float32),
    )
    return w1, b1, w2, b2, w3, b3


def train_ballistic_agent(
    total_timesteps: int = 20480,
    model_save_name: str = "cup_ballistic_policy",
):
    output_dir = Path(__file__).resolve().parent / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"{model_save_name}.zip"
    npz_path = output_dir / f"{model_save_name}.npz"

    print("=" * 65)
    print("BASKET CHALLENGE: 2. MODEL (KARESEL RK4 + GERCEK REZIDUEL PPO)")
    print(f"Egitim Adimi        : {total_timesteps:,} atis")
    print(f"Hedef Model Dosyasi : {save_path}")
    print(f"NumPy MLP Dosyasi   : {npz_path}")
    print("=" * 65)

    torch.set_num_threads(2)
    env = DummyVecEnv([lambda: BallisticBasketEnv(domain_randomization=True)])

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=lambda progress: max(3e-5, 3e-4 * progress),
        n_steps=512,
        batch_size=64,
        n_epochs=8,
        gamma=0.0,  # Tek adimlik kontekstuel bandit (episodic ballistics)
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.001,
        policy_kwargs={
            "net_arch": {"pi": [64, 64], "vf": [64, 64]},
            "activation_fn": torch.nn.Tanh,
            "log_std_init": -1.5,
        },
        seed=42,
        verbose=0,
        device="cpu",
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    elapsed = time.perf_counter() - t0

    model.save(str(save_path))
    w1, b1, w2, b2, w3, b3 = _export_sb3_ppo_to_npz(model, npz_path)
    print(f"[OK] PPO egitimi {elapsed:.1f} s icinde tamamlandi -> {npz_path.name}")

    # 200 rastgele atista bagimsiz NumPy MLP + RK4 dogrulamasi
    test_env = BallisticBasketEnv(domain_randomization=True)
    baskets = 0
    total_shots = 200
    miss_list = []

    for ep in range(total_shots):
        obs, _ = test_env.reset(seed=1000 + ep)
        h1 = np.tanh(np.dot(w1, obs) + b1)
        h2 = np.tanh(np.dot(w2, h1) + b2)
        action = np.clip(np.dot(w3, h2) + b3, -1.0, 1.0)
        _, _, _, _, step_info = test_env.step(action)
        miss_list.append(step_info["miss_dist_m"])
        if step_info["basket"]:
            baskets += 1

    success_rate = (baskets / total_shots) * 100.0
    print("=" * 65)
    print(
        f"DOGRULAMA SONUCU: {baskets}/{total_shots} BASKET (%{success_rate:.1f}) | "
        f"ORT SAPMA: {np.mean(miss_list) * 100:.2f} cm"
    )
    print("=" * 65)
    return success_rate


if __name__ == "__main__":
    steps = 20480
    if len(sys.argv) > 1:
        try:
            steps = int(sys.argv[1])
        except ValueError:
            pass
    train_ballistic_agent(total_timesteps=steps)
