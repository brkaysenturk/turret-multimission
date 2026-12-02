"""PPO politika agirliklarini SB3'ten bagimsiz NumPy artifact'ina aktarir.

Kullanim:
    python analysis/controllers/rl/export_rl_policy.py turret_fcs/rl/models/turret_ppo_v14.zip
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from turret_fcs.rl.symmetric_policy import extract_equivariant_weights  # noqa: E402
from turret_fcs.rl_controller import _NumpyPolicy  # noqa: E402


def export(model_path: Path, symmetric: bool = True) -> Path:
    model = PPO.load(str(model_path), device="cpu")
    policy = model.policy
    obs_dim = int(policy.observation_space.shape[0])
    out = model_path.with_name(model_path.stem + "_policy.npz")

    if hasattr(policy.mlp_extractor, "pan_branch"):
        weights = extract_equivariant_weights(policy)
        np.savez_compressed(out, **weights)
        actor_obs_dim = int(weights["obs_dim"][0])
        np_pol = _NumpyPolicy(out, target_obs_dim=actor_obs_dim)
        rng = np.random.RandomState(0)
        obs_full = rng.uniform(-1.0, 1.0, size=(16, obs_dim)).astype(np.float32)
        expected, _ = model.predict(obs_full, deterministic=True)
        got = np.stack(
            [np_pol.predict(row[:actor_obs_dim], deterministic=True)[0] for row in obs_full],
            axis=0,
        )
        max_err = float(np.max(np.abs(got - np.clip(expected, -1.0, 1.0))))
        if obs_dim > actor_obs_dim:
            obs_perm = obs_full.copy()
            obs_perm[:, actor_obs_dim:] = rng.uniform(-2.0, 2.0, size=(16, obs_dim - actor_obs_dim)).astype(np.float32)
            expected_perm, _ = model.predict(obs_perm, deterministic=True)
            leak = float(np.max(np.abs(expected - expected_perm)))
            if leak > 1e-6:
                raise SystemExit(f"Privileged critic actor'a siziyor (leak={leak:.3e})")
        print(
            f"[OK] {out} ({out.stat().st_size} bytes), arch=equivariant_film_v1, "
            f"obs_dim={actor_obs_dim} (train={obs_dim}), symmetric=True, max forward error={max_err:.3e}"
        )
        if max_err > 1e-4:
            raise SystemExit("Equivariant NumPy forward pass SB3 ile uyusmuyor")
        return out

    net = policy.mlp_extractor.policy_net
    weights = {
        "w1": net[0].weight.detach().cpu().numpy().astype(np.float32),
        "b1": net[0].bias.detach().cpu().numpy().astype(np.float32),
        "w2": net[2].weight.detach().cpu().numpy().astype(np.float32),
        "b2": net[2].bias.detach().cpu().numpy().astype(np.float32),
        "w3": policy.action_net.weight.detach().cpu().numpy().astype(np.float32),
        "b3": policy.action_net.bias.detach().cpu().numpy().astype(np.float32),
        "obs_dim": np.array([obs_dim], dtype=np.int32),
        "act_dim": np.array([policy.action_space.shape[0]], dtype=np.int32),
        "symmetric": np.array(bool(symmetric)),
    }
    np.savez_compressed(out, **weights)

    # Dogrulama: Ham NumPy ileri gecisi SB3 deterministic cikisiyla ayni olmali.
    obs = np.random.RandomState(0).uniform(-1.0, 1.0, size=(16, obs_dim)).astype(np.float32)
    expected, _ = model.predict(obs, deterministic=True)
    got = np.tanh(np.tanh(obs @ weights["w1"].T + weights["b1"]) @ weights["w2"].T + weights["b2"])
    got = got @ weights["w3"].T + weights["b3"]
    got = np.clip(got, -1.0, 1.0)
    max_err = float(np.max(np.abs(got - expected)))
    print(f"[OK] {out} ({out.stat().st_size} bytes), obs_dim={obs_dim}, symmetric={symmetric}, max forward error={max_err:.3e}")
    if max_err > 1e-4:
        raise SystemExit("NumPy forward pass SB3 ile uyusmuyor")
    return out


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("turret_fcs/rl/models/rl_v2-1.zip")
    export(path)
