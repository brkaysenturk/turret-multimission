"""
================================================================================
MODUL: YAPISAL OLARAK SIMETRIK TEK-GECISLI PPO POLITIKA AGI (EQUIVARIANT FILM)
================================================================================
Egitim ve cikarimda hicbir harici simetri sarmalayicisina (4-kadran Klein
ortalamasi gibi) ihtiyac duymadan tek ileri geciste:
  - Tam Z_2 x Z_2 eksen simetrisi (sag/sol + yukari/asagi ayna simetrisi),
  - Sifir eksenler-arasi sizma (pan <-> tilt cross-axis leakage = 0.0000),
  - Sifir hatada ve bos gecmiste matematiksel olarak tam 0.0000 cikis
garanti eden ozel Stable-Baselines3 ActorCriticPolicy mimarisi.

Tasarim:
  - Pan ve Tilt dallari tamamen ayrik, bias=False tek-fonksiyon (tanh) bloklaridir.
  - Mesafe (dist_norm, cift/simetrik degisken) her gizli katmana carpimsal FiLM
    kazanc kapisi (1 + 0.5 * tanh(W_g * dist + b_g)) ile girer; boylece tek
    fonksiyon ozelligi f(-x, d) = -f(x, d) matematiksel olarak korunur.
================================================================================
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import explained_variance

PAN_IDX_21 = (0, 2, 4, 6, 8, 10, 13, 15, 17, 19)
TILT_IDX_21 = (1, 3, 5, 7, 9, 11, 14, 16, 18, 20)
DIST_IDX_21 = 12
PAN_IDX_15 = (0, 2, 5, 7, 9, 11, 13)
TILT_IDX_15 = (1, 3, 6, 8, 10, 12, 14)
PAN_IDX_9 = (0, 2, 5, 7)
TILT_IDX_9 = (1, 3, 6, 8)
DIST_IDX = 4


def axis_indices_for_dim(obs_dim: int) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Gozlem boyutuna gore (pan_indices, tilt_indices, dist_idx) dondurur."""
    dim = int(obs_dim)
    if dim == 21:
        return PAN_IDX_21, TILT_IDX_21, DIST_IDX_21
    if dim == 15:
        return PAN_IDX_15, TILT_IDX_15, DIST_IDX
    if dim == 9:
        return PAN_IDX_9, TILT_IDX_9, DIST_IDX
    raise ValueError(f"Desteklenmeyen gozlem boyutu: {obs_dim} (yalnizca 9, 15 veya 21)")


class _AxisEquivariantBranch(nn.Module):
    """Tek eksen icin bias'siz tek-fonksiyon + FiLM mesafe kapili MLP dali."""

    def __init__(self, axis_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(int(axis_dim), int(hidden_dim), bias=False)
        self.fc2 = nn.Linear(int(hidden_dim), int(hidden_dim), bias=False)
        self.g1 = nn.Linear(1, int(hidden_dim), bias=True)
        self.g2 = nn.Linear(1, int(hidden_dim), bias=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.orthogonal_(self.fc2.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.g1.weight)
        nn.init.zeros_(self.g1.bias)
        nn.init.zeros_(self.g2.weight)
        nn.init.zeros_(self.g2.bias)

    def forward(self, x_axis: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        m1 = 1.0 + 0.5 * torch.tanh(self.g1(dist))
        h1 = torch.tanh(self.fc1(x_axis) * m1)
        m2 = 1.0 + 0.5 * torch.tanh(self.g2(dist))
        h2 = torch.tanh(self.fc2(h1) * m2)
        return h2


class DecoupledOddActionHead(nn.Module):
    """Pan ve Tilt gizli vektorlerini ayrik ve bias'siz cikis basliklarina baglar."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.pan_head = nn.Linear(self.hidden_dim, 1, bias=False)
        self.tilt_head = nn.Linear(self.hidden_dim, 1, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.pan_head.weight, gain=0.01)
        nn.init.orthogonal_(self.tilt_head.weight, gain=0.01)

    def forward(self, latent_pi: torch.Tensor) -> torch.Tensor:
        h_pan = latent_pi[:, : self.hidden_dim]
        h_tilt = latent_pi[:, self.hidden_dim :]
        return torch.cat([self.pan_head(h_pan), self.tilt_head(h_tilt)], dim=-1)


class SymmetricMlpExtractor(nn.Module):
    """Yapisal simetrik aktor ve serbest 2-katmanli elestirmen (critic) cikaricisi (Privileged Critic destekli)."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        vf_hidden_dim: int = 128,
        actor_obs_dim: int | None = None,
    ):
        super().__init__()
        inferred_actor_dim = (21 if int(feature_dim) >= 21 else int(feature_dim)) if actor_obs_dim is None else int(actor_obs_dim)
        if inferred_actor_dim > int(feature_dim):
            raise ValueError(f"actor_obs_dim ({inferred_actor_dim}) > feature_dim ({feature_dim})")
        self.actor_obs_dim = inferred_actor_dim
        pan_idx, tilt_idx, dist_idx = axis_indices_for_dim(self.actor_obs_dim)
        self.register_buffer("pan_idx", torch.tensor(pan_idx, dtype=torch.long), persistent=False)
        self.register_buffer("tilt_idx", torch.tensor(tilt_idx, dtype=torch.long), persistent=False)
        self.dist_idx = int(dist_idx)

        self.latent_dim_pi = 2 * int(hidden_dim)
        self.latent_dim_vf = int(vf_hidden_dim)

        self.pan_branch = _AxisEquivariantBranch(len(pan_idx), hidden_dim=int(hidden_dim))
        self.tilt_branch = _AxisEquivariantBranch(len(tilt_idx), hidden_dim=int(hidden_dim))
        self.value_net = nn.Sequential(
            nn.Linear(int(feature_dim), int(vf_hidden_dim)),
            nn.Tanh(),
            nn.Linear(int(vf_hidden_dim), int(vf_hidden_dim)),
            nn.Tanh(),
        )
        for mod in self.value_net:
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(mod.bias)

    def reset_actor_gates(self) -> None:
        self.pan_branch.reset_parameters()
        self.tilt_branch.reset_parameters()

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        x_pan = features.index_select(1, self.pan_idx)
        x_tilt = features.index_select(1, self.tilt_idx)
        dist = features[:, self.dist_idx : self.dist_idx + 1]
        return torch.cat([self.pan_branch(x_pan, dist), self.tilt_branch(x_tilt, dist)], dim=-1)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)


class SymmetricTurretPolicy(ActorCriticPolicy):
    """Egitimden itibaren Z_2 x Z_2 simetrisini yapisal olarak garanti eden PPO politikasi."""

    def __init__(
        self,
        *args: Any,
        hidden_dim: int = 64,
        vf_hidden_dim: int = 128,
        actor_obs_dim: int | None = None,
        **kwargs: Any,
    ):
        self.hidden_dim = int(hidden_dim)
        self.vf_hidden_dim = int(vf_hidden_dim)
        self.actor_obs_dim = None if actor_obs_dim is None else int(actor_obs_dim)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = SymmetricMlpExtractor(
            self.features_dim,
            hidden_dim=self.hidden_dim,
            vf_hidden_dim=self.vf_hidden_dim,
            actor_obs_dim=self.actor_obs_dim,
        )

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        # SB3 ortho_init varsa FiLM kapilarinin sifir ilklendirmesini geri yukle
        self.mlp_extractor.reset_actor_gates()
        self.action_net = DecoupledOddActionHead(self.hidden_dim).to(self.device)
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )


def extract_equivariant_weights(policy: SymmetricTurretPolicy) -> dict[str, np.ndarray]:
    """SymmetricTurretPolicy agirliklarini SB3/torch bagimsiz .npz sozlugune aktarir."""
    ext: SymmetricMlpExtractor = policy.mlp_extractor
    head: DecoupledOddActionHead = policy.action_net
    obs_dim = int(getattr(ext, "actor_obs_dim", policy.observation_space.shape[0]))
    act_dim = int(policy.action_space.shape[0])

    def _arr(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy().astype(np.float32)

    return {
        "arch": np.array("equivariant_film_v1"),
        "obs_dim": np.array([obs_dim], dtype=np.int32),
        "act_dim": np.array([act_dim], dtype=np.int32),
        "symmetric": np.array(True),
        "pan_w1": _arr(ext.pan_branch.fc1.weight),
        "pan_w2": _arr(ext.pan_branch.fc2.weight),
        "pan_w3": _arr(head.pan_head.weight),
        "pan_wg1": _arr(ext.pan_branch.g1.weight),
        "pan_bg1": _arr(ext.pan_branch.g1.bias),
        "pan_wg2": _arr(ext.pan_branch.g2.weight),
        "pan_bg2": _arr(ext.pan_branch.g2.bias),
        "tilt_w1": _arr(ext.tilt_branch.fc1.weight),
        "tilt_w2": _arr(ext.tilt_branch.fc2.weight),
        "tilt_w3": _arr(head.tilt_head.weight),
        "tilt_wg1": _arr(ext.tilt_branch.g1.weight),
        "tilt_bg1": _arr(ext.tilt_branch.g1.bias),
        "tilt_wg2": _arr(ext.tilt_branch.g2.weight),
        "tilt_bg2": _arr(ext.tilt_branch.g2.bias),
    }


class CAPSPPO(PPO):
    """
    CAPS (Conditioning for Action Policy Smoothness, Mysore et al., ICRA 2021)
    duzenlemesi eklenmis PPO alt sinifi:
      - L_S (uzamsal): ||mu(s) - mu(s + eps_yolo)||^2 -> YOLO titresimine bagisiklik
      - L_T (zamansal): ||mu(s_t) - mu(s_{t+1})||^2 -> adimlar arasi puruzsuzluk
    Standart PPO.save()/PPO.load() ile tamamen uyumludur.
    """

    def __init__(
        self,
        *args: Any,
        caps_lambda_s: float = 0.0,
        caps_lambda_t: float = 0.0,
        caps_err_noise_std: float = 0.006,
        caps_derr_noise_std: float = 0.025,
        **kwargs: Any,
    ):
        self.caps_lambda_s = max(0.0, float(caps_lambda_s))
        self.caps_lambda_t = max(0.0, float(caps_lambda_t))
        self.caps_err_noise_std = max(0.0, float(caps_err_noise_std))
        self.caps_derr_noise_std = max(0.0, float(caps_derr_noise_std))
        super().__init__(*args, **kwargs)

    def _deterministic_actor_mean(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        features = self.policy.extract_features(obs_tensor)
        if hasattr(self.policy.mlp_extractor, "forward_actor"):
            latent_pi = self.policy.mlp_extractor.forward_actor(features)
        else:
            latent_pi, _ = self.policy.mlp_extractor(features)
        return self.policy.action_net(latent_pi)

    def train(self) -> None:
        if self.caps_lambda_s <= 0.0 and self.caps_lambda_t <= 0.0:
            return super().train()

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        obs_t0_all = None
        obs_t1_all = None
        if self.caps_lambda_t > 0.0 and getattr(self.rollout_buffer, "observations", None) is not None:
            buf_obs = self.rollout_buffer.observations
            ep_starts = self.rollout_buffer.episode_starts
            if buf_obs.shape[0] > 1:
                valid = ep_starts[1:] < 0.5
                if np.any(valid):
                    obs_t0_all = torch.as_tensor(buf_obs[:-1][valid], dtype=torch.float32, device=self.device)
                    obs_t1_all = torch.as_tensor(buf_obs[1:][valid], dtype=torch.float32, device=self.device)

        entropy_losses, pg_losses, value_losses = [], [], []
        clip_fractions, caps_s_losses, caps_t_losses = [], [], []
        continue_training = True

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fractions.append(torch.mean((torch.abs(ratio - 1) > clip_range).float()).item())

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                entropy_loss = -torch.mean(-log_prob) if entropy is None else -torch.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                use_caps_s = self.caps_lambda_s > 0.0
                use_caps_t = self.caps_lambda_t > 0.0 and obs_t0_all is not None and len(obs_t0_all) > 0
                if use_caps_s or use_caps_t:
                    obs_b = rollout_data.observations
                    bsz = len(obs_b)
                    actor_dim = int(getattr(self.policy.mlp_extractor, "actor_obs_dim", obs_b.shape[1]))
                    cat_parts: list[torch.Tensor] = []
                    if use_caps_s:
                        eps = torch.zeros_like(obs_b)
                        if actor_dim == 21:
                            shared = torch.randn((bsz, 2), device=obs_b.device, dtype=obs_b.dtype) * (0.6 * self.caps_err_noise_std)
                            eps[:, 0:12:2] = shared[:, 0:1]
                            eps[:, 1:12:2] = shared[:, 1:2]
                            eps[:, 0:12] += torch.randn((bsz, 12), device=obs_b.device, dtype=obs_b.dtype) * (0.8 * self.caps_err_noise_std)
                        else:
                            eps[:, 0:2] = torch.randn_like(obs_b[:, 0:2]) * self.caps_err_noise_std
                            eps[:, 2:4] = torch.randn_like(obs_b[:, 2:4]) * self.caps_derr_noise_std
                        cat_parts.extend((obs_b, obs_b + eps))
                    if use_caps_t:
                        idx = torch.randint(0, len(obs_t0_all), (bsz,), device=self.device)
                        cat_parts.extend((obs_t0_all[idx], obs_t1_all[idx]))

                    mu_all = self._deterministic_actor_mean(torch.cat(cat_parts, dim=0))
                    offset = 0
                    if use_caps_s:
                        mu_b = mu_all[offset : offset + bsz]
                        mu_noisy = mu_all[offset + bsz : offset + 2 * bsz]
                        offset += 2 * bsz
                        caps_s = F.mse_loss(mu_b, mu_noisy)
                        loss = loss + self.caps_lambda_s * caps_s
                        caps_s_losses.append(caps_s.item())
                    if use_caps_t:
                        mu_t0 = mu_all[offset : offset + bsz]
                        mu_t1 = mu_all[offset + bsz : offset + 2 * bsz]
                        caps_t = F.mse_loss(mu_t0, mu_t1)
                        loss = loss + self.caps_lambda_t * caps_t
                        caps_t_losses.append(caps_t.item())

                with torch.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = torch.mean((torch.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if caps_s_losses:
            self.logger.record("train/caps_s_loss", float(np.mean(caps_s_losses)))
        if caps_t_losses:
            self.logger.record("train/caps_t_loss", float(np.mean(caps_t_losses)))
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", torch.exp(self.policy.log_std).mean().item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
