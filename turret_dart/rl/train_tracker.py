"""
================================================================================
DART CHALLENGE: 1. MODEL - 21-D 0-WRAPPER TAKIP + RL ATESLEME EGITIMI (CAPSPPO)
================================================================================
`DartTrackerEnv` (21-D ham gozlem + 9-D Privileged Critic, statik tahta +
dairesel donen dilim yorungeleri + 3-D `[pan_cmd, tilt_cmd, fire_raw]` eylemi)
uzerinde:
  1. Asama (Warm-Start BC): Pan/Tilt aktor dallari, Klein-4 simetrili
     Fire Trigger MLP basligi (`21-64-64-1` Tanh) ve 30-D kritik ilklendirme,
  2. Asama (CAPSPPO RL): `SymmetricTurretFirePolicy` (`hidden_dim=96`,
     `vf_hidden_dim=256`, `actor_obs_dim=21`) uzerinde uzamsal + zamansal
     puruzsuzluk (`L_S`, `L_T`) ile 0-wrapper ince ayar
yaparak `dart_tracker_policy.zip` + `dart_tracker_policy.npz`
(`arch="equivariant_film_v1"`, `has_fire_head=True`) olarak disa aktarir.

KULLANIM:
  .\\venv\\Scripts\\python.exe turret_dart/rl/train_tracker.py --timesteps 220000
================================================================================
"""

from __future__ import annotations

import argparse
import json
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

from turret_core.models import DEFAULT_TRACKER_POLICY_PATH  # noqa: E402
from turret_core.rl_tracker import StaticRLTrackerBase  # noqa: E402
from turret_core.static_tracker_scoring import (  # noqa: E402
    STATIC_TRACKER_SCENARIO_DURATION_S,
    score_static_tracker_arrays,
)
from turret_dart.config import CONFIG as DART_CONFIG  # noqa: E402
from turret_dart.rl.dart_tracker_env import DartTrackerEnv  # noqa: E402
from turret_dart.rl.optimize_dart_tracker import StaticDartboardSimulator  # noqa: E402
from turret_fcs.rl.symmetric_policy import (  # noqa: E402
    CAPSPPO,
    SymmetricMlpExtractor,
    SymmetricTurretPolicy,
    extract_equivariant_weights,
)
from turret_fcs.rl_controller import (  # noqa: E402
    _NumpyPolicy,
    make_axis_symmetry_masks,
)

LEGACY_PARAMS_PATH = Path(__file__).resolve().parent / "models" / "dart_tracker_params.json"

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


class SymmetricFireMlpExtractor(SymmetricMlpExtractor):
    """21-D esvaryant Pan/Tilt dallarina ek olarak ham 21-D gozlemi Fire basligina iletir."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 96,
        vf_hidden_dim: int = 256,
        actor_obs_dim: int | None = 21,
    ):
        super().__init__(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            vf_hidden_dim=vf_hidden_dim,
            actor_obs_dim=actor_obs_dim,
        )
        self.hidden_dim = int(hidden_dim)
        self.latent_dim_pi = 2 * self.hidden_dim + self.actor_obs_dim

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        obs_actor = features[:, : self.actor_obs_dim]
        x_pan = obs_actor.index_select(1, self.pan_idx)
        x_tilt = obs_actor.index_select(1, self.tilt_idx)
        dist = obs_actor[:, self.dist_idx : self.dist_idx + 1]
        return torch.cat(
            [self.pan_branch(x_pan, dist), self.tilt_branch(x_tilt, dist), obs_actor],
            dim=-1,
        )


class DecoupledOddFireActionHead(nn.Module):
    """Tek Pan/Tilt basliklari + Klein-4 simetrisi degismez 21-64-64-1 Fire Trigger basligi."""

    def __init__(self, hidden_dim: int = 96, obs_dim: int = 21, fire_hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.obs_dim = int(obs_dim)
        self.fire_hidden_dim = int(fire_hidden_dim)

        self.pan_head = nn.Linear(self.hidden_dim, 1, bias=False)
        self.tilt_head = nn.Linear(self.hidden_dim, 1, bias=False)
        self.fire_mlp = nn.Sequential(
            nn.Linear(self.obs_dim, self.fire_hidden_dim),
            nn.Tanh(),
            nn.Linear(self.fire_hidden_dim, self.fire_hidden_dim),
            nn.Tanh(),
            nn.Linear(self.fire_hidden_dim, 1),
        )
        m_p, m_t, m_pt = make_axis_symmetry_masks(self.obs_dim)
        self.register_buffer("m_p", torch.from_numpy(m_p), persistent=False)
        self.register_buffer("m_t", torch.from_numpy(m_t), persistent=False)
        self.register_buffer("m_pt", torch.from_numpy(m_pt), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.pan_head.weight, gain=0.01)
        nn.init.orthogonal_(self.tilt_head.weight, gain=0.01)
        for i, mod in enumerate(self.fire_mlp):
            if isinstance(mod, nn.Linear):
                gain = 0.01 if i == len(self.fire_mlp) - 1 else math.sqrt(2.0)
                nn.init.orthogonal_(mod.weight, gain=gain)
                nn.init.zeros_(mod.bias)

    def forward(self, latent_pi: torch.Tensor) -> torch.Tensor:
        h_pan = latent_pi[:, : self.hidden_dim]
        h_tilt = latent_pi[:, self.hidden_dim : 2 * self.hidden_dim]
        obs_21 = latent_pi[:, 2 * self.hidden_dim : 2 * self.hidden_dim + self.obs_dim]

        f00 = self.fire_mlp(obs_21)
        f10 = self.fire_mlp(obs_21 * self.m_p)
        f01 = self.fire_mlp(obs_21 * self.m_t)
        f11 = self.fire_mlp(obs_21 * self.m_pt)
        fire_logit = 0.25 * (f00 + f10 + f01 + f11)
        return torch.cat([self.pan_head(h_pan), self.tilt_head(h_tilt), fire_logit], dim=-1)


class SymmetricTurretFirePolicy(SymmetricTurretPolicy):
    """21-D esvaryant Pan/Tilt + Klein-4 degismez Fire Trigger PPO politikasi."""

    def __init__(
        self,
        *args: Any,
        hidden_dim: int = 96,
        vf_hidden_dim: int = 256,
        actor_obs_dim: int | None = 21,
        fire_hidden_dim: int = 64,
        **kwargs: Any,
    ):
        self.fire_hidden_dim = int(fire_hidden_dim)
        super().__init__(
            *args,
            hidden_dim=hidden_dim,
            vf_hidden_dim=vf_hidden_dim,
            actor_obs_dim=actor_obs_dim,
            **kwargs,
        )

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = SymmetricFireMlpExtractor(
            self.features_dim,
            hidden_dim=self.hidden_dim,
            vf_hidden_dim=self.vf_hidden_dim,
            actor_obs_dim=self.actor_obs_dim,
        )

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = DecoupledOddFireActionHead(
            hidden_dim=self.hidden_dim,
            obs_dim=self.mlp_extractor.actor_obs_dim,
            fire_hidden_dim=self.fire_hidden_dim,
        ).to(self.device)
        if hasattr(self, "log_std") and self.log_std.shape[0] >= 3:
            with torch.no_grad():
                self.log_std.data[2] = -1.25
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )


def extract_dart_tracker_weights(policy: SymmetricTurretFirePolicy) -> dict[str, np.ndarray]:
    """SymmetricTurretFirePolicy agirliklarini NumPy .npz sozlugune aktarir."""
    weights = extract_equivariant_weights(policy)
    weights["act_dim"] = np.array([2], dtype=np.int32)

    head: DecoupledOddFireActionHead = policy.action_net

    def _arr(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy().astype(np.float32)

    weights.update(
        {
            "has_fire_head": np.array(True),
            "fire_w1": _arr(head.fire_mlp[0].weight),
            "fire_b1": _arr(head.fire_mlp[0].bias),
            "fire_w2": _arr(head.fire_mlp[2].weight),
            "fire_b2": _arr(head.fire_mlp[2].bias),
            "fire_w3": _arr(head.fire_mlp[4].weight),
            "fire_b3": _arr(head.fire_mlp[4].bias),
            "fire_threshold": np.array(0.5, dtype=np.float32),
        }
    )
    return weights


def make_cosine_lr(base_lr: float, floor_lr: float = 5e-6):
    """Kosinus ogrenme orani programi olusturur."""
    base = float(base_lr)
    floor = min(float(floor_lr), base)

    def _sched(progress_remaining: float) -> float:
        p = max(0.0, min(1.0, float(progress_remaining)))
        return floor + 0.5 * (base - floor) * (1.0 + math.cos(math.pi * (1.0 - p)))

    return _sched


def _make_static_dart_tracker(
    model_path: str | Path,
    params_path: str | Path | None = None,
    params: dict | None = None,
    zero_wrapper: bool = True,
) -> StaticRLTrackerBase:
    """Dart optik modeliyle StaticRLTrackerBase ornegi olusturur."""
    return StaticRLTrackerBase(
        model_path=str(model_path),
        params_path=str(params_path) if params_path is not None else None,
        params=params,
        zero_wrapper=zero_wrapper,
        compute_fx=DART_CONFIG.camera.compute_fx,
        compute_fy=DART_CONFIG.camera.compute_fy,
    )


def _collect_warmstart_rollouts(
    n_episodes: int = 440,
    seed: int = 202,
    lead_aware: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DartTrackerEnv uzerinde statik + donen hedef BC veri seti (pan, tilt, fire_target) toplar."""
    teacher_params: dict[str, float] = {}
    if LEGACY_PARAMS_PATH.exists():
        teacher_params = dict(json.loads(LEGACY_PARAMS_PATH.read_text(encoding="utf-8")))
    teacher_params["in_flight_damping"] = 1.13
    teacher_params["deadband_pan_deg"] = 0.070
    teacher_params["deadband_tilt_deg"] = 0.070

    static_teacher = _make_static_dart_tracker(
        model_path=DEFAULT_TRACKER_POLICY_PATH,
        params=teacher_params,
        zero_wrapper=False,
    )
    spin_params = dict(teacher_params)
    spin_params["in_flight_damping"] = 1.05
    spin_teacher = _make_static_dart_tracker(
        model_path=DEFAULT_TRACKER_POLICY_PATH,
        params=spin_params,
        zero_wrapper=False,
    )

    env = DartTrackerEnv(
        enable_randomization=True,
        max_steps=135,
        spin_prob=0.42 if lead_aware else 0.0,
        fire_reward_weight=0.0,
        pixel_quant=True,
        delay_range_s=(0.094, 0.130),
        ema_range=(0.74, 0.92),
        ode_tau_range_s=(0.003, 0.012),
        omega_range=(0.35, 1.15) if lead_aware else (0.45, 1.40),
        lead_aware=lead_aware,
        static_overshoot_tol_deg=0.05 if lead_aware else 0.005,
        static_overshoot_weight=0.50 if lead_aware else 1.50,
    )
    obs_buf: list[np.ndarray] = []
    act_buf: list[np.ndarray] = []
    ret_buf: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        is_spin = env.trajectory_type == "circular_spin"
        teacher = spin_teacher if is_spin else static_teacher
        teacher.reset()
        ep_obs: list[np.ndarray] = []
        ep_act: list[np.ndarray] = []
        ep_rew: list[float] = []

        max_p = float(env.max_step_pan_deg)
        max_t = float(env.max_step_tilt_deg)

        done = False
        while not done:
            if is_spin and lead_aware:
                ep_l, et_l = env._lead_target_err_deg()
                t_fl = float(np.clip(env._spin_cz / max(4.0, env.nominal_dart_speed_mps), 0.08, 0.28))
                ang_l = env._spin_omega * (env.step_count * env.dt + t_fl) + env._spin_phase
                vx_l = -env._spin_r * env._spin_omega * math.sin(ang_l)
                vy_l = env._spin_r * env._spin_omega * math.cos(ang_l)
                lx_l = env._spin_cx + env._spin_r * math.cos(ang_l)
                ly_l = env._spin_cy + env._spin_r * math.sin(ang_l)
                lz_l = max(0.1, float(env._spin_cz))
                r_sq = lx_l * lx_l + lz_l * lz_l
                omega_pan_dps = math.degrees((vx_l * lz_l) / max(0.01, r_sq))
                omega_tilt_dps = math.degrees((vy_l * math.hypot(lx_l, lz_l)) / max(0.01, r_sq + ly_l * ly_l))
                d_pan = 0.28 * ep_l + omega_pan_dps * env.dt
                d_tilt = 0.24 * et_l + omega_tilt_dps * env.dt
            else:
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
            pan_norm = float(np.clip(d_pan / max(1e-6, max_p), -1.0, 1.0))
            tilt_norm = float(np.clip(d_tilt / max(1e-6, max_t), -1.0, 1.0))

            # Adim oncesi gercek hata ve hizdan ates penceresi ogretmen etiketi
            ep_err_p, ep_err_t = env._true_err_deg()
            ep_slip = math.hypot(
                (ep_err_p - env._prev_true_err_deg[0]) / max(1e-4, env.dt),
                (ep_err_t - env._prev_true_err_deg[1]) / max(1e-4, env.dt),
            )
            # Ilk adimda prev_true_err_deg = err0 oldugundan ilk adimda 0; settle sonrasi gercek pencere
            valid_pre = env._is_valid_fire_window(ep_err_p, ep_err_t, ep_slip)
            fire_target = 0.85 if valid_pre else -0.85

            act_step = np.array([pan_norm, tilt_norm, fire_target], dtype=np.float32)
            ep_obs.append(obs.copy())
            obs, rew, term, trunc, info = env.step(act_step)
            # Adim sonrasi gercek pencere ile etiketi guncelle
            post_fire = 0.85 if info["is_valid_fire_window"] else -0.85
            ep_act.append(np.array([pan_norm, tilt_norm, post_fire], dtype=np.float32))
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
    actor_epochs: int = 200,
    critic_epochs: int = 220,
    batch_size: int = 512,
) -> tuple[float, float, float]:
    """Pan/Tilt dallari, Fire Trigger MLP ve Critic aglarini BC ile ilklendirir."""
    policy: SymmetricTurretFirePolicy = model.policy
    ext: SymmetricFireMlpExtractor = policy.mlp_extractor
    head: DecoupledOddFireActionHead = policy.action_net
    vf_head = policy.value_net

    x_all = torch.from_numpy(obs_data)
    y_pt_all = torch.from_numpy(act_data[:, :2])
    y_fire_logit_all = torch.from_numpy(act_data[:, 2:3])
    y_fire_bin_all = (y_fire_logit_all > 0.0).float()
    y_ret_all = torch.from_numpy(ret_data).unsqueeze(-1)
    n_samples = len(x_all)

    n_pos = float(torch.sum(y_fire_bin_all).item())
    n_neg = max(1.0, float(n_samples) - n_pos)
    pos_weight = torch.tensor([min(6.0, max(1.0, n_neg / max(1.0, n_pos)))], dtype=torch.float32)

    actor_params = (
        list(ext.pan_branch.parameters())
        + list(ext.tilt_branch.parameters())
        + list(head.pan_head.parameters())
        + list(head.tilt_head.parameters())
    )
    act_opt = torch.optim.Adam(actor_params, lr=3e-3)
    act_sched = torch.optim.lr_scheduler.CosineAnnealingLR(act_opt, T_max=actor_epochs, eta_min=3e-5)

    fire_params = list(head.fire_mlp.parameters())
    fire_opt = torch.optim.Adam(fire_params, lr=2.5e-3, weight_decay=1e-4)
    fire_sched = torch.optim.lr_scheduler.CosineAnnealingLR(fire_opt, T_max=actor_epochs, eta_min=3e-5)

    huber = nn.SmoothL1Loss(beta=0.015)
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    policy.set_training_mode(True)
    actor_loss = 0.0
    fire_loss = 0.0
    for _ in range(actor_epochs):
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        ep_floss = 0.0
        batches = 0
        for s in range(0, n_samples, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_all[idx]
            yb_pt = y_pt_all[idx]
            yb_fbin = y_fire_bin_all[idx]
            yb_flog = y_fire_logit_all[idx]

            act_opt.zero_grad()
            fire_opt.zero_grad()
            latent = ext.forward_actor(xb)
            pred = head(latent)
            loss_pt = huber(pred[:, :2], yb_pt) + 0.25 * mse(pred[:, :2], yb_pt)
            loss_fire = bce(pred[:, 2:3], yb_fbin) + 0.20 * mse(pred[:, 2:3], yb_flog)
            (loss_pt + loss_fire).backward()
            torch.nn.utils.clip_grad_norm_(actor_params + fire_params, 1.0)
            act_opt.step()
            fire_opt.step()

            ep_loss += float(loss_pt.item())
            ep_floss += float(loss_fire.item())
            batches += 1
        act_sched.step()
        fire_sched.step()
        actor_loss = ep_loss / max(1, batches)
        fire_loss = ep_floss / max(1, batches)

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
    return actor_loss, fire_loss, critic_loss


def _run_offline_static_6dist(
    tracker: StaticRLTrackerBase,
    alpha_det: float = 1.0,
    quant_px: bool = False,
    delay_frames: int = 3,
) -> tuple[float, list[dict[str, Any]]]:
    """6-mesafe dart simulatorunu ham veya Webots EMA dedektor moduyla kosturur."""
    sim = StaticDartboardSimulator()
    w_costs: list[float] = []
    metrics_list: list[dict[str, Any]] = []
    d_idx = max(1, int(delay_frames)) + 1
    for board_x, board_y, dur_s, weight in VAL_DIST_SCENARIOS:
        if alpha_det >= 0.999 and not quant_px and delay_frames == 3:
            w_cost, m = sim.run_scenario(
                board_x=board_x,
                board_y=board_y,
                tracker=tracker,  # type: ignore[arg-type]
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
                tp = math.degrees(math.atan2(board_x, board_y))
                tt = math.degrees(math.atan2(sim.board_z - sim.turret_z, board_y))
                ep, et = tp - ap, tt - at
                px = sim.cx0 + math.tan(math.radians(ep)) * sim.fx
                py = sim.cy0 - math.tan(math.radians(et)) * sim.fy
                if sm is None:
                    sm = (px, py)
                else:
                    sm = (alpha_det * px + (1.0 - alpha_det) * sm[0], alpha_det * py + (1.0 - alpha_det) * sm[1])
                px_q, py_q = (float(round(sm[0])), float(round(sm[1]))) if quant_px else sm
                hist.append((px_q, py_q, board_y, ep, et))
                dpx, dpy, ddist, dep, det = hist[-d_idx] if len(hist) >= d_idx else hist[0]
                dp, dt_s, lcand = tracker.compute(dpx, dpy, sim.cx0, sim.cy0, sim.cam_w, sim.cam_h, ddist, 0.032)
                cp = float(np.clip(cp + dp, -75.0, 75.0))
                ct = float(np.clip(ct + dt_s, -25.0, 35.0))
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


def _run_offline_spin_suite(
    tracker: StaticRLTrackerBase,
    n_episodes: int = 12,
    lead_aware: bool = False,
) -> dict[str, float]:
    """Ulasilabilir donen dart dilimi senaryolarinda takip RMS + RL FIRE=1 dogrulugunu olcer."""
    env = DartTrackerEnv(
        enable_randomization=False,
        max_steps=135,
        lock_tol_deg=0.78 if lead_aware else 0.92,
        stable_vel_dps=4.5 if lead_aware else 4.0,
        pixel_quant=True,
        omega_range=(0.35, 1.15) if lead_aware else (0.45, 1.25),
        lead_aware=lead_aware,
    )
    rms_list: list[float] = []
    lead_rms_list: list[float] = []
    lock_pcts: list[float] = []
    first_fire_hits: list[float] = []
    fire_prec_hits = 0
    fire_total_trig = 0
    episodes_with_window = 0
    episodes_fired = 0

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=900 + ep, options={"trajectory_type": "circular_spin"})
        tracker.reset()
        max_p = float(env.max_step_pan_deg)
        max_t = float(env.max_step_tilt_deg)
        errs: list[float] = []
        lead_errs: list[float] = []
        locked_cnt = 0
        had_valid = False
        first_hit: float | None = None

        for step_idx in range(env.max_steps):
            err_x = float(obs[0])
            err_y = float(obs[1])
            dist_norm = float(obs[12])
            dist_m = env.dist_min_m + 0.5 * (dist_norm + 1.0) * (env.dist_max_m - env.dist_min_m)
            cx = env.center_x + err_x * (env.screen_w / 2.0)
            cy = env.center_y + err_y * (env.screen_h / 2.0)

            d_pan, d_tilt, lcand = tracker.compute(
                cx=cx,
                cy=cy,
                center_x=env.center_x,
                center_y=env.center_y,
                screen_w=env.screen_w,
                screen_h=env.screen_h,
                distance_m=dist_m,
                dt=env.dt,
            )
            trig, _ = tracker.predict_fire()
            act = np.array(
                [
                    np.clip(d_pan / max(1e-6, max_p), -1.0, 1.0),
                    np.clip(d_tilt / max(1e-6, max_t), -1.0, 1.0),
                    1.0 if trig else -1.0,
                ],
                dtype=np.float32,
            )
            obs, _, term, trunc, info = env.step(act)
            if step_idx >= 25:
                errs.append(float(info["err_tot_deg"]))
                lead_errs.append(float(info["lead_err_tot_deg"]))
                if lcand or float(info["lead_err_tot_deg"] if lead_aware else info["err_tot_deg"]) <= env.lock_tol_deg:
                    locked_cnt += 1
            if info["is_valid_fire_window"]:
                had_valid = True
            if trig:
                fire_total_trig += 1
                if info["is_valid_fire_window"]:
                    fire_prec_hits += 1
                if first_hit is None and step_idx >= env.settle_grace_steps:
                    first_hit = 1.0 if info["is_valid_fire_window"] else 0.0
            if term or trunc:
                break

        if had_valid:
            episodes_with_window += 1
            if first_hit is not None:
                episodes_fired += 1
                first_fire_hits.append(first_hit)
            else:
                first_fire_hits.append(0.0)
        rms_list.append(float(np.sqrt(np.mean(np.square(errs)))) if errs else 99.0)
        lead_rms_list.append(float(np.sqrt(np.mean(np.square(lead_errs)))) if lead_errs else 99.0)
        lock_pcts.append(100.0 * locked_cnt / max(1, len(errs)))

    env.close()
    fire_acc = 100.0 * float(np.mean(first_fire_hits)) if first_fire_hits else 0.0
    fire_prec = 100.0 * fire_prec_hits / max(1, fire_total_trig) if fire_total_trig > 0 else 0.0
    fire_recall = 100.0 * episodes_fired / max(1, episodes_with_window)
    return {
        "spin_rms": round(float(np.mean(rms_list)), 3),
        "spin_lead_rms": round(float(np.mean(lead_rms_list)), 3),
        "spin_lock": round(float(np.mean(lock_pcts)), 1),
        "spin_fire_acc": round(fire_acc, 1),
        "spin_fire_prec": round(fire_prec, 1),
        "spin_fire_recall": round(fire_recall, 1),
    }


def evaluate_policy_offline(
    policy: SymmetricTurretFirePolicy,
    lead_aware: bool = False,
) -> tuple[float, dict[str, float]]:
    """Verilen politikayi Python 6-mesafe Webots-kalibre statik + donen dilim simulatorunde puanlar."""
    weights = extract_dart_tracker_weights(policy)
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_npz = Path(tmp_d) / "cand_dart.npz"
        np.savez_compressed(tmp_npz, **weights)
        tracker = _make_static_dart_tracker(tmp_npz, zero_wrapper=True)
        rob_raw, m_raw = _run_offline_static_6dist(tracker, alpha_det=1.0, quant_px=False, delay_frames=3)
        rob_ema3, m_ema3 = _run_offline_static_6dist(tracker, alpha_det=0.80, quant_px=True, delay_frames=3)
        rob_ema4, m_ema4 = _run_offline_static_6dist(tracker, alpha_det=0.78, quant_px=True, delay_frames=4)
        spin_m = _run_offline_spin_suite(tracker, n_episodes=12, lead_aware=lead_aware)

    static_cost = 0.25 * rob_raw + 0.35 * rob_ema3 + 0.40 * rob_ema4
    all_m = m_raw + m_ema3 + m_ema4
    mean_over_3 = float(np.mean([m["overshoot_deg"] for m in m_raw + m_ema3]))
    mean_over_4 = float(np.mean([m["overshoot_deg"] for m in m_ema4]))
    mean_over = max(mean_over_3, mean_over_4)
    mean_flip = float(np.mean([m["flip_rate"] for m in all_m]))
    mean_rms = float(np.mean([m["tail_rms"] for m in all_m]))
    mean_lock = float(np.mean([m["tail_lock_pct"] for m in all_m]))
    combined_score = (
        static_cost
        + (120.0 * max(0.0, mean_over - 0.004))
        + (5.0 * max(0.0, mean_flip - 0.05))
    )
    lead_combined_score = (
        2.5 * spin_m["spin_lead_rms"]
        + 0.15 * static_cost
        + 25.0 * max(0.0, mean_over - 0.08)
        + 25.0 * max(0.0, mean_rms - 0.10)
        + 15.0 * max(0.0, mean_flip - 0.15)
        + 2.0 * max(0.0, 99.0 - mean_lock)
    )
    fire_score = (
        10.0 * (1.0 - spin_m["spin_fire_acc"] / 100.0)
        + 8.0 * (1.0 - spin_m["spin_fire_prec"] / 100.0)
        + 6.0 * (1.0 - spin_m["spin_fire_recall"] / 100.0)
    )
    summary = {
        "combined_score": round(combined_score, 3),
        "lead_combined_score": round(lead_combined_score, 3),
        "fire_score": round(fire_score, 3),
        "static_cost": round(static_cost, 3),
        "mean_rms": round(mean_rms, 3),
        "mean_lock": round(mean_lock, 1),
        "mean_over": round(mean_over, 3),
        "mean_flip": round(mean_flip, 2),
        "mean_settle": round(float(np.mean([m["settling_time"] for m in all_m])), 3),
        "mean_jerk": round(float(np.mean([m["cmd_jerk"] for m in all_m])), 4),
        **spin_m,
    }
    return combined_score, summary


class _BestDartTrackerCallback(BaseCallback):
    """Egitim boyunca statik + donen dilim performansini izler ve en iyi agirliklari saklar."""

    def __init__(
        self,
        eval_freq: int = 16_384,
        score_key: str = "combined_score",
        lead_aware: bool = False,
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.eval_freq = int(eval_freq)
        self.score_key = str(score_key)
        self.lead_aware = bool(lead_aware)
        self.best_score = float("inf")
        self.best_state_dict: dict[str, torch.Tensor] | None = None
        self.best_summary: dict[str, float] = {}
        self._last_eval_step = 0

    def _on_training_start(self) -> None:
        _, summary = evaluate_policy_offline(self.model.policy, lead_aware=self.lead_aware)
        score = float(summary[self.score_key])
        self.best_score = score
        self.best_summary = dict(summary)
        self.best_state_dict = {
            k: v.detach().cpu().clone()
            for k, v in self.model.policy.state_dict().items()
        }
        if self.verbose >= 1:
            spin_tag = f"lead_rms={summary['spin_lead_rms']:.3f}" if self.lead_aware else f"spin_rms={summary['spin_rms']:.3f}"
            print(
                f"  [Eval @ 0 ({self.score_key})] {self.score_key}={score:.2f} | st_cost={summary['static_cost']:.2f} "
                f"rms={summary['mean_rms']:.3f} lock={summary['mean_lock']:.1f}% over={summary['mean_over']:.3f} "
                f"flip={summary['mean_flip']:.2f}% | {spin_tag} "
                f"fire_acc={summary['spin_fire_acc']:.1f}% prec={summary['spin_fire_prec']:.1f}% rec={summary['spin_fire_recall']:.1f}%",
                flush=True,
            )

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_eval_step) >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            _, summary = evaluate_policy_offline(self.model.policy, lead_aware=self.lead_aware)
            score = float(summary[self.score_key])
            if score < self.best_score:
                self.best_score = score
                self.best_summary = dict(summary)
                self.best_state_dict = {
                    k: v.detach().cpu().clone()
                    for k, v in self.model.policy.state_dict().items()
                }
            if self.verbose >= 1:
                spin_tag = f"lead_rms={summary['spin_lead_rms']:.3f}" if self.lead_aware else f"spin_rms={summary['spin_rms']:.3f}"
                print(
                    f"  [Eval @ {self.num_timesteps:,}] {self.score_key}={score:.2f} (best={self.best_score:.2f}) | "
                    f"st_cost={summary['static_cost']:.2f} rms={summary['mean_rms']:.3f} "
                    f"lock={summary['mean_lock']:.1f}% over={summary['mean_over']:.3f} "
                    f"flip={summary['mean_flip']:.2f}% | {spin_tag} "
                    f"fire_acc={summary['spin_fire_acc']:.1f}% prec={summary['spin_fire_prec']:.1f}% rec={summary['spin_fire_recall']:.1f}%",
                    flush=True,
                )
        return True


def verify_exported_dart_policy(model: CAPSPPO, npz_path: Path) -> dict[str, float]:
    """SB3 <-> NumPy uyumu (pan/tilt + fire), privileged critic izolasyonu ve Klein-4 simetrisini dogrular."""
    np_pol = _NumpyPolicy(npz_path, target_obs_dim=21)
    tracker = _make_static_dart_tracker(npz_path, zero_wrapper=True)
    if not tracker._has_fire_head:
        raise RuntimeError("Disa aktarilan dart_tracker_policy.npz icinde has_fire_head=True yok!")

    rng = np.random.RandomState(11)
    obs_30 = rng.uniform(-1.0, 1.0, size=(32, 30)).astype(np.float32)

    expected_all, _ = model.predict(obs_30, deterministic=True)
    with torch.no_grad():
        obs_t = torch.as_tensor(obs_30, dtype=torch.float32, device=model.device)
        raw_actor_mean = model._deterministic_actor_mean(obs_t).cpu().numpy()

    got_pt = np.stack([np_pol.predict(row[:21], deterministic=True)[0] for row in obs_30], axis=0)
    max_pt_parity_err = float(np.max(np.abs(got_pt - np.clip(expected_all[:, :2], -1.0, 1.0))))
    if max_pt_parity_err > 1e-4:
        raise RuntimeError(f"SB3 <-> NumPy pan/tilt uyumsuzlugu: {max_pt_parity_err:.3e}")

    m_p, m_t, m_pt = make_axis_symmetry_masks(21)
    fire_logit_errs: list[float] = []
    fire_prob_errs: list[float] = []
    fire_sym_errs: list[float] = []
    for i, row in enumerate(obs_30[:, :21]):
        tracker._last_obs_21 = row.astype(np.float32)
        trig_np, prob_np = tracker.predict_fire()
        logit_np = 0.25 * (
            tracker._eval_fire_mlp(row)
            + tracker._eval_fire_mlp(row * m_p)
            + tracker._eval_fire_mlp(row * m_t)
            + tracker._eval_fire_mlp(row * m_pt)
        )
        logit_sb3 = float(raw_actor_mean[i, 2])
        prob_sb3 = 1.0 / (1.0 + math.exp(-float(np.clip(logit_sb3, -20.0, 20.0))))
        fire_logit_errs.append(abs(logit_np - logit_sb3))
        fire_prob_errs.append(abs(prob_np - prob_sb3))
        if trig_np != (prob_np >= 0.5):
            raise RuntimeError("predict_fire esik karari prob >= 0.5 ile uyusmuyor")

        for mask in (m_p, m_t, m_pt):
            tracker._last_obs_21 = (row * mask).astype(np.float32)
            _, prob_m = tracker.predict_fire()
            fire_sym_errs.append(abs(prob_m - prob_np))

    max_fire_logit_err = max(fire_logit_errs)
    max_fire_prob_err = max(fire_prob_errs)
    max_fire_sym_err = max(fire_sym_errs)
    if max_fire_logit_err > 1e-4 or max_fire_prob_err > 1e-4:
        raise RuntimeError(
            f"SB3 <-> NumPy fire uyumsuzlugu: logit={max_fire_logit_err:.3e}, prob={max_fire_prob_err:.3e}"
        )
    if max_fire_sym_err > 1e-5:
        raise RuntimeError(f"Fire Klein-4 degismezlik hatasi: {max_fire_sym_err:.3e}")

    obs_perm = obs_30.copy()
    obs_perm[:, 21:] = rng.uniform(-2.0, 2.0, size=(32, 9)).astype(np.float32)
    expected_perm, _ = model.predict(obs_perm, deterministic=True)
    priv_leak = float(np.max(np.abs(expected_all - expected_perm)))
    if priv_leak > 1e-6:
        raise RuntimeError(f"Privileged critic actor sizintisi: {priv_leak:.3e}")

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
        raise RuntimeError(f"Pan/Tilt simetri hatasi: {max_sym_err:.3e}")

    zero_out, _ = np_pol.predict(np.zeros(21, dtype=np.float32), deterministic=True)
    zero_norm = float(np.max(np.abs(zero_out)))
    if zero_norm > 1e-6:
        raise RuntimeError(f"Sifir hatada pan/tilt cikis sifir degil: {zero_norm:.3e}")

    return {
        "max_pt_parity_err": max_pt_parity_err,
        "max_fire_logit_err": max_fire_logit_err,
        "max_fire_prob_err": max_fire_prob_err,
        "priv_leak": priv_leak,
        "max_sym_err": max_sym_err,
        "max_fire_sym_err": max_fire_sym_err,
        "zero_norm": zero_norm,
    }


def _refresh_fire_head_and_critic_bc(
    model: CAPSPPO,
    n_episodes: int = 240,
    seed: int = 707,
    lead_aware: bool = False,
    lock_tol_deg: float | None = None,
    stable_vel_dps: float | None = None,
    pure_spin: bool = False,
) -> tuple[float, float]:
    """Dondurulmus Asama 2a Pan/Tilt politikasinin gercek yorungeleri uzerinde Fire + Critic BC yeniler."""
    policy: SymmetricTurretFirePolicy = model.policy
    ext: SymmetricFireMlpExtractor = policy.mlp_extractor
    head: DecoupledOddFireActionHead = policy.action_net
    vf_head = policy.value_net

    weights = extract_dart_tracker_weights(policy)
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_npz = Path(tmp_d) / "frozen_pt.npz"
        np.savez_compressed(tmp_npz, **weights)
        frozen_tracker = _make_static_dart_tracker(tmp_npz, zero_wrapper=True)

        eff_lock_tol = float(lock_tol_deg) if lock_tol_deg is not None else (0.55 if lead_aware else 0.88)
        eff_stable_vel = float(stable_vel_dps) if stable_vel_dps is not None else (4.2 if lead_aware else 3.8)
        eff_spin_prob = 1.0 if pure_spin else (0.70 if lead_aware else 0.65)
        eff_omega = (0.25, 1.20) if pure_spin else ((0.35, 1.15) if lead_aware else (0.45, 1.25))

        env = DartTrackerEnv(
            enable_randomization=True,
            max_steps=135,
            lock_tol_deg=eff_lock_tol,
            stable_vel_dps=eff_stable_vel,
            spin_prob=eff_spin_prob,
            fire_reward_weight=1.0,
            pixel_quant=True,
            omega_range=eff_omega,
            lead_aware=lead_aware,
        )
        obs_buf: list[np.ndarray] = []
        fire_buf: list[float] = []
        ret_buf: list[float] = []

        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed + ep)
            frozen_tracker.reset()
            max_p = float(env.max_step_pan_deg)
            max_t = float(env.max_step_tilt_deg)
            ep_obs: list[np.ndarray] = []
            ep_fire: list[float] = []
            ep_rew: list[float] = []
            done = False
            while not done:
                err_x, err_y = float(obs[0]), float(obs[1])
                dist_norm = float(obs[12])
                dist_m = env.dist_min_m + 0.5 * (dist_norm + 1.0) * (env.dist_max_m - env.dist_min_m)
                cx = env.center_x + err_x * (env.screen_w / 2.0)
                cy = env.center_y + err_y * (env.screen_h / 2.0)
                dp, dt_s, _ = frozen_tracker.compute(
                    cx=cx, cy=cy, center_x=env.center_x, center_y=env.center_y,
                    screen_w=env.screen_w, screen_h=env.screen_h, distance_m=dist_m, dt=env.dt,
                )
                act = np.array(
                    [
                        np.clip(dp / max(1e-6, max_p), -1.0, 1.0),
                        np.clip(dt_s / max(1e-6, max_t), -1.0, 1.0),
                        -0.5,
                    ],
                    dtype=np.float32,
                )
                ep_obs.append(obs.copy())
                obs, rew, term, trunc, info = env.step(act)
                ep_fire.append(0.90 if info["is_valid_fire_window"] else -0.90)
                ep_rew.append(float(rew))
                done = bool(term or trunc)

            g = 0.0
            ep_ret = [0.0] * len(ep_rew)
            for i in range(len(ep_rew) - 1, -1, -1):
                g = ep_rew[i] + 0.99 * g
                ep_ret[i] = g
            obs_buf.extend(ep_obs)
            fire_buf.extend(ep_fire)
            ret_buf.extend(ep_ret)
        env.close()

    x_all = torch.from_numpy(np.asarray(obs_buf, dtype=np.float32))
    y_flog = torch.from_numpy(np.asarray(fire_buf, dtype=np.float32)).unsqueeze(-1)
    y_fbin = (y_flog > 0.0).float()
    y_ret = torch.from_numpy(np.asarray(ret_buf, dtype=np.float32)).unsqueeze(-1)
    n_samples = len(x_all)
    n_pos = float(torch.sum(y_fbin).item())
    n_neg = max(1.0, float(n_samples) - n_pos)
    pos_w = torch.tensor([min(6.0, max(1.0, n_neg / max(1.0, n_pos)))], dtype=torch.float32)

    fire_opt = torch.optim.Adam(head.fire_mlp.parameters(), lr=2.5e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    mse = nn.MSELoss()
    policy.set_training_mode(True)
    floss = 0.0
    for _ in range(120):
        perm = torch.randperm(n_samples)
        tot, nb = 0.0, 0
        for s in range(0, n_samples, 512):
            idx = perm[s : s + 512]
            fire_opt.zero_grad()
            with torch.no_grad():
                lat = ext.forward_actor(x_all[idx])
            pred_f = head(lat)[:, 2:3]
            loss = bce(pred_f, y_fbin[idx]) + 0.20 * mse(pred_f, y_flog[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.fire_mlp.parameters(), 1.0)
            fire_opt.step()
            tot += float(loss.item())
            nb += 1
        floss = tot / max(1, nb)

    c_params = list(ext.value_net.parameters()) + list(vf_head.parameters())
    vf_opt = torch.optim.Adam(c_params, lr=3e-3)
    vloss = 0.0
    for _ in range(140):
        perm = torch.randperm(n_samples)
        tot, nb = 0.0, 0
        for s in range(0, n_samples, 512):
            idx = perm[s : s + 512]
            vf_opt.zero_grad()
            v_pred = vf_head(ext.forward_critic(x_all[idx]))
            loss_v = mse(v_pred, y_ret[idx])
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(c_params, 1.0)
            vf_opt.step()
            tot += float(loss_v.item())
            nb += 1
        vloss = tot / max(1, nb)
    policy.set_training_mode(False)
    return floss, vloss


def train_dart_tracker(
    timesteps: int = 200_000,
    seed: int = 42,
    n_envs: int = 8,
    threads: int = 4,
    learning_rate: float = 2.8e-5,
    caps_s: float = 0.08,
    caps_t: float = 0.20,
    hinge_tol_deg: float = 0.045,
    lambda_u: float = 0.030,
    mu_du: float = 0.40,
    l1_u: float = 0.012,
    l1_du: float = 0.025,
    progress_gain: float = 1.55,
    precision_gain: float = 0.55,
    ent_coef: float = 0.0001,
    bc_episodes: int = 440,
    output_stem: str = "dart_tracker_policy",
    fire_only: bool = False,
    lead_aware: bool = False,
    spin_prob: float | None = None,
) -> dict[str, Any]:
    """21-D 0-wrapper + Fire Trigger Dart takip modelini egitir ve kaydeder."""
    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    zip_path = models_dir / f"{output_stem}.zip"
    npz_path = models_dir / f"{output_stem}.npz"

    torch.set_num_threads(max(1, int(threads)))
    torch.manual_seed(int(seed))
    n_envs = max(1, int(n_envs))

    eff_spin_prob = (0.40 if lead_aware else 0.0) if spin_prob is None else float(spin_prob)
    eff_lr = 4.5e-5 if (lead_aware and abs(learning_rate - 2.8e-5) < 1e-9) else float(learning_rate)
    eff_caps_s = 0.05 if (lead_aware and abs(caps_s - 0.08) < 1e-9) else float(caps_s)
    eff_caps_t = 0.12 if (lead_aware and abs(caps_t - 0.20) < 1e-9) else float(caps_t)
    eff_log_std = -2.35 if lead_aware else -2.9

    def _make_env_stage_a():
        return Monitor(
            DartTrackerEnv(
                hinge_tol_deg=hinge_tol_deg,
                lambda_u=lambda_u,
                mu_du=mu_du,
                l1_u=l1_u,
                l1_du=l1_du,
                progress_gain=progress_gain,
                precision_gain=precision_gain,
                spin_prob=eff_spin_prob,
                fire_reward_weight=0.0,
                pixel_quant=True,
                delay_range_s=(0.094, 0.130),
                ema_range=(0.74, 0.92),
                ode_tau_range_s=(0.003, 0.012),
                omega_range=(0.35, 1.15) if lead_aware else (0.45, 1.40),
                lead_aware=lead_aware,
                static_overshoot_tol_deg=0.05 if lead_aware else 0.005,
                static_overshoot_weight=0.50 if lead_aware else 1.50,
            )
        )

    vec_env = DummyVecEnv([_make_env_stage_a for _ in range(n_envs)])
    model = CAPSPPO(
        policy=SymmetricTurretFirePolicy,
        env=vec_env,
        learning_rate=make_cosine_lr(eff_lr, floor_lr=5e-6),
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
        caps_lambda_s=eff_caps_s,
        caps_lambda_t=eff_caps_t,
        policy_kwargs={
            "hidden_dim": 96,
            "vf_hidden_dim": 256,
            "actor_obs_dim": 21,
            "fire_hidden_dim": 64,
            "log_std_init": eff_log_std,
        },
    )

    print("=" * 92)
    print(
        f"DART POLICY 1 // 21-D 0-WRAPPER + FIRE TRIGGER CAPSPPO (steps={timesteps:,}, seed={seed}, "
        f"caps=({eff_caps_s:.3f},{eff_caps_t:.3f}), hinge={hinge_tol_deg:.3f} deg, lead_aware={lead_aware})"
    )
    print("=" * 92, flush=True)

    t0 = time.perf_counter()
    if fire_only and zip_path.exists():
        from stable_baselines3.common.save_util import load_from_zip_file

        print(f"[Fire-Only] Mevcut model agirliklari yukleniyor (Pan/Tilt sabit): {zip_path.name}", flush=True)
        _, params_dict, _ = load_from_zip_file(str(zip_path), device="cpu")
        model.policy.load_state_dict(params_dict["policy"])
        steps_a = 0
        steps_b = int(timesteps)
        vec_env.close()
    else:
        if bc_episodes > 0:
            t_bc = time.perf_counter()
            obs_ds, act_ds, ret_ds = _collect_warmstart_rollouts(
                n_episodes=bc_episodes,
                seed=seed + 200,
                lead_aware=lead_aware,
            )
            act_loss, fire_loss, vf_loss = _warmstart_policy_bc(model, obs_ds, act_ds, ret_ds)
            print(
                f"[Asama 1] Warm-Start BC ({len(obs_ds):,} adim, {time.perf_counter() - t_bc:.1f}s) -> "
                f"ActorLoss={act_loss:.5f}, FireLoss={fire_loss:.5f}, CriticMSE={vf_loss:.2f}",
                flush=True,
            )

        steps_a = int(round(0.62 * timesteps))
        steps_b = max(0, int(timesteps) - steps_a)

        print(f"[Asama 2a] Ortak CAPSPPO (saf takip, {steps_a:,} adim)...", flush=True)
        for p in model.policy.action_net.fire_mlp.parameters():
            p.requires_grad_(False)
        hook_a = None
        if hasattr(model.policy, "log_std") and model.policy.log_std.shape[0] >= 3:
            with torch.no_grad():
                model.policy.log_std.data[2] = -5.0
            hook_a = model.policy.log_std.register_hook(
                lambda g: g * torch.tensor([1.0, 1.0, 0.0], dtype=g.dtype, device=g.device)
            )
        model.policy.optimizer = model.policy.optimizer_class(
            [p for p in model.policy.parameters() if p.requires_grad],
            lr=eff_lr,
            **model.policy.optimizer_kwargs,
        )
        score_key_a = "lead_combined_score" if lead_aware else "combined_score"
        cb_a = _BestDartTrackerCallback(
            eval_freq=max(10_000, steps_a // 12),
            score_key=score_key_a,
            lead_aware=lead_aware,
            verbose=1,
        )
        model.learn(total_timesteps=steps_a, callback=cb_a, progress_bar=False)
        if hook_a is not None:
            hook_a.remove()
        vec_env.close()

        _, post_a_summary = evaluate_policy_offline(model.policy, lead_aware=lead_aware)
        if cb_a.best_state_dict is not None and cb_a.best_score < float(post_a_summary[score_key_a]):
            model.policy.load_state_dict(cb_a.best_state_dict)
            chosen_score = cb_a.best_score
            chosen_summary = cb_a.best_summary
            print(f"  [2a BEST] {score_key_a}={chosen_score:.2f}, st_cost={chosen_summary['static_cost']:.2f}", flush=True)
        else:
            chosen_score = float(post_a_summary[score_key_a])
            chosen_summary = post_a_summary

    if steps_b > 0:
        print(f"[Asama 2b] RL Fire Trigger CAPSPPO ince ayari ({steps_b:,} adim, Pan/Tilt sabit)...", flush=True)
        for p in model.policy.action_net.fire_mlp.parameters():
            p.requires_grad_(True)
        for mod in (
            model.policy.mlp_extractor.pan_branch,
            model.policy.mlp_extractor.tilt_branch,
            model.policy.action_net.pan_head,
            model.policy.action_net.tilt_head,
        ):
            for p in mod.parameters():
                p.requires_grad_(False)
        f_bc_loss, v_bc_loss = _refresh_fire_head_and_critic_bc(
            model,
            n_episodes=260,
            seed=seed + 500,
            lead_aware=lead_aware,
        )
        print(f"  [2b BC Refresh] FireLoss={f_bc_loss:.5f}, CriticMSE={v_bc_loss:.2f}", flush=True)
        hook_handle = None
        if hasattr(model.policy, "log_std") and model.policy.log_std.shape[0] >= 3:
            with torch.no_grad():
                model.policy.log_std.data[0] = -4.5
                model.policy.log_std.data[1] = -4.5
                model.policy.log_std.data[2] = -1.1
            hook_handle = model.policy.log_std.register_hook(
                lambda g: g * torch.tensor([0.0, 0.0, 1.0], dtype=g.dtype, device=g.device)
            )
        trainable_params = [p for p in model.policy.parameters() if p.requires_grad]
        model.policy.optimizer = model.policy.optimizer_class(
            trainable_params,
            lr=1.0e-4,
            **model.policy.optimizer_kwargs,
        )

        def _make_env_stage_b():
            return Monitor(
                DartTrackerEnv(
                    hinge_tol_deg=hinge_tol_deg,
                    lambda_u=lambda_u,
                    mu_du=mu_du,
                    l1_u=l1_u,
                    l1_du=l1_du,
                    progress_gain=progress_gain,
                    precision_gain=precision_gain,
                    lock_tol_deg=0.55 if lead_aware else 0.88,
                    stable_vel_dps=4.2 if lead_aware else 3.8,
                    spin_prob=0.70 if lead_aware else 0.65,
                    fire_reward_weight=1.0,
                    pixel_quant=True,
                    omega_range=(0.35, 1.15) if lead_aware else (0.45, 1.25),
                    lead_aware=lead_aware,
                )
            )

        vec_env_b = DummyVecEnv([_make_env_stage_b for _ in range(n_envs)])
        model.set_env(vec_env_b)
        model.caps_lambda_s = 0.01
        model.caps_lambda_t = 0.02
        model.learning_rate = make_cosine_lr(1.2e-4, floor_lr=1e-5)
        cb_b = _BestDartTrackerCallback(
            eval_freq=max(7_000, steps_b // 10),
            score_key="fire_score",
            lead_aware=lead_aware,
            verbose=1,
        )
        model.learn(total_timesteps=steps_b, callback=cb_b, reset_num_timesteps=False, progress_bar=False)
        if hook_handle is not None:
            hook_handle.remove()
        vec_env_b.close()

        _, post_b_summary = evaluate_policy_offline(model.policy, lead_aware=lead_aware)
        if cb_b.best_state_dict is not None and cb_b.best_score < float(post_b_summary["fire_score"]):
            model.policy.load_state_dict(cb_b.best_state_dict)
            chosen_score = cb_b.best_score
            chosen_summary = cb_b.best_summary
            print(
                f"  [2b BEST] fire_score={chosen_score:.2f} | fire_acc={chosen_summary['spin_fire_acc']:.1f}% "
                f"prec={chosen_summary['spin_fire_prec']:.1f}% rec={chosen_summary['spin_fire_recall']:.1f}%",
                flush=True,
            )
        else:
            chosen_score = float(post_b_summary["fire_score"])
            chosen_summary = post_b_summary

    elapsed = time.perf_counter() - t0

    # Tum politika parametrelerini cozup tam optimize edici ile kaydet (PPO.load uyumlulugu)
    for p in model.policy.parameters():
        p.requires_grad_(True)
    model.policy.optimizer = model.policy.optimizer_class(
        list(model.policy.parameters()),
        lr=eff_lr,
        **model.policy.optimizer_kwargs,
    )
    model.save(str(zip_path))
    weights = extract_dart_tracker_weights(model.policy)
    np.savez_compressed(npz_path, **weights)
    checks = verify_exported_dart_policy(model, npz_path)

    print(
        f"[OK] {zip_path.name} & {npz_path.name} ({npz_path.stat().st_size} bytes) | "
        f"time={elapsed:.1f}s | pt_par={checks['max_pt_parity_err']:.2e} | "
        f"fire_par={checks['max_fire_prob_err']:.2e} | sym={checks['max_sym_err']:.2e} | "
        f"fire_sym={checks['max_fire_sym_err']:.2e} | zero={checks['zero_norm']:.2e}",
        flush=True,
    )
    return {
        "zip_path": str(zip_path),
        "npz_path": str(npz_path),
        "elapsed_s": elapsed,
        "offline_score": chosen_score,
        "offline_summary": chosen_summary,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dart 21-D 0-wrapper + Fire Trigger CAPSPPO egitimi")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.8e-5)
    parser.add_argument("--caps-s", type=float, default=0.08)
    parser.add_argument("--caps-t", type=float, default=0.20)
    parser.add_argument("--hinge-tol", type=float, default=0.045)
    parser.add_argument("--lambda-u", type=float, default=0.030)
    parser.add_argument("--mu-du", type=float, default=0.40)
    parser.add_argument("--l1-u", type=float, default=0.012)
    parser.add_argument("--l1-du", type=float, default=0.025)
    parser.add_argument("--progress-gain", type=float, default=1.55)
    parser.add_argument("--precision-gain", type=float, default=0.55)
    parser.add_argument("--ent-coef", type=float, default=0.0001)
    parser.add_argument("--bc-episodes", type=int, default=440)
    parser.add_argument("--output-stem", type=str, default="dart_tracker_policy")
    parser.add_argument("--fire-only", action="store_true", help="Mevcut modelin Pan/Tilt dallarini koruyup yalnizca Fire basligini egit")
    parser.add_argument("--lead-aware", action="store_true", help="Donen hedefte sifir-oracle ucus suresi one alimli odul ile tek model egit")
    parser.add_argument("--spin-prob", type=float, default=None, help="Asama 2a icinde donen hedef orani")
    args = parser.parse_args()

    train_dart_tracker(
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
        fire_only=args.fire_only,
        lead_aware=args.lead_aware,
        spin_prob=args.spin_prob,
    )


if __name__ == "__main__":
    main()
