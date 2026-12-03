"""
================================================================================
MODUL: RL KONTROLCU (21-D EQUIVARIANT FiLM CAPSPPO, 0-WRAPPER)
================================================================================
Sinif adi RLController'dir. Uretim politikasi `turret_core/models/tracker_policy_v2-1.npz`
ve `rl_v2-1.zip` uzerinden yuklenir; cikarim SB3/torch surumune bagimli degildir.

TASARIM (21-D Equivariant FiLM CAPSPPO + 0-Wrapper):
- Gozlem vektoru: 21 boyutlu ham gecmis [err_t..t-5 (12), dist (1), act_t1..t4 (8)];
  `gear_dir` ve `d_err` EMA sarmalayicisi yoktur.
  (Geriye donuk uyumluluk icin 15-D ve 9-D npz politikalari da otomatik desteklenir.)
- Cikarim, SB3/torch gerektirmeyen tek ileri gecisli `equivariant_film_v1`
  NumPy MLP ile yapilir (4-gecisli Klein sarmalayicisina gerek yoktur).
- Dogustan Eksensel Ayriklik ve Tek-Fonksiyon Simetrisi:
  sifir hatada cikis matematiksel olarak TAM 0.0000'dir, eksenler arasi
  sizinti yoktur ve sag/sol + yukari/asagi kazanclari %100 simetriktir.
- Varsayilan 0-wrapper cikis: soft_deadband_enabled=False,
  cmd_accel=0.0, in_flight_damping=0.0, reversal_damping=1.0 (geriye donuk
  uyumluluk ve ozel gorevler icin istege bagli sarmalayici argumanlari korunur).
================================================================================
"""

from collections import deque
import math
from pathlib import Path
import numpy as np

from turret_core.models import DEFAULT_TRACKER_POLICY_PATH
from .config import CONFIG
from .p_controller import PController


def make_symmetry_sign_mask(obs_dim: int) -> np.ndarray:
    """
    Tek-fonksiyon simetri isaret maskesi:
    dist_norm (21-D'de indeks 12; 9/15-D'de indeks 4) cift/degismez (+1),
    diger tum bilesenler tek (-1).
    """
    dim = int(obs_dim)
    mask = -np.ones(dim, dtype=np.float32)
    dist_idx = 12 if dim == 21 else 4
    if dim > dist_idx:
        mask[dist_idx] = 1.0
    return mask


def make_axis_symmetry_masks(obs_dim: int):
    """
    4-kadran Klein-grubu (Z_2 x Z_2) ayna simetrisi maskeleri:
    (pan_mask, tilt_mask, both_mask).
    Herhangi bir yeniden egitim gerektirmeden tam sag/sol + yukari/asagi simetri
    ve sifir eksenler-arasi sizma (cross-axis leakage = 0.0000) garanti eder.
    """
    dim = int(obs_dim)
    pan_mask = np.ones(dim, dtype=np.float32)
    tilt_mask = np.ones(dim, dtype=np.float32)
    if dim == 21:
        pan_indices = (0, 2, 4, 6, 8, 10, 13, 15, 17, 19)
        tilt_indices = (1, 3, 5, 7, 9, 11, 14, 16, 18, 20)
    else:
        pan_indices = (0, 2, 5, 7, 9, 11, 13)
        tilt_indices = (1, 3, 6, 8, 10, 12, 14)
    for idx in pan_indices:
        if idx < dim:
            pan_mask[idx] = -1.0
    for idx in tilt_indices:
        if idx < dim:
            tilt_mask[idx] = -1.0
    both_mask = pan_mask * tilt_mask
    return pan_mask, tilt_mask, both_mask


def rate_scaled_step_limits(max_step_pan_deg, max_step_tilt_deg, dt,
                            nominal_dt=CONFIG.rl.nominal_dt_s, max_output_deg=None):
    """Kare basi adim limitini dt'ye gore olcekler (egitimle ayni semantik)."""
    dt_safe = PController.normalize_dt(dt)
    scale = dt_safe / max(1e-6, float(nominal_dt))
    cap_pan = float(CONFIG.control.max_output_deg if max_output_deg is None else max_output_deg)
    cap_tilt = float(CONFIG.actuator.max_step_tilt_deg if max_output_deg is None else min(float(max_output_deg), CONFIG.actuator.max_step_tilt_deg))
    pan = min(float(max_step_pan_deg) * scale, cap_pan)
    tilt = min(float(max_step_tilt_deg) * scale, cap_tilt)
    return float(pan), float(tilt), scale


def _axis_indices_for_dim(obs_dim: int) -> tuple[np.ndarray, np.ndarray, int]:
    """SB3/torch bagimsiz eksen indeks dilimlerini dondurur."""
    dim = int(obs_dim)
    if dim == 21:
        return (
            np.array([0, 2, 4, 6, 8, 10, 13, 15, 17, 19], dtype=np.intp),
            np.array([1, 3, 5, 7, 9, 11, 14, 16, 18, 20], dtype=np.intp),
            12,
        )
    if dim == 15:
        return (
            np.array([0, 2, 5, 7, 9, 11, 13], dtype=np.intp),
            np.array([1, 3, 6, 8, 10, 12, 14], dtype=np.intp),
            4,
        )
    if dim == 9:
        return (
            np.array([0, 2, 5, 7], dtype=np.intp),
            np.array([1, 3, 6, 8], dtype=np.intp),
            4,
        )
    raise ValueError(f"Desteklenmeyen gozlem boyutu: {obs_dim}")


class _NumpyPolicy:
    """SB3/torch bagimliligi olmayan NumPy MLP / Equivariant-FiLM cikarimi."""

    def __init__(self, path, target_obs_dim=None):
        data = np.load(path, allow_pickle=False)
        self.arch = str(data["arch"].item()) if "arch" in data else "legacy_mlp"
        loaded_obs_dim = int(data["obs_dim"][0])
        self.act_dim = int(data["act_dim"][0])
        self.symmetric = bool(data["symmetric"].item()) if "symmetric" in data else False

        if self.arch == "equivariant_film_v1":
            self.obs_dim = loaded_obs_dim
            expected_dim = self.obs_dim if target_obs_dim is None else int(target_obs_dim)
            if self.obs_dim not in (9, 15, 21) or self.obs_dim != expected_dim or self.act_dim != 2:
                raise ValueError(
                    f"Desteklenmeyen equivariant npz boyutu: obs={self.obs_dim}, act={self.act_dim}"
                )
            self._pan_idx, self._tilt_idx, self._dist_idx = _axis_indices_for_dim(self.obs_dim)
            self._eq_weights = {}
            for axis_name, axis_idx in (("pan", self._pan_idx), ("tilt", self._tilt_idx)):
                w1 = data[f"{axis_name}_w1"].astype(np.float32)
                w2 = data[f"{axis_name}_w2"].astype(np.float32)
                w3 = data[f"{axis_name}_w3"].astype(np.float32)
                wg1 = data[f"{axis_name}_wg1"].astype(np.float32)
                bg1 = data[f"{axis_name}_bg1"].astype(np.float32)
                wg2 = data[f"{axis_name}_wg2"].astype(np.float32)
                bg2 = data[f"{axis_name}_bg2"].astype(np.float32)
                h = int(w1.shape[0])
                axis_dim = int(len(axis_idx))
                req_shapes = (
                    (w1, (h, axis_dim)),
                    (w2, (h, h)),
                    (w3, (1, h)),
                    (wg1, (h, 1)),
                    (bg1, (h,)),
                    (wg2, (h, 1)),
                    (bg2, (h,)),
                )
                if any(arr.shape != shp or not np.all(np.isfinite(arr)) for arr, shp in req_shapes):
                    raise ValueError(f"equivariant npz {axis_name} katman boyutlari uyumsuz")
                self._eq_weights[axis_name] = (w1, w2, w3, wg1, bg1, wg2, bg2)
            self.symmetric = True
            return

        if self.arch != "legacy_mlp":
            raise ValueError(f"Desteklenmeyen politika mimarisi: {self.arch}")

        self.w1 = data["w1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.w2 = data["w2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        self.w3 = data["w3"].astype(np.float32)
        self.b3 = data["b3"].astype(np.float32)

        # 11-D egitilmis eski modeldeki 0.0 olan hiz sutunlarini (indeks 4 ve 5) kayipsiz dilimle
        if (target_obs_dim in (None, 9)) and loaded_obs_dim == 11 and self.w1.shape[1] == 11:
            self.w1 = np.delete(self.w1, [4, 5], axis=1)
            self.obs_dim = 9
        else:
            self.obs_dim = loaded_obs_dim

        expected_dim = self.obs_dim if target_obs_dim is None else int(target_obs_dim)
        if self.obs_dim not in (9, 15):
            raise ValueError(f"Desteklenmeyen npz gozlem boyutu: {self.obs_dim}")
        hidden1 = int(self.w1.shape[0])
        hidden2 = int(self.w2.shape[0])
        shapes = ((self.w1, (hidden1, self.obs_dim)), (self.b1, (hidden1,)),
                  (self.w2, (hidden2, hidden1)), (self.b2, (hidden2,)),
                  (self.w3, (self.act_dim, hidden2)), (self.b3, (self.act_dim,)))
        if self.obs_dim != expected_dim or any(w.shape != shape or not np.all(np.isfinite(w))
                                               for w, shape in shapes):
            raise ValueError(f"npz katman boyutlari uyumsuz: w1={self.w1.shape}, obs_dim={self.obs_dim}")
        self._pan_mask, self._tilt_mask, self._sign_mask = make_axis_symmetry_masks(self.obs_dim)

    def _forward_raw(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ self.w1.T + self.b1)
        h = np.tanh(h @ self.w2.T + self.b2)
        return np.clip(h @ self.w3.T + self.b3, -1.0, 1.0)

    def _forward_equivariant(self, x: np.ndarray) -> np.ndarray:
        dist = float(x[self._dist_idx])
        out = np.empty(2, dtype=np.float32)
        for ax_pos, (axis_name, axis_idx) in enumerate((("pan", self._pan_idx), ("tilt", self._tilt_idx))):
            w1, w2, w3, wg1, bg1, wg2, bg2 = self._eq_weights[axis_name]
            xa = x[axis_idx]
            m1 = 1.0 + 0.5 * np.tanh(wg1[:, 0] * dist + bg1)
            h1 = np.tanh((xa @ w1.T) * m1)
            m2 = 1.0 + 0.5 * np.tanh(wg2[:, 0] * dist + bg2)
            h2 = np.tanh((h1 @ w2.T) * m2)
            out[ax_pos] = float((h2 @ w3.T)[0])
        return np.clip(out, -1.0, 1.0)

    def predict(self, obs, deterministic=True):
        x = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        if self.arch == "equivariant_film_v1":
            return self._forward_equivariant(x).astype(np.float32), None
        if self.symmetric:
            a00 = self._forward_raw(x)
            a10 = self._forward_raw(x * self._pan_mask) * np.array([-1.0, 1.0], dtype=np.float32)
            a01 = self._forward_raw(x * self._tilt_mask) * np.array([1.0, -1.0], dtype=np.float32)
            a11 = -self._forward_raw(x * self._sign_mask)
            action = np.clip(0.25 * (a00 + a10 + a01 + a11), -1.0, 1.0)
        else:
            action = self._forward_raw(x)
        return action.astype(np.float32), None


class _SymmetricSB3Policy:
    """SB3 .zip modellerine .npz ile %100 esdeger 4-kadran Klein simetrisi uygular (equivariant ise tek gecis)."""

    def __init__(self, sb3_model, obs_dim: int, actor_obs_dim: int | None = None):
        self._model = sb3_model
        self.obs_dim = int(obs_dim)
        self.actor_obs_dim = self.obs_dim if actor_obs_dim is None else int(actor_obs_dim)
        policy = getattr(sb3_model, "policy", None)
        ext = getattr(policy, "mlp_extractor", None)
        self.is_equivariant = hasattr(ext, "pan_branch")
        self.symmetric = True
        self._pan_mask, self._tilt_mask, self._sign_mask = make_axis_symmetry_masks(self.actor_obs_dim)

    def _pad(self, x: np.ndarray) -> np.ndarray:
        if len(x) == self.obs_dim:
            return x
        out = np.zeros(self.obs_dim, dtype=np.float32)
        out[: len(x)] = x
        return out

    def predict(self, obs, deterministic=True):
        x = np.asarray(obs, dtype=np.float32).reshape(self.actor_obs_dim)
        if self.is_equivariant:
            action = np.asarray(self._model.predict(self._pad(x), deterministic=deterministic)[0], dtype=np.float32)
            return np.clip(action, -1.0, 1.0).astype(np.float32), None
        a00 = np.asarray(self._model.predict(self._pad(x), deterministic=deterministic)[0], dtype=np.float32)
        a10 = np.asarray(self._model.predict(self._pad(x * self._pan_mask), deterministic=deterministic)[0], dtype=np.float32) * np.array([-1.0, 1.0], dtype=np.float32)
        a01 = np.asarray(self._model.predict(self._pad(x * self._tilt_mask), deterministic=deterministic)[0], dtype=np.float32) * np.array([1.0, -1.0], dtype=np.float32)
        a11 = -np.asarray(self._model.predict(self._pad(x * self._sign_mask), deterministic=deterministic)[0], dtype=np.float32)
        action = 0.25 * (a00 + a10 + a01 + a11)
        return np.clip(action, -1.0, 1.0).astype(np.float32), None


class RLController:
    """PPO politikasini egitim semantigine sadik calistiran temiz cikarim motoru."""

    OBS_DIM = 15
    ACT_DIM = 2

    def __init__(self, model_path=None, auto_load=True,
                 soft_deadband_enabled=None,
                 reversal_damping=None,
                 deadband_pan_deg=None, deadband_tilt_deg=None,
                 taper_pan_deg=None, taper_tilt_deg=None,
                 cmd_accel_pan_deg_s2=None, cmd_accel_tilt_deg_s2=None,
                 asymmetric_braking=CONFIG.control.asymmetric_braking,
                 in_flight_damping=None,
                 d_err_ema_alpha=CONFIG.rl.d_err_ema_alpha,
                 dist_min_m=None, dist_max_m=None):
        R = CONFIG.rl
        soft_deadband_enabled = (
            R.soft_deadband_enabled if soft_deadband_enabled is None else soft_deadband_enabled
        )
        reversal_damping = R.reversal_damping if reversal_damping is None else reversal_damping
        taper_pan_deg = R.taper_pan_deg if taper_pan_deg is None else taper_pan_deg
        taper_tilt_deg = R.taper_tilt_deg if taper_tilt_deg is None else taper_tilt_deg
        in_flight_damping = R.in_flight_damping if in_flight_damping is None else in_flight_damping
        cmd_accel_pan_deg_s2 = (
            R.cmd_accel_pan_deg_s2 if cmd_accel_pan_deg_s2 is None else cmd_accel_pan_deg_s2
        )
        cmd_accel_tilt_deg_s2 = (
            R.cmd_accel_tilt_deg_s2 if cmd_accel_tilt_deg_s2 is None else cmd_accel_tilt_deg_s2
        )
        dist_min_m = R.dist_min_m if dist_min_m is None else dist_min_m
        dist_max_m = R.dist_max_m if dist_max_m is None else dist_max_m
        if model_path is None:
            model_path = DEFAULT_TRACKER_POLICY_PATH
        self.model_path = Path(model_path)
        self.model = None
        self.is_loaded = False
        self.policy_format = None
        self.load_error = None
        self.active_obs_dim = self.OBS_DIM
        if auto_load:
            self.load_model()

        self.d_err_ema_alpha = float(d_err_ema_alpha)
        self.max_step_pan_deg = CONFIG.actuator.max_step_pan_deg
        self.max_step_tilt_deg = CONFIG.actuator.max_step_tilt_deg
        self.backlash_deg = float(CONFIG.actuator.backlash_deg)
        self.servo_deadband_deg = float(CONFIG.actuator.servo_deadband_deg)
        self.servo_tau = float(CONFIG.mount.servo_tau)
        self.dist_min_m = float(dist_min_m)
        self.dist_max_m = float(dist_max_m)

        self.last_err = np.zeros(2, dtype=np.float32)
        self.d_err_filt = np.zeros(2, dtype=np.float32)
        self.err_history = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(6)],
            maxlen=6,
        )
        self.act_history = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(4)],
            maxlen=4,
        )
        self.act_hist_1 = np.zeros(2, dtype=np.float32)
        self.act_hist_2 = np.zeros(2, dtype=np.float32)
        self.gear_dir_pan = 0.0
        self.gear_dir_tilt = 0.0
        self._bl_cmd_pan = 0.0
        self._bl_cmd_tilt = 0.0
        self._bl_lag_pan = 0.0
        self._bl_lag_tilt = 0.0
        self._bl_out_pan = 0.0
        self._bl_out_tilt = 0.0
        self.has_prev_target = False
        self.last_action = np.zeros(2, dtype=np.float32)
        self.prev_policy_action = np.zeros(2, dtype=np.float32)
        self._pending_policy_action = np.zeros(2, dtype=np.float32)
        self._in_deadband = False
        self.soft_deadband_enabled = bool(soft_deadband_enabled)
        self.asymmetric_braking = bool(asymmetric_braking)
        self.in_flight_damping = max(0.0, float(in_flight_damping))
        self.reversal_damping = float(np.clip(float(reversal_damping), 0.0, 1.0))
        self.reversal_hold_frames = int(getattr(CONFIG.rl, 'reversal_hold_frames', 2))
        self._reversal_timer = np.zeros(self.ACT_DIM, dtype=int)

        self.deadband_pan_deg = (
            float(deadband_pan_deg) if deadband_pan_deg is not None
            else float(CONFIG.rl.deadband_pan_deg)
        )
        self.deadband_tilt_deg = (
            float(deadband_tilt_deg) if deadband_tilt_deg is not None
            else float(CONFIG.rl.deadband_tilt_deg)
        )
        self.taper_pan_deg = max(0.0, float(taper_pan_deg))
        self.taper_tilt_deg = max(0.0, float(taper_tilt_deg))
        self.cmd_accel_pan_deg_s2 = float(cmd_accel_pan_deg_s2)
        self.cmd_accel_tilt_deg_s2 = float(cmd_accel_tilt_deg_s2)
        self.command_speed_pan_deg_s = 0.0
        self.command_speed_tilt_deg_s = 0.0
        self.cmd_hist_pan_1 = 0.0
        self.cmd_hist_pan_2 = 0.0
        self.cmd_hist_pan_3 = 0.0
        self.cmd_hist_tilt_1 = 0.0
        self.cmd_hist_tilt_2 = 0.0
        self.cmd_hist_tilt_3 = 0.0

    def load_model(self):
        """NumPy politikasini (varsa) veya SB3 zip modelini yukler (15-D veya geriye donuk 9-D)."""
        self.model = None
        self.is_loaded = False
        self.policy_format = None
        self.load_error = None
        npz_candidates = [
            self.model_path if self.model_path.suffix == ".npz" else self.model_path.with_name(self.model_path.stem + "_policy.npz"),
            self.model_path.with_suffix(".npz"),
        ]
        if self.model_path.stem == "rl_v2-1" and DEFAULT_TRACKER_POLICY_PATH not in npz_candidates:
            npz_candidates.append(DEFAULT_TRACKER_POLICY_PATH)
        for npz_path in npz_candidates:
            if npz_path.exists():
                try:
                    model = _NumpyPolicy(npz_path, target_obs_dim=None)
                    if model.obs_dim not in (9, 15, 21) or model.act_dim != self.ACT_DIM:
                        raise ValueError(f"npz boyutu uyumsuz: obs={model.obs_dim}, action={model.act_dim}")
                    self.model = model
                    self.active_obs_dim = int(model.obs_dim)
                    self.is_loaded = True
                    self.policy_format = "numpy"
                    self.load_error = None
                    return True
                except Exception as exc:
                    self.load_error = f"npz yuklenemedi: {exc}"
                    break

        try:
            from stable_baselines3 import PPO

            if not self.model_path.exists():
                self.load_error = self.load_error or f"model bulunamadi: {self.model_path}"
                return False
            model = PPO.load(str(self.model_path), device="cpu")
            obs_shape = tuple(getattr(model.observation_space, "shape", ()))
            act_shape = tuple(getattr(model.action_space, "shape", ()))
            if obs_shape not in ((9,), (15,), (21,), (30,)) or act_shape != (self.ACT_DIM,):
                self.load_error = f"model boyutu uyumsuz: obs={obs_shape}, action={act_shape}"
                return False
            ext = getattr(model.policy, "mlp_extractor", None)
            actor_dim = int(getattr(ext, "actor_obs_dim", 21 if obs_shape == (30,) else obs_shape[0]))
            self.model = _SymmetricSB3Policy(model, int(obs_shape[0]), actor_obs_dim=actor_dim)
            self.active_obs_dim = actor_dim
            self.is_loaded = True
            self.policy_format = "sb3"
            self.load_error = None
            return True
        except Exception as exc:  # model bozuksa FCS P moduna duser
            self.load_error = str(exc)
            self.model = None
            self.is_loaded = False
            return False

    def reset(self):
        self.last_err = np.zeros(2, dtype=np.float32)
        self.d_err_filt = np.zeros(2, dtype=np.float32)
        self.err_history = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(6)],
            maxlen=6,
        )
        self.act_history = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(4)],
            maxlen=4,
        )
        self.act_hist_1 = np.zeros(2, dtype=np.float32)
        self.act_hist_2 = np.zeros(2, dtype=np.float32)
        self.gear_dir_pan = 0.0
        self.gear_dir_tilt = 0.0
        self._bl_cmd_pan = 0.0
        self._bl_cmd_tilt = 0.0
        self._bl_lag_pan = 0.0
        self._bl_lag_tilt = 0.0
        self._bl_out_pan = 0.0
        self._bl_out_tilt = 0.0
        self.has_prev_target = False
        self.last_action = np.zeros(2, dtype=np.float32)
        self.prev_policy_action = np.zeros(2, dtype=np.float32)
        self._pending_policy_action = np.zeros(2, dtype=np.float32)
        self._in_deadband = False
        self._reversal_timer = np.zeros(self.ACT_DIM, dtype=int)
        self.command_speed_pan_deg_s = 0.0
        self.command_speed_tilt_deg_s = 0.0
        self.cmd_hist_pan_1 = 0.0
        self.cmd_hist_pan_2 = 0.0
        self.cmd_hist_pan_3 = 0.0
        self.cmd_hist_tilt_1 = 0.0
        self.cmd_hist_tilt_2 = 0.0
        self.cmd_hist_tilt_3 = 0.0

    def on_target_lost(self):
        """Hedef kaybinda gecmisi temizle; yeniden yakalamada hayalet aksiyon kalmasin."""
        self.reset()

    def _compensate_in_flight(self, bx, by, center_x, center_y, screen_w, screen_h, curr_pan_deg=None, curr_tilt_deg=None):
        """
        3-Kare Smith Predictor: 90-96 ms goruntu gecikmesi suresince yolda olan
        komutlarin acisal etkisini taret hedefe yaklasirken hatadan duser.
        """
        fx = CONFIG.optics.compute_fx(screen_w)
        fy = CONFIG.optics.compute_fy(screen_h)
        err_pan = (
            float(curr_pan_deg) if curr_pan_deg is not None
            else float(np.degrees(np.arctan((bx - center_x) / max(1e-3, fx))))
        )
        err_tilt = (
            float(curr_tilt_deg) if curr_tilt_deg is not None
            else float(np.degrees(np.arctan(-(by - center_y) / max(1e-3, fy))))
        )
        if self.in_flight_damping <= 0.0:
            return float(bx), float(by), err_pan, err_tilt

        in_flight_pan = self.in_flight_damping * (
            self.cmd_hist_pan_1 + 0.85 * self.cmd_hist_pan_2 + 0.65 * self.cmd_hist_pan_3
        )
        in_flight_tilt = self.in_flight_damping * (
            self.cmd_hist_tilt_1 + 0.85 * self.cmd_hist_tilt_2 + 0.65 * self.cmd_hist_tilt_3
        )
        if err_pan * in_flight_pan > 0.0:
            err_pan = (err_pan - in_flight_pan) if abs(err_pan) > abs(in_flight_pan) else 0.0
        if err_tilt * in_flight_tilt > 0.0:
            err_tilt = (err_tilt - in_flight_tilt) if abs(err_tilt) > abs(in_flight_tilt) else 0.0

        bx_pred = float(center_x) + float(np.tan(np.radians(err_pan))) * fx
        by_pred = float(center_y) - float(np.tan(np.radians(err_tilt))) * fy
        return bx_pred, by_pred, float(err_pan), float(err_tilt)

    def build_observation(self, bx, by, center_x, center_y, screen_w, screen_h,
                          dist_m, dt):
        err_x_norm = float(np.clip((bx - center_x) / (screen_w / 2.0), -1.5, 1.5))
        err_y_norm = float(np.clip((by - center_y) / (screen_h / 2.0), -1.5, 1.5))

        dist_val = float(dist_m) if (dist_m is not None and dist_m > 0.2) else 2.0
        dist_norm = float(np.clip(
            (dist_val - self.dist_min_m) / (self.dist_max_m - self.dist_min_m), 0.0, 1.0
        )) * 2.0 - 1.0

        if self.active_obs_dim == 21:
            err_vec = np.array([err_x_norm, err_y_norm], dtype=np.float32)
            if not self.has_prev_target:
                for _ in range(6):
                    self.err_history.appendleft(err_vec.copy())
                self.has_prev_target = True
            else:
                self.err_history.appendleft(err_vec)
            self.last_err = err_vec
            return np.concatenate(
                [
                    *list(self.err_history),
                    np.array([dist_norm], dtype=np.float32),
                    *list(self.act_history),
                ],
                dtype=np.float32,
            )

        dt_safe = PController.normalize_dt(dt)
        if not self.has_prev_target:
            self.last_err = np.array([err_x_norm, err_y_norm], dtype=np.float32)
            self.d_err_filt = np.zeros(2, dtype=np.float32)
            d_err_x = 0.0
            d_err_y = 0.0
            self.has_prev_target = True
        else:
            d_scale = CONFIG.rl.d_err_scale
            d_alpha = self.d_err_ema_alpha
            raw_d_x = (err_x_norm - self.last_err[0]) / dt_safe * d_scale
            raw_d_y = (err_y_norm - self.last_err[1]) / dt_safe * d_scale
            self.d_err_filt[0] = d_alpha * raw_d_x + (1.0 - d_alpha) * self.d_err_filt[0]
            self.d_err_filt[1] = d_alpha * raw_d_y + (1.0 - d_alpha) * self.d_err_filt[1]
            d_err_x = float(np.clip(self.d_err_filt[0], -1.0, 1.0))
            d_err_y = float(np.clip(self.d_err_filt[1], -1.0, 1.0))
            self.last_err = np.array([err_x_norm, err_y_norm], dtype=np.float32)

        sensor = np.array(
            [err_x_norm, err_y_norm, d_err_x, d_err_y, dist_norm],
            dtype=np.float32,
        )
        if self.active_obs_dim == 9:
            return np.concatenate(
                [sensor, self.act_hist_1, self.act_hist_2],
                dtype=np.float32,
            )
        return np.concatenate(
            [
                sensor,
                *list(self.act_history),
                np.array([self.gear_dir_pan, self.gear_dir_tilt], dtype=np.float32),
            ],
            dtype=np.float32,
        )

    def predict_angles(self, bx, by, center_x, center_y, screen_w, screen_h,
                       vx=0.0, vy=0.0, dist_m=2.0, curr_pan_deg=None, curr_tilt_deg=None, dt=0.033,
                       record_history=True):
        """Politikadan 15-boyutlu durum ile egitimdeki gibi ham aksiyon alir ve fiziksel adima cevirir."""
        if not self.is_loaded or self.model is None:
            return 0.0, 0.0

        dt_safe = PController.normalize_dt(dt)
        # Gozlem ve hata turevi (d_err) egitimdeki gibi dogrudan gercek kamera olcumunden (bx, by)
        # uretilir; boylece _compensate_in_flight sönümlemesi sahte turev sicramasi yaratmaz.
        obs = self.build_observation(
            bx, by, center_x, center_y, screen_w, screen_h, dist_m, dt_safe
        )
        bx_pred, by_pred, err_pan_pred, err_tilt_pred = self._compensate_in_flight(
            bx, by, center_x, center_y, screen_w, screen_h, curr_pan_deg, curr_tilt_deg
        )
        action, _ = self.model.predict(obs, deterministic=True)
        action = np.asarray(action, dtype=np.float32).reshape(self.ACT_DIM)
        if not np.all(np.isfinite(action)):
            action = np.zeros(self.ACT_DIM, dtype=np.float32)

        return self.apply_action(
            action, bx_pred, by_pred, center_x, center_y, screen_w, screen_h,
            dt_safe, curr_pan_deg=err_pan_pred, curr_tilt_deg=err_tilt_pred,
            record_history=record_history,
        )

    def record_applied(self, d_pan_applied: float, d_tilt_applied: float, dt, policy_action=None):
        """Slew/kirpma sonrasi servoya gercekte uygulanan adimi kuyruga ve backlash gozlemcisine yazar."""
        dt_safe = PController.normalize_dt(dt)
        d_pan_deg = float(d_pan_applied)
        d_tilt_deg = float(d_tilt_applied)
        max_pan_step, max_tilt_step, _ = rate_scaled_step_limits(
            self.max_step_pan_deg, self.max_step_tilt_deg, dt_safe
        )

        self.command_speed_pan_deg_s = d_pan_deg / dt_safe
        self.command_speed_tilt_deg_s = d_tilt_deg / dt_safe
        self.cmd_hist_pan_3 = self.cmd_hist_pan_2
        self.cmd_hist_pan_2 = self.cmd_hist_pan_1
        self.cmd_hist_pan_1 = d_pan_deg
        self.cmd_hist_tilt_3 = self.cmd_hist_tilt_2
        self.cmd_hist_tilt_2 = self.cmd_hist_tilt_1
        self.cmd_hist_tilt_1 = d_tilt_deg

        # Egitimdeki gibi normalize komut gecmisi (4-kare kuyruk) ve disli temas yonu gozlemcisi
        applied = np.clip(
            np.array(
                [d_pan_deg / max(1e-6, max_pan_step), d_tilt_deg / max(1e-6, max_tilt_step)],
                dtype=np.float32,
            ),
            -1.0,
            1.0,
        )
        self.act_history.appendleft(applied.copy())
        self.act_hist_2 = self.act_hist_1.copy()
        self.act_hist_1 = applied
        self.last_action = applied
        if policy_action is not None:
            self.prev_policy_action = np.asarray(policy_action, dtype=np.float32).reshape(self.ACT_DIM)
        else:
            self.prev_policy_action = self._pending_policy_action.copy()

        self._bl_cmd_pan = float(np.clip(
            self._bl_cmd_pan + d_pan_deg,
            CONFIG.mount.pan_limit_min,
            CONFIG.mount.pan_limit_max,
        ))
        self._bl_cmd_tilt = float(np.clip(
            self._bl_cmd_tilt + d_tilt_deg,
            CONFIG.mount.tilt_limit_min,
            CONFIG.mount.tilt_limit_max,
        ))
        if self.servo_deadband_deg > 0.0:
            q_pan = round(self._bl_cmd_pan / self.servo_deadband_deg) * self.servo_deadband_deg
            q_tilt = round(self._bl_cmd_tilt / self.servo_deadband_deg) * self.servo_deadband_deg
        else:
            q_pan, q_tilt = self._bl_cmd_pan, self._bl_cmd_tilt

        alpha_zoh = 1.0 - math.exp(-dt_safe / max(1e-4, self.servo_tau))
        self._bl_lag_pan += alpha_zoh * (q_pan - self._bl_lag_pan)
        self._bl_lag_tilt += alpha_zoh * (q_tilt - self._bl_lag_tilt)

        half_bl = 0.5 * self.backlash_deg
        if half_bl > 0.0:
            if self._bl_lag_pan - self._bl_out_pan > half_bl:
                self._bl_out_pan = self._bl_lag_pan - half_bl
                self.gear_dir_pan = 1.0
            elif self._bl_lag_pan - self._bl_out_pan < -half_bl:
                self._bl_out_pan = self._bl_lag_pan + half_bl
                self.gear_dir_pan = -1.0
            if self._bl_lag_tilt - self._bl_out_tilt > half_bl:
                self._bl_out_tilt = self._bl_lag_tilt - half_bl
                self.gear_dir_tilt = 1.0
            elif self._bl_lag_tilt - self._bl_out_tilt < -half_bl:
                self._bl_out_tilt = self._bl_lag_tilt + half_bl
                self.gear_dir_tilt = -1.0
        else:
            if abs(self._bl_lag_pan - self._bl_out_pan) > 1e-4:
                self.gear_dir_pan = float(math.copysign(1.0, self._bl_lag_pan - self._bl_out_pan))
            if abs(self._bl_lag_tilt - self._bl_out_tilt) > 1e-4:
                self.gear_dir_tilt = float(math.copysign(1.0, self._bl_lag_tilt - self._bl_out_tilt))
            self._bl_out_pan = self._bl_lag_pan
            self._bl_out_tilt = self._bl_lag_tilt

    def apply_action(self, action, bx, by, center_x, center_y, screen_w, screen_h,
                     dt, curr_pan_deg=None, curr_tilt_deg=None, record_history=True):
        """Paylasimli egitim/calisma zamani aksiyon isleme ve asimetrik hiz-ivme sinirlamasi."""
        dt_safe = PController.normalize_dt(dt)
        action = np.asarray(action, dtype=np.float32).reshape(self.ACT_DIM)
        if not np.all(np.isfinite(action)):
            action = np.zeros(self.ACT_DIM, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        self._pending_policy_action = action.copy()

        max_pan_step, max_tilt_step, _ = rate_scaled_step_limits(
            self.max_step_pan_deg, self.max_step_tilt_deg, dt_safe
        )

        # Yon degistiren aksiyonu yumusat (yalnizca gercek uygulanan adima gore terslenmede)
        damped = action.copy()
        for axis in range(self.ACT_DIM):
            if action[axis] * self.last_action[axis] < 0.0:
                self._reversal_timer[axis] = self.reversal_hold_frames
            if self._reversal_timer[axis] > 0:
                damped[axis] *= self.reversal_damping
                self._reversal_timer[axis] -= 1

        d_pan_deg = float(damped[0] * max_pan_step)
        d_tilt_deg = float(damped[1] * max_tilt_step)

        # 1. Acisal yumusak olu bolge (Soft Deadband Taper)
        if self.soft_deadband_enabled:
            fx = CONFIG.optics.compute_fx(screen_w)
            fy = CONFIG.optics.compute_fy(screen_h)
            err_pan = (
                float(curr_pan_deg) if curr_pan_deg is not None
                else float(np.degrees(np.arctan((bx - center_x) / max(1e-3, fx))))
            )
            err_tilt = (
                float(curr_tilt_deg) if curr_tilt_deg is not None
                else float(np.degrees(np.arctan(-(by - center_y) / max(1e-3, fy))))
            )

            abs_pan = abs(err_pan)
            abs_tilt = abs(err_tilt)

            def _calc_taper(err_abs, db_deg, taper_deg):
                if err_abs <= db_deg:
                    return 0.0
                if err_abs >= (db_deg + taper_deg):
                    return 1.0
                x = (err_abs - db_deg) / max(1e-4, taper_deg)
                return float(x * x * (3.0 - 2.0 * x))

            taper_pan = _calc_taper(abs_pan, self.deadband_pan_deg, self.taper_pan_deg)
            taper_tilt = _calc_taper(abs_tilt, self.deadband_tilt_deg, self.taper_tilt_deg)

            d_pan_deg *= taper_pan
            d_tilt_deg *= taper_tilt

            # Tip-1 konum servosunda yaklasma bolgesinde ters isaretli frenleme yerine
            # pasif durdurma (0.0): statik hedefte gereksiz backlash/flip dongusunu keser.
            passive_pan_zone = self.deadband_pan_deg + max(1.5, 2.5 * self.taper_pan_deg)
            passive_tilt_zone = self.deadband_tilt_deg + max(1.5, 2.5 * self.taper_tilt_deg)
            if err_pan * d_pan_deg < 0.0 and abs_pan <= passive_pan_zone:
                d_pan_deg = 0.0
            if err_tilt * d_tilt_deg < 0.0 and abs_tilt <= passive_tilt_zone:
                d_tilt_deg = 0.0

            self._in_deadband = (abs_pan <= self.deadband_pan_deg and abs_tilt <= self.deadband_tilt_deg)
            if self._in_deadband:
                d_pan_deg = 0.0
                d_tilt_deg = 0.0

        # 2. Fiziksel hiz uzayinda (deg/s) asimetrik ivme sinirlama (accel <= 0 ise devre disi)
        commands = []
        for desired_step, previous_speed, accel, cap in (
            (d_pan_deg, self.command_speed_pan_deg_s, self.cmd_accel_pan_deg_s2, max_pan_step),
            (d_tilt_deg, self.command_speed_tilt_deg_s, self.cmd_accel_tilt_deg_s2, max_tilt_step),
        ):
            desired_speed = desired_step / dt_safe
            if accel <= 0.0:
                speed = desired_speed
            elif (
                self.asymmetric_braking
                and desired_speed * previous_speed >= 0.0
                and abs(desired_speed) < abs(previous_speed)
            ):
                speed = desired_speed
            elif self.asymmetric_braking and desired_speed * previous_speed < 0.0:
                ramped = float(np.clip(
                    desired_speed,
                    previous_speed - accel * dt_safe,
                    previous_speed + accel * dt_safe,
                ))
                speed = 0.0 if (ramped * previous_speed > 0.0) else ramped
            else:
                speed = np.clip(
                    desired_speed,
                    previous_speed - accel * dt_safe,
                    previous_speed + accel * dt_safe,
                )
            commands.append(float(np.clip(speed * dt_safe, -cap, cap)))

        d_pan_deg, d_tilt_deg = commands
        if record_history:
            self.record_applied(d_pan_deg, d_tilt_deg, dt_safe, policy_action=action)
        return d_pan_deg, d_tilt_deg
