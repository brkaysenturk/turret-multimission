"""
================================================================================
MODUL: STATIK GORSEL SERVO RL TAKIPCI TABANI (STATIC RL TRACKER BASE)
================================================================================
turret_basket ve turret_dart gorevlerinin 1. Asama gorsel kilitlenme motoru
(`15-64-64-2` Saf Simetrik PPO NumPy MLP + in-flight sonumleme + ince yakinsama)
icin ortak taban sinifini saglar.
================================================================================
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from turret_core.models import DEFAULT_TRACKER_POLICY_PATH
from turret_fcs.config import CONFIG as FCS_CONFIG
from turret_fcs.rl_controller import RLController


class StaticRLTrackerBase:
    """Statik hedeflere (Kupa / Bullseye) gorsel servo ile kilitlenen RL takip tabani."""

    _FALLBACK_PARAMS: dict[str, float] = {
        "deadband_pan_deg": 0.0404,
        "deadband_tilt_deg": 0.0623,
        "taper_pan_deg": 0.8817,
        "taper_tilt_deg": 1.9432,
        "in_flight_damping": 1.1244,
        "reversal_damping": 0.9305,
        "cmd_accel_pan_deg_s2": 370.2934,
        "cmd_accel_tilt_deg_s2": 233.9378,
        "d_err_ema_alpha": 0.7309,
    }
    _DEFAULT_MODEL_PATH: Optional[Path] = None
    _DEFAULT_PARAMS_PATH: Optional[Path] = None
    _DEFAULT_DISTANCE_M: float = 1.45
    _LOCK_REF_DIST_M: float = 1.45
    _LOCK_X_RATIO: float = 0.045
    _LOCK_Y_RATIO: float = 0.065

    def __init__(
        self,
        model_path: Optional[str] = None,
        params_path: Optional[str] = None,
        params: Optional[dict] = None,
        *,
        direct_policy: bool = False,
        compute_fx: Optional[Callable[[int], float]] = None,
        compute_fy: Optional[Callable[[int], float]] = None,
    ):
        if model_path is not None:
            resolved_model = str(model_path)
        elif self._DEFAULT_MODEL_PATH is not None:
            resolved_model = str(self._DEFAULT_MODEL_PATH)
        else:
            resolved_model = str(DEFAULT_TRACKER_POLICY_PATH)

        self.direct_policy = bool(direct_policy)
        self._compute_fx = compute_fx
        self._compute_fy = compute_fy

        if self.direct_policy:
            self.deadband_pan_deg = 0.0
            self.deadband_tilt_deg = 0.0
            self.taper_pan_deg = 0.0
            self.taper_tilt_deg = 0.0
            self.in_flight_damping = 0.0
            self.reversal_damping = 1.0
            self.cmd_accel_pan_deg_s2 = 0.0
            self.cmd_accel_tilt_deg_s2 = 0.0
            self.asymmetric_braking = False
            self.d_err_ema_alpha = float(FCS_CONFIG.rl.d_err_ema_alpha)

            self.rl = RLController(
                model_path=resolved_model,
                deadband_pan_deg=0.0,
                deadband_tilt_deg=0.0,
                taper_pan_deg=0.0,
                taper_tilt_deg=0.0,
                in_flight_damping=0.0,
                reversal_damping=1.0,
                cmd_accel_pan_deg_s2=0.0,
                cmd_accel_tilt_deg_s2=0.0,
                asymmetric_braking=False,
                d_err_ema_alpha=self.d_err_ema_alpha,
                soft_deadband_enabled=False,
            )
        else:
            loaded_params: dict = {}
            if params is not None:
                loaded_params = dict(params)
            else:
                params_file = (
                    self._DEFAULT_PARAMS_PATH
                    if params_path is None
                    else Path(params_path)
                )
                if params_file is not None and params_file.exists():
                    try:
                        with open(params_file, "r", encoding="utf-8") as f:
                            loaded_params = json.load(f)
                    except Exception:
                        pass

            merged = loaded_params
            fb = self._FALLBACK_PARAMS
            self.deadband_pan_deg = float(merged.get("deadband_pan_deg", fb["deadband_pan_deg"]))
            self.deadband_tilt_deg = float(merged.get("deadband_tilt_deg", fb["deadband_tilt_deg"]))
            self.taper_pan_deg = float(merged.get("taper_pan_deg", fb["taper_pan_deg"]))
            self.taper_tilt_deg = float(merged.get("taper_tilt_deg", fb["taper_tilt_deg"]))
            self.in_flight_damping = float(merged.get("in_flight_damping", fb["in_flight_damping"]))
            self.reversal_damping = float(merged.get("reversal_damping", fb["reversal_damping"]))
            self.cmd_accel_pan_deg_s2 = float(merged.get("cmd_accel_pan_deg_s2", fb["cmd_accel_pan_deg_s2"]))
            self.cmd_accel_tilt_deg_s2 = float(merged.get("cmd_accel_tilt_deg_s2", fb["cmd_accel_tilt_deg_s2"]))
            self.asymmetric_braking = bool(FCS_CONFIG.control.asymmetric_braking)
            self.d_err_ema_alpha = float(merged.get("d_err_ema_alpha", fb["d_err_ema_alpha"]))

            self.rl = RLController(
                model_path=resolved_model,
                deadband_pan_deg=self.deadband_pan_deg,
                deadband_tilt_deg=self.deadband_tilt_deg,
                taper_pan_deg=self.taper_pan_deg,
                taper_tilt_deg=self.taper_tilt_deg,
                in_flight_damping=0.0,
                reversal_damping=self.reversal_damping,
                cmd_accel_pan_deg_s2=self.cmd_accel_pan_deg_s2,
                cmd_accel_tilt_deg_s2=self.cmd_accel_tilt_deg_s2,
                d_err_ema_alpha=self.d_err_ema_alpha,
                soft_deadband_enabled=True,
            )

        self._inflight_pan_deg = 0.0
        self._inflight_tilt_deg = 0.0
        self._last_obs_21: Optional[np.ndarray] = None

    def _default_fx_fy(self, screen_w: int, screen_h: int) -> Tuple[float, float]:
        if self._compute_fx is not None and self._compute_fy is not None:
            return float(self._compute_fx(screen_w)), float(self._compute_fy(screen_h))
        fx = (screen_w / 2.0) / math.tan(math.radians(48.8 / 2.0))
        fy = (screen_h / 2.0) / math.tan(math.radians(28.6 / 2.0))
        return fx, fy

    def reset(self):
        """Hedef kayboldugunda veya yeni hedefte gecmisi temizle."""
        self.rl.reset()
        self._inflight_pan_deg = 0.0
        self._inflight_tilt_deg = 0.0
        self._last_obs_21 = None

    def on_target_lost(self):
        """Hedef kaybinda gecmisi temizle."""
        self.rl.on_target_lost()
        self._inflight_pan_deg = 0.0
        self._inflight_tilt_deg = 0.0
        self._last_obs_21 = None

    def compute(
        self,
        cx: float,
        cy: float,
        center_x: float,
        center_y: float,
        screen_w: float,
        screen_h: float,
        distance_m: Optional[float] = None,
        dt: float = 0.033,
    ) -> Tuple[float, float, bool]:
        """Hedef merkez koordinatina gore taret Pan ve Tilt motor adimlarini hesaplar."""
        dist_val = self._DEFAULT_DISTANCE_M if distance_m is None else float(distance_m)
        dt_s = max(1e-3, min(0.10, float(dt)))

        fx, fy = self._default_fx_fy(int(screen_w), int(screen_h))
        err_pan = math.degrees(math.atan((float(cx) - float(center_x)) / max(1.0, fx)))
        err_tilt = math.degrees(math.atan(-(float(cy) - float(center_y)) / max(1.0, fy)))

        if self.direct_policy:
            err_pan_eff = err_pan
            err_tilt_eff = err_tilt
        else:
            decay = math.exp(-dt_s / 0.145)
            self._inflight_pan_deg *= decay
            self._inflight_tilt_deg *= decay

            comp_pan = self.in_flight_damping * self._inflight_pan_deg
            comp_tilt = self.in_flight_damping * self._inflight_tilt_deg
            if err_pan * comp_pan > 0.0:
                err_pan_eff = (err_pan - comp_pan) if abs(err_pan) > abs(comp_pan) else 0.0
            else:
                err_pan_eff = err_pan
            if err_tilt * comp_tilt > 0.0:
                err_tilt_eff = (err_tilt - comp_tilt) if abs(err_tilt) > abs(comp_tilt) else 0.0
            else:
                err_tilt_eff = err_tilt

        dt_rl = (1.0 / 30.0) if self.direct_policy else dt_s
        d_pan, d_tilt = self.rl.predict_angles(
            bx=float(cx),
            by=float(cy),
            center_x=float(center_x),
            center_y=float(center_y),
            screen_w=float(screen_w),
            screen_h=float(screen_h),
            vx=0.0,
            vy=0.0,
            dist_m=dist_val,
            curr_pan_deg=err_pan_eff,
            curr_tilt_deg=err_tilt_eff,
            dt=dt_rl,
            record_history=False,
        )

        if int(getattr(self.rl, "active_obs_dim", 0)) == 21:
            dist_f = float(dist_val) if dist_val > 0.2 else 2.0
            dist_norm = float(
                np.clip(
                    (dist_f - self.rl.dist_min_m) / (self.rl.dist_max_m - self.rl.dist_min_m),
                    0.0,
                    1.0,
                )
            ) * 2.0 - 1.0
            self._last_obs_21 = np.concatenate(
                [
                    *list(self.rl.err_history),
                    np.array([dist_norm], dtype=np.float32),
                    *list(self.rl.act_history),
                ],
                dtype=np.float32,
            )
        else:
            self._last_obs_21 = None

        if not self.direct_policy:
            dt_scale = dt_s / (1.0 / 30.0)
            if self.rl._reversal_timer[0] == 0 and abs(err_pan_eff) > self.deadband_pan_deg and d_pan * err_pan_eff >= 0.0:
                fine_p = 0.16 * (abs(err_pan_eff) - self.deadband_pan_deg) * dt_scale
                if abs(d_pan) < fine_p:
                    d_pan = math.copysign(min(fine_p, 0.25 * dt_scale), err_pan_eff)
            if self.rl._reversal_timer[1] == 0 and abs(err_tilt_eff) > self.deadband_tilt_deg and d_tilt * err_tilt_eff >= 0.0:
                fine_t = 0.16 * (abs(err_tilt_eff) - self.deadband_tilt_deg) * dt_scale
                if abs(d_tilt) < fine_t:
                    d_tilt = math.copysign(min(fine_t, 0.20 * dt_scale), err_tilt_eff)

        self.rl.record_applied(d_pan, d_tilt, dt_rl)
        if not self.direct_policy:
            self._inflight_pan_deg += float(d_pan)
            self._inflight_tilt_deg += float(d_tilt)

        dist_scale = min(1.0, max(0.55, self._LOCK_REF_DIST_M / max(1.20, dist_val)))
        err_x_ratio = abs(cx - center_x) / (screen_w / 2.0)
        err_y_ratio = abs(cy - center_y) / (screen_h / 2.0)
        is_locked = (
            err_x_ratio < (self._LOCK_X_RATIO * dist_scale)
            and err_y_ratio < (self._LOCK_Y_RATIO * dist_scale)
        )

        return float(d_pan), float(d_tilt), is_locked
