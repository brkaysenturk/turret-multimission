"""
================================================================================
DART CHALLENGE: 1. MODEL - BULLSEYE KILITLENME VE TAKIP MOTORU (RL TRACKER)
================================================================================
`turret_core.rl_tracker.StaticRLTrackerBase` sinifini dart tahtasi icin
egitilen statik 21-D 0-wrapper PPO politikasina (`dart_tracker_policy.npz`),
tahta merkezine gore gorsel hedef hareketi (~0.16 s histerezis, sifir oracle)
algilandiginda otomatik devreye giren donen hedef 21-D PPO politikasina
(`dart_rotating_tracker_policy.npz`) ve bagimsiz sifir-oracle 27-D atesleme
politikasina (`dart_fire_policy.npz`) baglar.
================================================================================
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple

from turret_core.models import DEFAULT_TRACKER_POLICY_PATH
from turret_core.rl_tracker import StaticRLTrackerBase
from turret_dart.config import CONFIG
from turret_dart.rl_fire import (
    DEFAULT_DART_FIRE_POLICY_PATH,
    StandaloneFirePolicy,
    build_fire_27_obs,
)

DEFAULT_DART_TRACKER_POLICY_PATH = (
    Path(__file__).resolve().parent / "rl" / "models" / "dart_tracker_policy.npz"
)
DEFAULT_DART_ROTATING_TRACKER_POLICY_PATH = (
    Path(__file__).resolve().parent / "rl" / "models" / "dart_rotating_tracker_policy.npz"
)


class RLTracker(StaticRLTrackerBase):
    """1. Model: Dart tahtasi merkezine/dilimine kilitlenen + gorsel oto-gecisli RL takipci."""

    # Fallback varsayilanlari: Webots Dart Tracker 8D Optuna TPE Trial #142 (legacy wrapper modu)
    _FALLBACK_PARAMS = {
        "deadband_pan_deg": 0.0445,
        "deadband_tilt_deg": 0.0564,
        "taper_pan_deg": 1.4628,
        "taper_tilt_deg": 2.5273,
        "in_flight_damping": 1.5880,
        "reversal_damping": 0.9481,
        "cmd_accel_pan_deg_s2": 198.2590,
        "cmd_accel_tilt_deg_s2": 106.2857,
        "d_err_ema_alpha": 0.7309,
    }
    _DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent / "rl" / "models" / "dart_tracker_params.json"
    _DEFAULT_DISTANCE_M = 1.65
    _LOCK_REF_DIST_M = 1.50
    _LOCK_X_RATIO = 0.040
    _LOCK_Y_RATIO = 0.055

    # Sifir oracle gorsel hareket dedektoru (kayan pencereli vektorel hiz + yol tutarliligi + histerezis)
    _MOTION_ENTER_SPEED = 0.055
    _MOTION_EXIT_SPEED = 0.025
    _MOTION_ENTER_COHERENCE = 0.60
    _MOTION_EXIT_COHERENCE = 0.35
    _MOTION_WINDOW_LEN = 6
    _MOTION_MIN_SAMPLES = 5
    _MOTION_MIN_DT_S = 0.11
    _MOTION_ENTER_FRAMES = 4
    _MOTION_EXIT_FRAMES = 8
    _MOTION_EMA_ALPHA = 0.40
    _MOTION_JUMP_REANCHOR = 0.20

    def __init__(
        self,
        model_path=None,
        params_path=None,
        params=None,
        zero_wrapper=None,
        rotating_model_path=None,
        fire_policy_path: Optional[str | Path] = None,
        load_fire_policy: bool = True,
    ):
        if zero_wrapper is None:
            zero_wrapper = params is None and params_path is None
        resolved_model = model_path
        if resolved_model is None:
            resolved_model = (
                str(DEFAULT_DART_TRACKER_POLICY_PATH)
                if zero_wrapper
                else str(DEFAULT_TRACKER_POLICY_PATH)
            )
        super().__init__(
            model_path=resolved_model,
            params_path=params_path,
            params=params,
            zero_wrapper=bool(zero_wrapper),
            compute_fx=CONFIG.camera.compute_fx,
            compute_fy=CONFIG.camera.compute_fy,
        )

        self._rotating_tracker: Optional[RLTracker] = None
        if self.zero_wrapper:
            rot_path: Optional[Path] = None
            if rotating_model_path is not None:
                cand_rot = Path(rotating_model_path)
                if cand_rot.exists():
                    rot_path = cand_rot
            elif model_path is None and DEFAULT_DART_ROTATING_TRACKER_POLICY_PATH.exists():
                rot_path = DEFAULT_DART_ROTATING_TRACKER_POLICY_PATH

            if rot_path is not None:
                self._rotating_tracker = RLTracker(
                    model_path=str(rot_path),
                    zero_wrapper=True,
                    load_fire_policy=False,
                )

        self._standalone_fire: Optional[StandaloneFirePolicy] = None
        if load_fire_policy and (self.zero_wrapper or fire_policy_path is not None):
            resolved_fire = (
                Path(fire_policy_path) if fire_policy_path is not None else DEFAULT_DART_FIRE_POLICY_PATH
            )
            if resolved_fire.exists() or fire_policy_path is not None:
                self._standalone_fire = StandaloneFirePolicy(resolved_fire)

        self.last_fire_prob: float = 0.0
        self._fire_elapsed_s: float = 0.0
        self._fire_ctx: dict[str, float] = {
            "target_radius_m": float(CONFIG.board.bullseye_radius_m),
            "dist_m": float(self._DEFAULT_DISTANCE_M),
            "speed_mps": float(CONFIG.ballistics.default_speed_mps),
            "det_conf": 0.92,
            "shot_unc": 0.50,
        }

        self._is_rotating_mode = False
        self._motion_window: Deque[Tuple[float, float, float]] = deque(maxlen=self._MOTION_WINDOW_LEN)
        self._motion_t = 0.0
        self._prev_rel_vec: Optional[Tuple[float, float]] = None
        self._rel_speed_ema = 0.0
        self._rot_enter_frames = 0
        self._rot_exit_frames = 0

    @property
    def has_standalone_fire(self) -> bool:
        """27-D bagimsiz sifir-oracle RL fire politikasi aktifse True doner."""
        return self._standalone_fire is not None

    @property
    def standalone_fire_threshold(self) -> float:
        """Aktif 27-D fire politikasinin tetikleme olasilik esigini dondurur."""
        if self._standalone_fire is None:
            return 0.5
        return float(self._standalone_fire.threshold)

    def set_fire_context(
        self,
        target_radius_m: Optional[float] = None,
        dist_m: Optional[float] = None,
        speed_mps: Optional[float] = None,
        det_conf: Optional[float] = None,
        shot_unc: Optional[float] = None,
        elapsed_s: Optional[float] = None,
    ) -> None:
        """Calisma zamaninda 27-D atesleme politikasinin gercek sensor baglamini gunceller."""
        if target_radius_m is not None and math.isfinite(float(target_radius_m)):
            self._fire_ctx["target_radius_m"] = float(target_radius_m)
        if dist_m is not None and math.isfinite(float(dist_m)):
            self._fire_ctx["dist_m"] = float(dist_m)
        if speed_mps is not None and math.isfinite(float(speed_mps)):
            self._fire_ctx["speed_mps"] = float(speed_mps)
        if det_conf is not None and math.isfinite(float(det_conf)):
            self._fire_ctx["det_conf"] = float(det_conf)
        if shot_unc is not None and math.isfinite(float(shot_unc)):
            self._fire_ctx["shot_unc"] = float(shot_unc)
        if elapsed_s is not None and math.isfinite(float(elapsed_s)):
            self._fire_elapsed_s = max(0.0, float(elapsed_s))

    @staticmethod
    def _sync_controller_state(src_rl, dst_rl) -> None:
        """Politika gecisinde ani komut sicramasini (bump) onlemek icin gozlem/eylem tamponlarini aktarir."""
        dst_rl.err_history = deque([x.copy() for x in src_rl.err_history], maxlen=dst_rl.err_history.maxlen)
        dst_rl.act_history = deque([x.copy() for x in src_rl.act_history], maxlen=dst_rl.act_history.maxlen)
        dst_rl.act_hist_1 = src_rl.act_hist_1.copy()
        dst_rl.act_hist_2 = src_rl.act_hist_2.copy()
        dst_rl.last_err = src_rl.last_err.copy()
        dst_rl.d_err_filt = src_rl.d_err_filt.copy()
        dst_rl.last_action = src_rl.last_action.copy()
        dst_rl.prev_policy_action = src_rl.prev_policy_action.copy()
        dst_rl.has_prev_target = bool(src_rl.has_prev_target)

    def reset_motion_detector(self) -> None:
        """Dilim degisimlerinde (< 0.20 sicramalarda dahi) hareket kestirici penceresini sifirlar."""
        self._motion_window.clear()
        self._motion_t = 0.0
        self._prev_rel_vec = None
        self._rel_speed_ema = 0.0
        self._rot_enter_frames = 0
        self._rot_exit_frames = 0

    @property
    def is_rotating_mode(self) -> bool:
        """Gorsel olarak donen/hareketli hedef tespit edildiginde True doner."""
        return bool(self._is_rotating_mode and self._rotating_tracker is not None)

    def update_target_motion(
        self,
        aim_px: Tuple[float, float],
        board_center_px: Tuple[float, float],
        board_radius_px: float,
        dt: float = 0.033,
    ) -> bool:
        """Tahta merkezine gore kayan pencereli vektorel hizi olcer ve statik/donen mod arasinda gecer."""
        if self._rotating_tracker is None:
            return False

        r_px = max(12.0, float(board_radius_px))
        rx = (float(aim_px[0]) - float(board_center_px[0])) / r_px
        ry = (float(aim_px[1]) - float(board_center_px[1])) / r_px
        dt_s = max(1e-3, min(0.15, float(dt)))
        self._motion_t += dt_s

        if self._prev_rel_vec is not None:
            step_dist = math.hypot(rx - self._prev_rel_vec[0], ry - self._prev_rel_vec[1])
            if step_dist > self._MOTION_JUMP_REANCHOR:
                self._motion_window.clear()
                self._motion_window.append((self._motion_t, rx, ry))
                self._prev_rel_vec = (rx, ry)
                self._rot_enter_frames = 0
                return self.is_rotating_mode

        self._prev_rel_vec = (rx, ry)
        self._motion_window.append((self._motion_t, rx, ry))

        if len(self._motion_window) < self._MOTION_MIN_SAMPLES:
            return self.is_rotating_mode

        pts = list(self._motion_window)
        dt_win = pts[-1][0] - pts[0][0]
        if dt_win < self._MOTION_MIN_DT_S:
            return self.is_rotating_mode

        net_dist = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
        path_len = 0.0
        for idx in range(1, len(pts)):
            path_len += math.hypot(pts[idx][1] - pts[idx - 1][1], pts[idx][2] - pts[idx - 1][2])
        coherence = net_dist / max(1e-6, path_len)
        net_speed = net_dist / dt_win
        self._rel_speed_ema = float(net_speed)

        if not self._is_rotating_mode:
            if net_speed >= self._MOTION_ENTER_SPEED and coherence >= self._MOTION_ENTER_COHERENCE:
                self._rot_enter_frames += 1
            else:
                self._rot_enter_frames = 0
            if self._rot_enter_frames >= self._MOTION_ENTER_FRAMES:
                self._is_rotating_mode = True
                self._rot_enter_frames = 0
                self._rot_exit_frames = 0
                self._sync_controller_state(self.rl, self._rotating_tracker.rl)
        else:
            if net_speed <= self._MOTION_EXIT_SPEED or coherence < self._MOTION_EXIT_COHERENCE:
                self._rot_exit_frames += 1
            else:
                self._rot_exit_frames = 0
            if self._rot_exit_frames >= self._MOTION_EXIT_FRAMES:
                self._is_rotating_mode = False
                self._rot_exit_frames = 0
                self._rot_enter_frames = 0
                self._sync_controller_state(self._rotating_tracker.rl, self.rl)

        return self.is_rotating_mode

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
        dt_s = max(1e-3, min(0.15, float(dt)))
        self._fire_elapsed_s += dt_s
        if distance_m is not None and math.isfinite(float(distance_m)):
            self._fire_ctx["dist_m"] = float(distance_m)
        if self.is_rotating_mode and self._rotating_tracker is not None:
            res = self._rotating_tracker.compute(
                cx=cx,
                cy=cy,
                center_x=center_x,
                center_y=center_y,
                screen_w=screen_w,
                screen_h=screen_h,
                distance_m=distance_m,
                dt=dt,
            )
            self.last_fire_prob = self._rotating_tracker.last_fire_prob
            self._last_obs_21 = self._rotating_tracker._last_obs_21
            return res
        return super().compute(
            cx=cx,
            cy=cy,
            center_x=center_x,
            center_y=center_y,
            screen_w=screen_w,
            screen_h=screen_h,
            distance_m=distance_m,
            dt=dt,
        )

    def predict_fire(self) -> Tuple[bool, float]:
        if self._standalone_fire is None:
            self.last_fire_prob = 0.0
            return False, 0.0
        obs_21 = (
            self._rotating_tracker._last_obs_21
            if (self.is_rotating_mode and self._rotating_tracker is not None)
            else self._last_obs_21
        )
        if obs_21 is None:
            self.last_fire_prob = 0.0
            return False, 0.0
        obs_27 = build_fire_27_obs(
            obs_21=obs_21,
            target_radius_m=self._fire_ctx["target_radius_m"],
            dist_m=self._fire_ctx["dist_m"],
            speed_mps=self._fire_ctx["speed_mps"],
            rel_speed=float(self._rel_speed_ema),
            det_conf=self._fire_ctx["det_conf"],
            shot_unc=self._fire_ctx["shot_unc"],
            elapsed_s=self._fire_elapsed_s,
        )
        trig, prob = self._standalone_fire.predict_fire(obs_27)
        self.last_fire_prob = float(prob)
        return bool(trig), float(prob)

    def reset(self):
        super().reset()
        if getattr(self, "_rotating_tracker", None) is not None:
            self._rotating_tracker.reset()
        self.last_fire_prob = 0.0
        self._fire_elapsed_s = 0.0
        self._is_rotating_mode = False
        self.reset_motion_detector()

    def on_target_lost(self):
        super().on_target_lost()
        if getattr(self, "_rotating_tracker", None) is not None:
            self._rotating_tracker.on_target_lost()
        self.last_fire_prob = 0.0
        self._fire_elapsed_s = 0.0
        self._is_rotating_mode = False
        self.reset_motion_detector()
