"""
================================================================================
DART CHALLENGE: 1. MODEL - BULLSEYE KILITLENME VE TAKIP MOTORU (RL TRACKER)
================================================================================
turret-fcs projesinde egitilen ve Webots donaniminda dogrulanmis RLController
(PPO 15-64-64-2 Simetrik NumPy MLP) mimarisini birebir kullanan 1. Asama Gorsel Takip Motoru.
- Dart tahtasi merkezini (bullseye: err_x -> 0, err_y -> 0) kilitler.
- In-flight komut sonumleme, soft deadband taper ve ivme sinirlayici icerir.
================================================================================
"""

from pathlib import Path
import json
from typing import Optional, Tuple

from turret_fcs.rl_controller import RLController


class RLTracker:
    """1. Model: Dart tahtasi merkezine gorsel servo ile kilitlenen RL takip kontrolcusu."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        params_path: Optional[str] = None,
        params: Optional[dict] = None,
    ):
        if model_path is None:
            model_path = str(Path(__file__).resolve().parent / "rl" / "models" / "dart_tracker_policy.npz")

        loaded_params = {}
        if params is not None:
            loaded_params = dict(params)
        else:
            if params_path is None:
                params_file = Path(__file__).resolve().parent / "rl" / "models" / "dart_tracker_params.json"
            else:
                params_file = Path(params_path)

            if params_file.exists():
                try:
                    with open(params_file, "r", encoding="utf-8") as f:
                        loaded_params = json.load(f)
                except Exception:
                    pass

        params = loaded_params

        # Fallback varsayilanlari: Webots Dart Tracker 8D Optuna TPE Trial #142
        self.deadband_pan_deg = float(params.get("deadband_pan_deg", 0.0445))
        self.deadband_tilt_deg = float(params.get("deadband_tilt_deg", 0.0564))
        self.taper_pan_deg = float(params.get("taper_pan_deg", 1.4628))
        self.taper_tilt_deg = float(params.get("taper_tilt_deg", 2.5273))
        self.in_flight_damping = float(params.get("in_flight_damping", 1.5880))
        self.reversal_damping = float(params.get("reversal_damping", 0.9481))
        self.cmd_accel_pan_deg_s2 = float(params.get("cmd_accel_pan_deg_s2", 198.2590))
        self.cmd_accel_tilt_deg_s2 = float(params.get("cmd_accel_tilt_deg_s2", 106.2857))
        self.d_err_ema_alpha = float(params.get("d_err_ema_alpha", 0.7309))

        self.rl = RLController(
            model_path=model_path,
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

    def reset(self):
        """Hedef kayboldugunda veya yeni hedefte gecmisi temizle."""
        self.rl.reset()
        self._inflight_pan_deg = 0.0
        self._inflight_tilt_deg = 0.0

    def on_target_lost(self):
        """Hedef kaybinda gecmisi temizle."""
        self.rl.on_target_lost()
        self._inflight_pan_deg = 0.0
        self._inflight_tilt_deg = 0.0

    def compute(
        self,
        cx: float,
        cy: float,
        center_x: float,
        center_y: float,
        screen_w: float,
        screen_h: float,
        distance_m: float = 1.65,
        dt: float = 0.033,
    ) -> Tuple[float, float, bool]:
        """
        Bullseye koordinatina gore taret Pan ve Tilt motor adimlarini hesaplar.
        Donus: (delta_pan_deg, delta_tilt_deg, is_locked)
        """
        import math
        from turret_dart.config import CONFIG

        dt_s = max(1e-3, min(0.10, float(dt)))
        decay = math.exp(-dt_s / 0.145)
        self._inflight_pan_deg *= decay
        self._inflight_tilt_deg *= decay

        fx = CONFIG.camera.compute_fx(int(screen_w))
        fy = CONFIG.camera.compute_fy(int(screen_h))
        err_pan = math.degrees(math.atan((float(cx) - float(center_x)) / max(1.0, fx)))
        err_tilt = math.degrees(math.atan(-(float(cy) - float(center_y)) / max(1.0, fy)))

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

        d_pan, d_tilt = self.rl.predict_angles(
            bx=float(cx),
            by=float(cy),
            center_x=float(center_x),
            center_y=float(center_y),
            screen_w=float(screen_w),
            screen_h=float(screen_h),
            vx=0.0,
            vy=0.0,
            dist_m=float(distance_m),
            curr_pan_deg=err_pan_eff,
            curr_tilt_deg=err_tilt_eff,
            dt=dt_s,
            record_history=False,
        )
        dt_scale = dt_s / (1.0 / 30.0)
        if self.rl._reversal_timer[0] == 0 and abs(err_pan_eff) > self.deadband_pan_deg and d_pan * err_pan_eff >= 0.0:
            fine_p = 0.16 * (abs(err_pan_eff) - self.deadband_pan_deg) * dt_scale
            if abs(d_pan) < fine_p:
                d_pan = math.copysign(min(fine_p, 0.25 * dt_scale), err_pan_eff)
        if self.rl._reversal_timer[1] == 0 and abs(err_tilt_eff) > self.deadband_tilt_deg and d_tilt * err_tilt_eff >= 0.0:
            fine_t = 0.16 * (abs(err_tilt_eff) - self.deadband_tilt_deg) * dt_scale
            if abs(d_tilt) < fine_t:
                d_tilt = math.copysign(min(fine_t, 0.20 * dt_scale), err_tilt_eff)

        self.rl.record_applied(d_pan, d_tilt, dt_s)
        self._inflight_pan_deg += float(d_pan)
        self._inflight_tilt_deg += float(d_tilt)

        # Uzak mesafede bullseye acisal capi kuculdugu icin kilit penceresi orantili daraltilir
        dist_scale = min(1.0, max(0.55, 1.50 / max(1.20, float(distance_m))))
        err_x_ratio = abs(cx - center_x) / (screen_w / 2.0)
        err_y_ratio = abs(cy - center_y) / (screen_h / 2.0)
        is_locked = (err_x_ratio < (0.040 * dist_scale) and err_y_ratio < (0.055 * dist_scale))

        return float(d_pan), float(d_tilt), is_locked
