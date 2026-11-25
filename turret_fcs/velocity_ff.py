"""
================================================================================
MODUL: KALMAN VELOCITY FEEDFORWARD (VFF) - HIZ ILERI BESLEMESI
================================================================================
Bu modul, Tip-1 P kontrolcusunde hareketli hedeflerin rampa gecikmesini azaltmak
icin CV Kalman filtresinden gelen dunya referansli hedef hizini (vx, vy) acisal
hiz ileri beslemesine donusturur.

MIMARI:
- Giris: KalmanFilter tarafindan ego-kompanzasyonlu olarak kestirilen
  target_velocity = (vx_px_s, vy_px_s) ve optik odak uzakliklari (fx, fy).
- Donusum: v_pan = degrees(vx / fx), v_tilt = degrees(-vy / fy).
- Yumusak Hiz Olu Bolgesi: [deadband_low_deg_s, deadband_high_deg_s] arasinda
  lineer gecis ile sabit hedefte sifir titresim saglar.
- Kazanc ve Tavan: vff_gain ile olceklenir, max_speed_deg_s ile sinirlanir.
================================================================================
"""

import math
from typing import Optional, Tuple
import numpy as np

from .config import CONFIG


class VelocityFeedforward:
    """2-Eksenli (Pan / Tilt) Yumusak Hiz Olu Bolgeli Kalman Velocity Feedforward."""

    def __init__(
        self,
        enabled: bool = CONFIG.control.vff_enabled,
        gain: float = CONFIG.control.vff_gain,
        deadband_low_deg_s: float = CONFIG.control.vff_deadband_low_deg_s,
        deadband_high_deg_s: float = CONFIG.control.vff_deadband_high_deg_s,
        max_speed_deg_s: float = CONFIG.control.max_vff_speed_deg_s,
        max_tilt_speed_deg_s: Optional[float] = None,
    ):
        self.enabled = bool(enabled)
        self.gain = float(gain)
        self.deadband_low_deg_s = float(max(0.0, deadband_low_deg_s))
        self.deadband_high_deg_s = float(max(self.deadband_low_deg_s + 1e-3, deadband_high_deg_s))
        self.max_speed_deg_s = float(max(0.0, max_speed_deg_s))
        default_tilt_cap = 0.80 * CONFIG.actuator.max_step_tilt_deg / CONFIG.rl.nominal_dt_s
        self.max_tilt_speed_deg_s = (
            float(max(0.0, max_tilt_speed_deg_s))
            if max_tilt_speed_deg_s is not None
            else float(min(self.max_speed_deg_s, default_tilt_cap))
        )
        self.last_vff_pan_deg_s: float = 0.0
        self.last_vff_tilt_deg_s: float = 0.0

    def reset(self) -> None:
        """Son uretilen VFF hizlarini sifirlar."""
        self.last_vff_pan_deg_s = 0.0
        self.last_vff_tilt_deg_s = 0.0

    def set_enabled(self, enabled: bool) -> bool:
        """VFF'i darbesiz olarak acar/kapatir."""
        new_state = bool(enabled)
        if new_state != self.enabled:
            self.enabled = new_state
            self.reset()
        return self.enabled

    def _apply_soft_deadband(self, speed_deg_s: float) -> float:
        """Sabit hedef / YOLO titresiminde sifir cikti veren yumusak hiz olu bolgesi."""
        mag = abs(speed_deg_s)
        if mag <= self.deadband_low_deg_s:
            return 0.0
        if mag >= self.deadband_high_deg_s:
            return float(speed_deg_s)
        scale = (mag - self.deadband_low_deg_s) / (self.deadband_high_deg_s - self.deadband_low_deg_s)
        return float(speed_deg_s * scale)

    def compute(
        self,
        vx_px_s: float,
        vy_px_s: float,
        fx: float,
        fy: float,
        dt: float,
    ) -> Tuple[float, float]:
        """Kalman piksel hizindan kare basi ileri besleme adimini (derece) hesaplar."""
        if (
            not self.enabled
            or dt <= 1e-5
            or fx <= 1e-6
            or fy <= 1e-6
            or not (
                math.isfinite(vx_px_s)
                and math.isfinite(vy_px_s)
                and math.isfinite(fx)
                and math.isfinite(fy)
                and math.isfinite(dt)
            )
        ):
            self.reset()
            return 0.0, 0.0

        v_pan = math.degrees(float(vx_px_s) / float(fx))
        v_tilt = math.degrees(-float(vy_px_s) / float(fy))

        tilt_cap = min(self.max_speed_deg_s, self.max_tilt_speed_deg_s)
        eff_pan = float(np.clip(
            self._apply_soft_deadband(v_pan) * self.gain,
            -self.max_speed_deg_s,
            self.max_speed_deg_s,
        ))
        eff_tilt = float(np.clip(
            self._apply_soft_deadband(v_tilt) * self.gain,
            -tilt_cap,
            tilt_cap,
        ))

        self.last_vff_pan_deg_s = eff_pan
        self.last_vff_tilt_deg_s = eff_tilt
        return eff_pan * dt, eff_tilt * dt
