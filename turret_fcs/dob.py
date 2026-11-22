"""
================================================================================
MODUL: DISTURBANCE OBSERVER (DOB) - GECIKME HIZALAMALI BOZUCU GOZLEMCISI
================================================================================
Bu modul, Tip-1 servomekanizmada hareketli hedeflerin rampa gecikmesini ve
dis bozucu etkileri kestirerek kontrolcu cikisina ileri besleme olarak ekler.

MIMARI:
- Tip-1 Servomekanizma: err(k) = target(k) - turret(k)
  Kamera gecikmesi N kare (varsayilan 3 kare ~ 96 ms) oldugundan:
  d_err(k)/dt = v_target(k-N) - u(k-N)/dt
  => d_raw(k) = d_err(k)/dt + u(k-N)/dt
- Q-Filtresi: 1. derece alcak geciren filtre (tau_s)
- Yumusak Hiz Olu Bolgesi: [deadband_low_deg_s, deadband_high_deg_s] arasinda
  pruzsuz rampa ile sabit hedefte sifir titresim saglar.
================================================================================
"""

from collections import deque
from typing import Tuple
import numpy as np


class DisturbanceObserver:
    """
    2-Eksenli (Pan / Tilt) Kamera-Gecikmesi Hizalamali Disturbance Observer (DOB).
    """

    def __init__(
        self,
        enabled: bool = False,
        gain: float = 0.3480,
        tau_s: float = 0.2008,
        max_speed_deg_s: float = 23.9684,
        delay_frames: int = 3,
        deadband_low_deg_s: float = 1.8129,
        deadband_high_deg_s: float = 3.6101,
    ):
        self.enabled = bool(enabled)
        self.gain = float(gain)
        self.tau_s = float(max(1e-4, tau_s))
        self.max_speed_deg_s = float(max(0.0, max_speed_deg_s))
        self.delay_frames = max(1, int(delay_frames))
        self.deadband_low_deg_s = float(max(0.0, deadband_low_deg_s))
        self.deadband_high_deg_s = float(max(self.deadband_low_deg_s + 1e-3, deadband_high_deg_s))

        # Durum degiskenleri (Pan ve Tilt icin filtrelenmis bozucu hizi, deg/s)
        self.d_hat_pan: float = 0.0
        self.d_hat_tilt: float = 0.0

        # Bir onceki olcum ve kamera gecikmesine hizali hiz (deg/s) kuyrugu
        self._initialized: bool = False
        self.prev_err_pan: float = 0.0
        self.prev_err_tilt: float = 0.0
        self._v_pan_queue: deque = deque([0.0] * self.delay_frames, maxlen=self.delay_frames)
        self._v_tilt_queue: deque = deque([0.0] * self.delay_frames, maxlen=self.delay_frames)

    def reset(self):
        """Gozlemci ic durumlarini ve gecikme kuyrugunu sifirlar."""
        self.d_hat_pan = 0.0
        self.d_hat_tilt = 0.0
        self._initialized = False
        self.prev_err_pan = 0.0
        self.prev_err_tilt = 0.0
        self._v_pan_queue = deque([0.0] * self.delay_frames, maxlen=self.delay_frames)
        self._v_tilt_queue = deque([0.0] * self.delay_frames, maxlen=self.delay_frames)

    def set_enabled(self, enabled: bool) -> bool:
        """DOB'u acip kapatir; gecis aninda turev sicramasi olmadan ic kestirimi sifirlar."""
        new_state = bool(enabled)
        if new_state != self.enabled:
            self.enabled = new_state
            self.d_hat_pan = 0.0
            self.d_hat_tilt = 0.0
            self._initialized = False
        return self.enabled

    def _apply_soft_deadband(self, speed_deg_s: float) -> float:
        """Sabit hedef / YOLO titresiminde sifir cikti veren yumusak hiz olu bolgesi."""
        mag = abs(speed_deg_s)
        if mag <= self.deadband_low_deg_s:
            return 0.0
        if mag >= self.deadband_high_deg_s:
            return float(np.clip(speed_deg_s, -self.max_speed_deg_s, self.max_speed_deg_s))
        scale = (mag - self.deadband_low_deg_s) / (self.deadband_high_deg_s - self.deadband_low_deg_s)
        return float(np.clip(speed_deg_s * scale, -self.max_speed_deg_s, self.max_speed_deg_s))

    def estimate(
        self,
        err_pan_deg: float,
        err_tilt_deg: float,
        dt: float,
    ) -> Tuple[float, float]:
        """
        Gecikme hizalamali bozucu hizini kestirir ve ileri besleme adimini (derece) dondurur.
        Gercekte uygulanan komut (slew ve limit kirpmasi dahil) ayri record_applied() ile bildirilir.
        """
        ep = float(err_pan_deg)
        et = float(err_tilt_deg)

        if dt <= 1e-5:
            self.prev_err_pan = ep
            self.prev_err_tilt = et
            self._initialized = True
            return 0.0, 0.0

        # Ilk karede turev sicramasini onle; DOB kapaliyken olcum hafizasini guncel tut
        if not self.enabled or not self._initialized:
            self.prev_err_pan = ep
            self.prev_err_tilt = et
            self._initialized = True
            return 0.0, 0.0

        # 1. Kamera gecikmesine (delay_frames) hizalanmis gecmis taret hizi (deg/s)
        v_turret_pan = float(self._v_pan_queue[0])
        v_turret_tilt = float(self._v_tilt_queue[0])

        delta_ep = ep - self.prev_err_pan
        delta_et = et - self.prev_err_tilt

        # 2. Ani sicrama (step-jump / yeni hedef girisi) korumasi + Q-Filtresi anti-windup
        alpha = dt / (self.tau_s + dt)
        raw_cap = max(10.0, 1.5 * self.max_speed_deg_s)

        if abs(delta_ep) > 3.5:
            self.d_hat_pan = 0.0
        else:
            raw_v_pan = float(np.clip((delta_ep / dt) + v_turret_pan, -raw_cap, raw_cap))
            self.d_hat_pan = (1.0 - alpha) * self.d_hat_pan + alpha * raw_v_pan

        if abs(delta_et) > 3.5:
            self.d_hat_tilt = 0.0
        else:
            raw_v_tilt = float(np.clip((delta_et / dt) + v_turret_tilt, -raw_cap, raw_cap))
            self.d_hat_tilt = (1.0 - alpha) * self.d_hat_tilt + alpha * raw_v_tilt

        # 3. Yumusak hiz olu bolgesi + kazanc + hiz sinirlamasi
        eff_pan = self._apply_soft_deadband(self.d_hat_pan) * self.gain
        eff_tilt = self._apply_soft_deadband(self.d_hat_tilt) * self.gain
        eff_pan = float(np.clip(eff_pan, -self.max_speed_deg_s, self.max_speed_deg_s))
        eff_tilt = float(np.clip(eff_tilt, -self.max_speed_deg_s, self.max_speed_deg_s))

        self.prev_err_pan = ep
        self.prev_err_tilt = et
        return eff_pan * dt, eff_tilt * dt

    def record_applied(
        self,
        u_applied_pan_deg: float,
        u_applied_tilt_deg: float,
        dt: float,
    ) -> None:
        """Gercekte servoya giden toplam komutu (deg/s) gecikme kuyruguna kaydeder."""
        if dt > 1e-5:
            self._v_pan_queue.append(float(u_applied_pan_deg) / dt)
            self._v_tilt_queue.append(float(u_applied_tilt_deg) / dt)

    def update(
        self,
        err_pan_deg: float,
        err_tilt_deg: float,
        u_cmd_pan_deg: float,
        u_cmd_tilt_deg: float,
        dt: float,
    ) -> Tuple[float, float]:
        """Geriye donuk uyumlu tek-adimli wrapper: bozucu adimini hesapla ve uygula."""
        comp_pan, comp_tilt = self.estimate(err_pan_deg, err_tilt_deg, dt)
        self.record_applied(float(u_cmd_pan_deg) + comp_pan, float(u_cmd_tilt_deg) + comp_tilt, dt)
        return comp_pan, comp_tilt
