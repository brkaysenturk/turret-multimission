"""
================================================================================
MODUL: PAYLASILAN WEBOTS EYLEME / GECIKME TESISI VE KARESEL SURUKLEME (SSOT)
================================================================================
Turret FCS, Basket ve Dart Webots dijital ikizlerinde ortak kullanilan saf Python
fizik yardimcilarini saglar (controller bagimliligi yoktur):
- 0.1 derece UART kuantalama
- 30 ms ZOH 1. derece servo tepkisi
- 1.61 derece mekanik disli boslugu (backlash)
- 3 kare (~96 ms) tasiyici gozlem gecikme kuyrugu
- Karesel aerodinamik surukleme kuvveti (F = -m * k * |v| * v * substeps)
================================================================================
"""

import collections
import math


def apply_backlash(target_angle: float, last_output: float, backlash_deg: float) -> float:
    """Merkezlenmis tam genislikli (backlash_deg) mekanik disli boslugu (histerezis) modeli."""
    if backlash_deg <= 0.0:
        return float(target_angle)
    delta = float(target_angle) - float(last_output)
    half_bl = 0.5 * float(backlash_deg)
    if delta > half_bl:
        return float(target_angle) - half_bl
    if delta < -half_bl:
        return float(target_angle) + half_bl
    return float(last_output)


def compute_quadratic_drag_force(
    vel_xyz,
    mass_kg: float,
    k_drag: float,
    substeps: int = 1,
) -> list[float]:
    """
    Karesel surukleme kuvvetini (N) Webots ODE alt-adim sayisina olcekleyerek dondurur.
    robot.step(32ms) icinde basicTimeStep=4ms oldugundan addForce yalnizca ilk
    alt-adima uygulanir; substeps ile carpilarak 32 ms toplam itme korunur.
    """
    vx, vy, vz = float(vel_xyz[0]), float(vel_xyz[1]), float(vel_xyz[2])
    speed = math.hypot(vx, math.hypot(vy, vz))
    scale = -float(mass_kg) * float(k_drag) * speed * max(1, int(substeps))
    return [scale * vx, scale * vy, scale * vz]


class WebotsActuatorPlant:
    """96 ms tasiyici gecikme, 30 ms ZOH lag, 1.61 deg backlash ve 0.1 deg kuantalama modeli."""

    def __init__(
        self,
        dt: float,
        servo_tau: float = 0.030,
        backlash_deg: float = 1.61,
        quant_step_deg: float = 0.10,
        obs_delay_s: float = 0.096,
        ideal: bool = False,
    ):
        self.dt = float(dt)
        self.servo_tau = float(servo_tau)
        self.backlash_deg = float(backlash_deg)
        self.quant_step_deg = float(quant_step_deg)
        self.obs_delay_s = float(obs_delay_s)
        self.ideal = bool(ideal)

        self.servo_lag_pan_deg = 0.0
        self.servo_lag_tilt_deg = 0.0
        self.backlash_pan_out = 0.0
        self.backlash_tilt_out = 0.0
        self.observation_queue = collections.deque(maxlen=8)

    def reset(self):
        """Eyleyici gecmisi ve gecikme kuyrugunu sifirlar."""
        self.servo_lag_pan_deg = 0.0
        self.servo_lag_tilt_deg = 0.0
        self.backlash_pan_out = 0.0
        self.backlash_tilt_out = 0.0
        self.observation_queue.clear()

    def step_command(self, cmd_pan_deg: float, cmd_tilt_deg: float) -> tuple[float, float]:
        """Hedef komuta kuantalama, ZOH lag ve backlash uygulayarak motor pozisyonu uretir."""
        cmd_p = float(cmd_pan_deg)
        cmd_t = float(cmd_tilt_deg)
        if self.ideal:
            self.servo_lag_pan_deg = cmd_p
            self.servo_lag_tilt_deg = cmd_t
            self.backlash_pan_out = cmd_p
            self.backlash_tilt_out = cmd_t
            return cmd_p, cmd_t

        q_step = self.quant_step_deg
        if q_step > 0.0:
            q_pan = round(cmd_p / q_step) * q_step
            q_tilt = round(cmd_t / q_step) * q_step
        else:
            q_pan, q_tilt = cmd_p, cmd_t

        alpha_servo = 1.0 - math.exp(-self.dt / max(1e-4, self.servo_tau))
        self.servo_lag_pan_deg += alpha_servo * (q_pan - self.servo_lag_pan_deg)
        self.servo_lag_tilt_deg += alpha_servo * (q_tilt - self.servo_lag_tilt_deg)

        self.backlash_pan_out = apply_backlash(
            self.servo_lag_pan_deg, self.backlash_pan_out, self.backlash_deg
        )
        self.backlash_tilt_out = apply_backlash(
            self.servo_lag_tilt_deg, self.backlash_tilt_out, self.backlash_deg
        )
        return self.backlash_pan_out, self.backlash_tilt_out

    def push_and_get_observation(self, sim_t: float, sample):
        """Gozlemi kuyruga ekler ve obs_delay_s kadar gecikmeli ornegi (zaman_damgasi, ornek) doner."""
        t_val = float(sim_t)
        self.observation_queue.append((t_val, sample))
        if self.ideal or self.obs_delay_s <= 0.0:
            return t_val, sample

        chosen = self.observation_queue[0]
        tolerance = 0.005
        for item_t, item_sample in reversed(self.observation_queue):
            if (t_val - item_t) >= (self.obs_delay_s - tolerance):
                chosen = (item_t, item_sample)
                break
        return chosen
