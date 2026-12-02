"""
================================================================================
MODUL: GERCEK SISTEM TANILAMA PROFILI (REAL SYSID PROFILE & NONLINEAR ROLLOUT)
================================================================================
Fiziksel taretten toplanan optik kalibrasyon verisinden cikarilan asimetrik servo
parametrelerini (tau_pan, tau_tilt_up, tau_tilt_down, eksen-ayrik backlash,
deadband, kesirli tasima gecikmesi, slew limitleri) tek kaynaktan yonetir ve
cok-adimli acik-cevrim (multi-step rollout) aktüatör modelini saglar.

Eger henuz gercek donanim kalibrasyonu yapilmamissa (sysid_profile.json yoksa),
turret_fcs.config.CONFIG icindeki mevcut varsayilanlara sifir degisiklikle doner.
================================================================================
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

_current_dir = Path(__file__).resolve().parent
_turret_fcs_dir = _current_dir.parent
_project_root = _turret_fcs_dir.parent
for _p in (str(_turret_fcs_dir), str(_project_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from turret_fcs.config import CONFIG
except (ImportError, ValueError):
    from config import CONFIG


DEFAULT_SYSID_PROFILE_PATH = Path(__file__).resolve().parent / "sysid_profile.json"


@dataclass
class SysIDProfile:
    """Gercek taret donanimi icin tanimlanmis eksen-ayrik eyleyici profili."""

    schema_version: str = "1.0"
    source_csv: str = ""
    generated_utc: str = ""
    fit_mode: str = "config_defaults"
    dt_mean_s: float = 1.0 / float(CONFIG.optics.default_fps)
    dt_std_s: float = 0.0
    delay_mean_s: float = float(CONFIG.ballistics.system_latency_s)
    delay_std_s: float = 0.010
    tau_pan_s: float = float(CONFIG.mount.servo_tau)
    tau_tilt_up_s: float = float(CONFIG.mount.servo_tau)
    tau_tilt_down_s: float = float(CONFIG.mount.servo_tau)
    backlash_pan_deg: float = float(CONFIG.actuator.backlash_deg)
    backlash_tilt_deg: float = float(CONFIG.actuator.backlash_deg)
    deadband_pan_deg: float = float(CONFIG.actuator.servo_deadband_deg)
    deadband_tilt_deg: float = float(CONFIG.actuator.servo_deadband_deg)
    gain_pan: float = 1.0
    gain_tilt: float = 1.0
    max_speed_pan_dps: float = float(CONFIG.actuator.max_step_pan_deg * CONFIG.optics.default_fps)
    max_speed_tilt_up_dps: float = float(CONFIG.actuator.max_step_tilt_deg * CONFIG.optics.default_fps)
    max_speed_tilt_down_dps: float = float(CONFIG.actuator.max_step_tilt_deg * CONFIG.optics.default_fps)
    optical_noise_x_px: float = 0.35
    optical_noise_y_px: float = 0.35
    validation_metrics: dict[str, Any] = field(default_factory=dict)


def default_sysid_profile() -> SysIDProfile:
    """CONFIG SSOT varsayilanlariyla ozdes SysIDProfile dondurur."""
    return SysIDProfile()


def _clamp_finite(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(num):
        return float(default)
    return float(max(lo, min(hi, num)))


def _sanitize_profile(profile: SysIDProfile) -> SysIDProfile:
    defaults = default_sysid_profile()
    profile.dt_mean_s = _clamp_finite(profile.dt_mean_s, defaults.dt_mean_s, 0.005, 0.25)
    profile.dt_std_s = _clamp_finite(profile.dt_std_s, defaults.dt_std_s, 0.0, 0.10)
    profile.delay_mean_s = _clamp_finite(profile.delay_mean_s, defaults.delay_mean_s, 0.0, 0.50)
    profile.delay_std_s = _clamp_finite(profile.delay_std_s, defaults.delay_std_s, 0.0, 0.15)
    profile.tau_pan_s = _clamp_finite(profile.tau_pan_s, defaults.tau_pan_s, 0.002, 0.50)
    profile.tau_tilt_up_s = _clamp_finite(profile.tau_tilt_up_s, defaults.tau_tilt_up_s, 0.002, 0.50)
    profile.tau_tilt_down_s = _clamp_finite(profile.tau_tilt_down_s, defaults.tau_tilt_down_s, 0.002, 0.50)
    profile.backlash_pan_deg = _clamp_finite(profile.backlash_pan_deg, defaults.backlash_pan_deg, 0.0, 10.0)
    profile.backlash_tilt_deg = _clamp_finite(profile.backlash_tilt_deg, defaults.backlash_tilt_deg, 0.0, 10.0)
    profile.deadband_pan_deg = _clamp_finite(profile.deadband_pan_deg, defaults.deadband_pan_deg, 0.0, 2.0)
    profile.deadband_tilt_deg = _clamp_finite(profile.deadband_tilt_deg, defaults.deadband_tilt_deg, 0.0, 2.0)
    profile.gain_pan = _clamp_finite(profile.gain_pan, defaults.gain_pan, 0.5, 1.5)
    profile.gain_tilt = _clamp_finite(profile.gain_tilt, defaults.gain_tilt, 0.5, 1.5)
    profile.max_speed_pan_dps = _clamp_finite(profile.max_speed_pan_dps, defaults.max_speed_pan_dps, 5.0, 300.0)
    profile.max_speed_tilt_up_dps = _clamp_finite(
        profile.max_speed_tilt_up_dps, defaults.max_speed_tilt_up_dps, 5.0, 300.0
    )
    profile.max_speed_tilt_down_dps = _clamp_finite(
        profile.max_speed_tilt_down_dps, defaults.max_speed_tilt_down_dps, 5.0, 300.0
    )
    profile.optical_noise_x_px = _clamp_finite(profile.optical_noise_x_px, defaults.optical_noise_x_px, 0.0, 20.0)
    profile.optical_noise_y_px = _clamp_finite(profile.optical_noise_y_px, defaults.optical_noise_y_px, 0.0, 20.0)
    if not isinstance(profile.validation_metrics, dict):
        profile.validation_metrics = {}
    return profile


def load_sysid_profile(path: Path | str | None = None) -> tuple[SysIDProfile, bool]:
    """
    SysID profilini JSON dosyasindan yukler. Dosya yoksa CONFIG varsayilanlarini
    ve loaded=False bayragini dondurur.
    """
    target = DEFAULT_SYSID_PROFILE_PATH if path is None else Path(path)
    if not target.exists():
        return default_sysid_profile(), False

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default_sysid_profile(), False

    if not isinstance(raw, dict):
        return default_sysid_profile(), False

    defaults_dict = asdict(default_sysid_profile())
    merged: dict[str, Any] = {}
    for key, default_val in defaults_dict.items():
        merged[key] = raw.get(key, default_val)

    profile = _sanitize_profile(SysIDProfile(**merged))
    return profile, True


def save_sysid_profile(profile: SysIDProfile, path: Path | str | None = None) -> Path:
    """SysID profilini bicimlendirilmis JSON olarak diske yazar."""
    target = DEFAULT_SYSID_PROFILE_PATH if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_profile(SysIDProfile(**asdict(profile)))
    target.write_text(json.dumps(asdict(clean), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def apply_centered_backlash(target_deg: float, last_output_deg: float, backlash_deg: float) -> float:
    """Merkezlenmis tam genislikli (backlash_deg) mekanik disli boslugu modeli."""
    if backlash_deg <= 0.0:
        return float(target_deg)
    half_bl = 0.5 * float(backlash_deg)
    delta = float(target_deg) - float(last_output_deg)
    if delta > half_bl:
        return float(target_deg) - half_bl
    if delta < -half_bl:
        return float(target_deg) + half_bl
    return float(last_output_deg)


def simulate_axis_rollout(
    cmd_deltas_deg: Sequence[float] | np.ndarray,
    dt_s: float | Sequence[float] | np.ndarray,
    *,
    gain: float = 1.0,
    tau_pos_s: float = 0.030,
    tau_neg_s: float = 0.030,
    backlash_deg: float = 1.61,
    deadband_deg: float = 0.10,
    delay_s: float = 0.090,
    max_speed_pos_dps: float | None = None,
    max_speed_neg_dps: float | None = None,
    init_cmd_deg: float = 0.0,
    init_lag_deg: float = 0.0,
    init_backlash_out_deg: float = 0.0,
    t_arr: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """
    Tek eksen icin dogrusal olmayan cok-adimli (multi-step) acik-cevrim rollout:
      1. Kazanc + opsiyonel yon-ayrik hiz doyumu
      2. Komut biriktirme + STM32 kuantalama/deadband
      3. Yone bagimli (tau_pos / tau_neg) tam ZOH 1. derece servo tepkisi
      4. Merkezlenmis mekanik disli boslugu (backlash)
      5. Kesirli tasima gecikmesi (lineer interpolasyon)
    """
    cmds = np.asarray(cmd_deltas_deg, dtype=np.float64).reshape(-1)
    n = len(cmds)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    if np.ndim(dt_s) == 0:
        dt_vec = np.full(n, max(1e-4, float(dt_s)), dtype=np.float64)
    else:
        dt_vec = np.maximum(1e-4, np.asarray(dt_s, dtype=np.float64).reshape(-1))
        if len(dt_vec) != n:
            raise ValueError(f"dt_s length ({len(dt_vec)}) must match cmd_deltas_deg ({n}).")

    cmd_deg = float(init_cmd_deg)
    lag_deg = float(init_lag_deg)
    bl_out = float(init_backlash_out_deg)

    g = float(gain)
    tau_p = max(1e-4, float(tau_pos_s))
    tau_n = max(1e-4, float(tau_neg_s))
    bl = max(0.0, float(backlash_deg))
    db = max(0.0, float(deadband_deg))
    spd_p = None if max_speed_pos_dps is None else max(1e-3, float(max_speed_pos_dps))
    spd_n = None if max_speed_neg_dps is None else max(1e-3, float(max_speed_neg_dps))

    out_undelayed = np.empty(n, dtype=np.float64)
    for k in range(n):
        dt_k = float(dt_vec[k])
        step = g * float(cmds[k])
        if step >= 0.0 and spd_p is not None:
            step = min(step, spd_p * dt_k)
        elif step < 0.0 and spd_n is not None:
            step = max(step, -spd_n * dt_k)

        cmd_deg += step
        q = round(cmd_deg / db) * db if db > 0.0 else cmd_deg

        tau_k = tau_p if q >= lag_deg else tau_n
        alpha_zoh = 1.0 - math.exp(-dt_k / tau_k)
        lag_deg += alpha_zoh * (q - lag_deg)

        bl_out = apply_centered_backlash(lag_deg, bl_out, bl)
        out_undelayed[k] = bl_out

    d_sec = max(0.0, float(delay_s))
    if d_sec <= 0.0:
        return out_undelayed

    if t_arr is not None:
        t_vec = np.asarray(t_arr, dtype=np.float64).reshape(-1)
        if len(t_vec) != n:
            raise ValueError(f"t_arr length ({len(t_vec)}) must match cmd_deltas_deg ({n}).")
    else:
        t_vec = np.cumsum(dt_vec) - dt_vec[0]

    return np.interp(
        t_vec - d_sec,
        t_vec,
        out_undelayed,
        left=float(out_undelayed[0]),
        right=float(out_undelayed[-1]),
    )
