"""
================================================================================
MODUL: DART OPERATOR KLAVYE GIRDISI VE EYLEM YONETICISI (KEYMAP)
================================================================================
Dart Challenge arayuzunde operatorden gelen tus girdilerini ayristirarak
DartManager uzerinden atis, emniyet (E-Stop), hedef puan/dilim secimi (1-6, T)
ve ruzgar bozucusu (W/X/Z) kontrolunu yonetir.
================================================================================
"""

import time
from typing import Callable, Optional
import numpy as np

from turret_dart.dart_manager import DartManager
from turret_dart.dart_hud import DartHUD
from turret_dart.dartboard_targets import PRESET_TARGETS


def process_key_event(
    key_code: int,
    manager: DartManager,
    hud: DartHUD,
    input_fn: Optional[Callable[[str], str]] = None,
    allow_wind_keys: bool = True,
    now: Optional[float] = None,
) -> bool:
    """Operator klavye girdisini isler."""
    if key_code == -1 or key_code == 255:
        return False

    if getattr(hud, "target_input_active", False):
        if key_code == 32:
            hud.target_input_active = False
            hud.target_input_buffer = ""
            manager.toggle_estop(log_cb=hud.log_event)
            return False
        if key_code == 27:
            hud.target_input_active = False
            hud.target_input_buffer = ""
            hud.log_event("[TARGET] INPUT CANCELLED", (180, 180, 180))
            return False
        if key_code in (10, 13):
            raw = getattr(hud, "target_input_buffer", "").strip()
            hud.target_input_active = False
            hud.target_input_buffer = ""
            if raw:
                manager.set_target_spec(raw, log_cb=hud.log_event)
            return False
        if key_code in (8, 127):
            hud.target_input_buffer = getattr(hud, "target_input_buffer", "")[:-1]
            return False
        if 32 < key_code < 127:
            ch = chr(key_code)
            if ch.isalnum() and len(getattr(hud, "target_input_buffer", "")) < 12:
                hud.target_input_buffer = getattr(hud, "target_input_buffer", "") + ch.upper()
            return False
        return False

    if key_code in (ord("q"), ord("Q"), 27):
        hud.log_event("[SYS] SESSION TERMINATED", (180, 180, 180))
        return True

    if key_code in (ord("y"), ord("Y")):
        t_now = time.monotonic() if now is None else float(now)
        manager.trigger_throw(now=t_now, log_cb=hud.log_event)
        return False

    if key_code in (32, ord("e"), ord("E")):
        manager.toggle_estop(log_cb=hud.log_event)
        return False

    if key_code in (ord("n"), ord("N")):
        t_now = time.monotonic() if now is None else float(now)
        manager.abort_throw(log_cb=hud.log_event, now=t_now)
        return False

    if key_code in (ord("r"), ord("R")):
        manager.reset(log_cb=hud.log_event)
        return False

    # 1-6: Hizli hedef puan/dilim secimi (BULL, T20, D20, T19, T18, D16)
    if ord("1") <= key_code <= ord("6"):
        preset = PRESET_TARGETS.get(key_code - ord("0"))
        if preset is not None:
            t_now = time.monotonic() if now is None else float(now)
            manager.set_target_spec(preset.label, log_cb=hud.log_event, now=t_now)
        return False

    # T: Ozel hedef puan/dilim girisi (orn. T17, D12, 60, 32, S18)
    if key_code in (ord("t"), ord("T")):
        if input_fn is not None:
            try:
                raw = input_fn("[TARGET] Hedef puan/dilim girin (orn. BULL, T20, D16, 57, 32): ")
                t_now = time.monotonic() if now is None else float(now)
                manager.set_target_spec(raw, log_cb=hud.log_event, now=t_now)
            except (EOFError, KeyboardInterrupt):
                pass
        else:
            hud.target_input_active = True
            hud.target_input_buffer = ""
            hud.log_event("[TARGET] TYPE TARGET (e.g. T20, D16, BULL) + ENTER / ESC", (255, 215, 0))
        return False

    # W / X / Z: Ruzgar bozucusu telemetri/ayar (yalnizca simulasyonda allow_wind_keys=True iken)
    if allow_wind_keys and key_code in (ord("w"), ord("W")):
        t_now = time.monotonic() if now is None else float(now)
        new_wind = float(np.clip(round(manager.wind_mps + 0.5, 2), -3.0, 3.0))
        if hasattr(manager, "set_wind"):
            manager.set_wind(new_wind, now=t_now, log_cb=hud.log_event)
        else:
            manager.wind_mps = new_wind
            if hasattr(manager.ballistics, "reset_wind_feedback"):
                manager.ballistics.reset_wind_feedback()
            hud.log_event(f"[WIND] CROSSWIND: {manager.wind_mps:+.1f} m/s", (0, 191, 255))
        return False

    if allow_wind_keys and key_code in (ord("x"), ord("X")):
        t_now = time.monotonic() if now is None else float(now)
        new_wind = float(np.clip(round(manager.wind_mps - 0.5, 2), -3.0, 3.0))
        if hasattr(manager, "set_wind"):
            manager.set_wind(new_wind, now=t_now, log_cb=hud.log_event)
        else:
            manager.wind_mps = new_wind
            if hasattr(manager.ballistics, "reset_wind_feedback"):
                manager.ballistics.reset_wind_feedback()
            hud.log_event(f"[WIND] CROSSWIND: {manager.wind_mps:+.1f} m/s", (0, 191, 255))
        return False

    if allow_wind_keys and key_code in (ord("z"), ord("Z")):
        t_now = time.monotonic() if now is None else float(now)
        if hasattr(manager, "set_wind"):
            manager.set_wind(0.0, now=t_now, log_cb=hud.log_event)
        else:
            manager.wind_mps = 0.0
            if hasattr(manager.ballistics, "reset_wind_feedback"):
                manager.ballistics.reset_wind_feedback()
            hud.log_event("[WIND] CROSSWIND: 0.0 m/s (CALM)", (180, 180, 180))
        return False

    return False
