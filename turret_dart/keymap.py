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
from typing import Callable
import numpy as np

from turret_dart.dart_manager import DartManager
from turret_dart.dart_hud import DartHUD
from turret_dart.dartboard_targets import PRESET_TARGETS


def process_key_event(
    key_code: int,
    manager: DartManager,
    hud: DartHUD,
    input_fn: Callable[[str], str] = input,
) -> bool:
    """Operator klavye girdisini isler."""
    if key_code == -1 or key_code == 255:
        return False

    if key_code in (ord("q"), ord("Q"), 27):
        hud.log_event("[SYS] SESSION TERMINATED (EXIT)", (180, 180, 180))
        return True

    if key_code in (ord("y"), ord("Y")):
        manager.trigger_throw(now=time.time(), log_cb=hud.log_event)
        return False

    if key_code in (32, ord("e"), ord("E")):
        manager.toggle_estop(log_cb=hud.log_event)
        return False

    if key_code in (ord("n"), ord("N")):
        manager.abort_throw(log_cb=hud.log_event)
        return False

    if key_code in (ord("r"), ord("R")):
        manager.reset(log_cb=hud.log_event)
        return False

    # 1-6: Hizli hedef puan/dilim secimi (BULL, T20, D20, T19, T18, D16)
    if ord("1") <= key_code <= ord("6"):
        preset = PRESET_TARGETS.get(key_code - ord("0"))
        if preset is not None:
            manager.set_target_spec(preset.label, log_cb=hud.log_event)
        return False

    # T: Ozel hedef puan/dilim girisi (orn. T17, D12, 60, 32, S18)
    if key_code in (ord("t"), ord("T")):
        try:
            raw = input_fn("[TARGET] Hedef puan/dilim girin (orn. BULL, T20, D16, 57, 32): ")
            manager.set_target_spec(raw, log_cb=hud.log_event)
        except (EOFError, KeyboardInterrupt):
            pass
        return False

    # W / X / Z: Ruzgar bozucusu telemetri/ayar (+0.5 / -0.5 / 0.0 m/s)
    if key_code in (ord("w"), ord("W")):
        manager.wind_mps = float(np.clip(round(manager.wind_mps + 0.5, 2), -3.0, 3.0))
        hud.log_event(f"[WIND] CROSSWIND: {manager.wind_mps:+.1f} m/s", (0, 191, 255))
        return False

    if key_code in (ord("x"), ord("X")):
        manager.wind_mps = float(np.clip(round(manager.wind_mps - 0.5, 2), -3.0, 3.0))
        hud.log_event(f"[WIND] CROSSWIND: {manager.wind_mps:+.1f} m/s", (0, 191, 255))
        return False

    if key_code in (ord("z"), ord("Z")):
        manager.wind_mps = 0.0
        hud.log_event("[WIND] CROSSWIND: 0.0 m/s (CALM)", (180, 180, 180))
        return False

    return False
