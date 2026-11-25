"""
================================================================================
MODUL: OPERATOR KLAVYE GIRDISI VE EYLEM YONETICISI (KEYMAP)
================================================================================
Bu modul, OpenCV ve Webots ortamlarinda operatorden gelen tus girdilerini
ayristirarak FCS, atis kontrol ve guvenlik mekanizmalarini tetikler.
================================================================================
"""

from typing import Tuple, Callable, Optional


def process_key_event(
    key_code: int,
    fcs,
    engagement,
    is_estop: bool,
    now: float,
    is_range_valid: bool,
    log_event_cb: Optional[Callable[[str, Tuple[int, int, int]], None]] = None,
    allow_dob_toggle: bool = False,
) -> Tuple[bool, bool]:
    """
    Operator tus kodunu isler.

    Returns:
        (should_exit: bool, new_is_estop: bool)
    """
    if key_code == -1:
        return False, is_estop

    def log(msg, color=(200, 210, 220)):
        if log_event_cb is not None:
            log_event_cb(msg, color)

    # 1. Cikis (Q veya ESC)
    if key_code in (ord("q"), ord("Q"), 27):
        log("[SYS] SESSION TERMINATED", color=(180, 180, 180))
        return True, is_estop

    # 2. Kontrol Modu Gecisi (M)
    if key_code in (ord("m"), ord("M")):
        if getattr(engagement, "is_firing_sequence", False):
            log("[MODE] CANNOT SWITCH MODE DURING ENGAGEMENT", color=(0, 0, 255))
            return False, is_estop
        if fcs.control_mode == "P":
            if getattr(fcs, "rl_controller", None) is None:
                fcs._init_rl()
            if getattr(fcs, "rl_controller", None) is not None and fcs.rl_controller.is_loaded:
                fcs.control_mode = "RL"
                if hasattr(fcs, "p_controller") and fcs.p_controller is not None:
                    fcs.p_controller.reset()
                if hasattr(fcs, "dob") and fcs.dob is not None:
                    fcs.dob.reset()
                fcs.rl_controller.reset()
                log("[MODE] RL CONTROLLER ACTIVE", color=(0, 215, 255))
            else:
                fcs.control_mode = "P"
                log("[MODE] RL MODEL NOT LOADED - STAYING IN P", color=(0, 0, 255))
        else:
            fcs.control_mode = "P"
            if hasattr(fcs, "p_controller") and fcs.p_controller is not None:
                fcs.p_controller.reset()
            if hasattr(fcs, "dob") and fcs.dob is not None:
                fcs.dob.reset()
            if getattr(fcs, "rl_controller", None) is not None:
                fcs.rl_controller.reset()
            log("[MODE] P CONTROLLER ACTIVE", color=(0, 215, 255))

    # 3. Akilli Devriye Modu (P)
    elif key_code in (ord("p"), ord("P")):
        fcs.patrol_enabled = not fcs.patrol_enabled
        if fcs.patrol_enabled:
            p_text = "ENABLED"
            p_color = (0, 255, 128)
        else:
            p_text = "DISABLED"
            p_color = (180, 180, 180)
            if hasattr(fcs, "patrol") and fcs.patrol is not None:
                fcs.patrol.reset()
            fcs.patrol_status = "STANDBY"
        log(f"[PATROL] {p_text}", color=p_color)

    # 4. Mandalli Acil Durdurma (Space)
    elif key_code == 32:
        new_estop = not is_estop
        if new_estop:
            fcs.patrol_enabled = False
            if hasattr(fcs, "patrol") and fcs.patrol is not None:
                fcs.patrol.reset()
            fcs.patrol_status = "STANDBY"
            fcs.reset()
            engagement.abort()
            log("[E-STOP] MOTORS HALTED & ZEROED", color=(0, 0, 255))
        else:
            fcs.reset()
            log("[E-STOP] DISENGAGED - RESUMING FCS", color=(0, 255, 128))
        return False, new_estop

    # 5. Angajman ve Atis Tetikleme (Y)
    elif key_code in (ord("y"), ord("Y")):
        if is_estop:
            log("[WARN] CANNOT FIRE - E-STOP ACTIVE", color=(0, 0, 255))
        else:
            ok, reason = engagement.trigger(
                now=now,
                is_locked=fcs.is_locked,
                is_range_valid=is_range_valid,
                hit_probability=getattr(fcs, "hit_probability", None),
            )
            if ok:
                log(f"[FIRE] {reason}", color=(0, 215, 255))
            else:
                log(f"[WARN] {reason}", color=(0, 0, 255))

    # 6. Kilit Birakma / Manuel Devre Disi (N)
    elif key_code in (ord("n"), ord("N")):
        fcs.reset()
        engagement.abort()
        log("[LOCK] TARGET DISENGAGED BY OPERATOR", color=(180, 180, 180))

    # 7. Manuel Takipci ve Filtre Bellek Sifirlama (R)
    elif key_code in (ord("r"), ord("R")):
        fcs.reset()
        engagement.abort()
        log("[TRACKER] SYSTEM FILTERS FLUSHED", color=(0, 215, 255))

    # 8. Disturbance Observer Ac/Kapat (O - P Modu)
    elif allow_dob_toggle and key_code in (ord("o"), ord("O")):
        if getattr(engagement, "is_firing_sequence", False):
            log("[DOB] CANNOT TOGGLE DOB DURING ENGAGEMENT", color=(0, 0, 255))
            return False, is_estop
        if fcs.control_mode != "P":
            log("[DOB] ONLY AVAILABLE IN P MODE (PRESS M)", color=(180, 180, 180))
        else:
            dob = getattr(fcs, "dob", None)
            if dob is not None:
                next_state = not bool(dob.enabled)
                if hasattr(dob, "set_enabled"):
                    dob.set_enabled(next_state)
                else:
                    dob.enabled = next_state
                    dob.reset()
                if dob.enabled:
                    log("[DOB] OBSERVER ENABLED (P+DOB)", color=(0, 255, 128))
                else:
                    log("[DOB] OBSERVER DISABLED (PURE P)", color=(0, 215, 255))

    return False, is_estop
