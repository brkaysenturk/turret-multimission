"""Angajman yoneticisi, tus haritasi ve presenter birim testleri."""
import numpy as np
import pytest

from turret_fcs.engagement import EngagementManager
from turret_fcs.keymap import process_key_event
from turret_fcs.presenter import HUDPresenter
from turret_fcs.fcs_hud import TurretHUD
from turret_fcs.config import FCSState
from turret_fcs.fcs_manager import FCSManager


def test_engagement_manager_transitions():
    """SPINUP -> SETTLE -> FIRING -> RECOVER -> EVAL asamalarini dogrular."""
    em = EngagementManager(
        spinup_time_s=0.20,
        settle_time_s=0.10,
        firing_pulse_s=0.08,
        recovery_time_s=0.20,
        eval_display_time_s=0.50,
    )

    # 1. Kilitli degilken atis reddedilmeli
    ok, reason = em.trigger(now=10.0, is_locked=False, is_range_valid=True)
    assert not ok
    assert "TARGET NOT LOCKED" in reason

    # 2. Menzil gecersizken atis reddedilmeli
    ok, reason = em.trigger(now=10.0, is_locked=True, is_range_valid=False)
    assert not ok
    assert "LIDAR" in reason

    # 2b. Isabet olasiligi %25 altindayken atis reddedilmeli
    ok, reason = em.trigger(now=10.0, is_locked=True, is_range_valid=True, hit_probability=18.5)
    assert not ok
    assert "HIT PROBABILITY TOO LOW" in reason

    # 3. Gecerli sartlarda atis baslamali (SPINUP)
    ok, reason = em.trigger(now=10.0, is_locked=True, is_range_valid=True, hit_probability=65.0)
    assert ok
    state = em.update(now=10.05, is_locked=True)
    assert state.phase == "SPINUP"
    assert state.is_physical_firing is True
    assert 0.0 < state.slew_factor < 1.0

    # 4. SETTLE asamasi (10.0 + 0.20 -> 10.25)
    state = em.update(now=10.25, is_locked=True)
    assert state.phase == "SETTLE"
    assert state.slew_factor == 1.0

    # 5. FIRING asamasi (10.0 + 0.20 + 0.10 -> 10.32)
    state = em.update(now=10.32, is_locked=True)
    assert state.phase == "FIRING"
    assert state.fcs_fire_cmd_state == FCSState.FIRING

    # 6. RECOVER asamasi (10.0 + 0.20 + 0.10 + 0.08 -> 10.45)
    state = em.update(now=10.45, is_locked=True)
    assert state.phase == "RECOVER"
    assert state.is_physical_firing is True

    # 7. EVAL asamasi (10.0 + 0.20 + 0.10 + 0.08 + 0.20 -> 10.65)
    state = em.update(now=10.65, is_locked=True)
    assert state.phase == "EVAL"
    assert state.is_physical_firing is False

    # 8. Oturum tamamlaninca IDLE'a donus (10.0 + 1.08 + 0.50 -> 12.0)
    state = em.update(now=12.0, is_locked=True)
    assert state.phase is None
    assert state.is_active is False

    # 9. Atis oncesi (SPINUP/SETTLE/FIRING) hedef kaybolursa atis iptal edilmeli
    ok, _ = em.trigger(now=20.0, is_locked=True, is_range_valid=True, hit_probability=70.0)
    assert ok
    s_spin = em.update(now=20.10, is_locked=True, target_present=True)
    assert s_spin.phase == "SPINUP"
    s_abort = em.update(now=20.22, is_locked=True, target_present=False)
    assert s_abort.phase is None
    assert s_abort.is_active is False
    assert s_abort.is_physical_firing is False
    assert em.last_abort_reason == "TARGET LOST BEFORE FIRE"

    # 10. now=0.0 guvenligi ve FIRING darbesi sirasinda hedef kaybolsa bile iptal edilmemesi
    em_zero = EngagementManager()
    ok_trig, _ = em_zero.trigger(now=0.0, is_locked=True, is_range_valid=True, hit_probability=80.0)
    assert ok_trig is True
    assert em_zero.is_firing_sequence is True
    assert em_zero.update(now=em_zero.spinup_duration + 0.02, is_locked=True, target_present=True).phase == "SETTLE"
    st_fire = em_zero.update(
        now=em_zero.spinup_duration + em_zero.settle_time_s + 0.02, is_locked=False, target_present=False
    )
    assert st_fire.phase == "FIRING"


def test_keymap_events_and_entrypoint_contracts():
    """Operator klavye girdilerini, idle cagrilari ve giris noktalari AST sozlesmelerini dogrular."""
    import ast
    from pathlib import Path

    fcs = FCSManager(control_mode="P")
    em = EngagementManager()
    events = []

    def log_cb(msg, color):
        events.append(msg)

    # 1. Mod degisimi (M)
    should_exit, estop = process_key_event(ord("m"), fcs, em, False, 10.0, True, log_cb)
    assert not should_exit
    assert fcs.control_mode == "RL"
    assert any("RL CONTROLLER" in e for e in events)

    # 2. Devriye ac/kapa (P)
    process_key_event(ord("p"), fcs, em, False, 10.0, True, log_cb)
    assert fcs.patrol_enabled is True

    # 3. Acil fren (Space) - devriyeyi ve kilidi kesin sifirlamalidir
    fcs.lock_mgr.is_locked = True
    _, estop = process_key_event(32, fcs, em, False, 10.0, True, log_cb)
    assert estop is True
    assert fcs.patrol_enabled is False
    assert fcs.is_locked is False

    # 4. Acil frenden cikis (Space) - temiz baslangic saglanir
    _, estop = process_key_event(32, fcs, em, True, 11.0, True, log_cb)
    assert estop is False
    assert fcs.is_locked is False

    # 5. webots_turret_fcs.py (-1 idle), gercek tanimsiz tus ('x') ve atesleme ('y') sozlesmesi
    should_exit_idle, is_estop_idle = process_key_event(
        key_code=-1, fcs=fcs, engagement=em, is_estop=False, now=12.0,
        is_range_valid=True, log_event_cb=log_cb,
    )
    assert should_exit_idle is False and is_estop_idle is False

    events_before = len(events)
    should_exit_unmapped, estop_unmapped = process_key_event(
        key_code=ord("x"), fcs=fcs, engagement=em, is_estop=False, now=12.0,
        is_range_valid=True, log_event_cb=log_cb,
    )
    assert should_exit_unmapped is False
    assert estop_unmapped is False
    assert len(events) == events_before

    # 'y' tusu kilitsizken reddedilmeli, kilitli + menzilli iken atisi baslatmali
    should_exit_fire_no_lock, _ = process_key_event(
        key_code=ord("y"), fcs=fcs, engagement=em, is_estop=False, now=12.0,
        is_range_valid=True, log_event_cb=log_cb,
    )
    assert should_exit_fire_no_lock is False
    assert em.is_firing_sequence is False
    assert any("TARGET NOT LOCKED" in e for e in events)

    fcs.lock_mgr.is_locked = True
    fcs.lock_mgr.hit_probability = 80.0
    process_key_event(
        key_code=ord("y"), fcs=fcs, engagement=em, is_estop=False, now=12.0,
        is_range_valid=True, log_event_cb=log_cb,
    )
    assert em.is_firing_sequence is True
    em.abort()

    # 6. Cikis (Q)
    should_exit, _ = process_key_event(ord("q"), fcs, em, estop, 10.0, True, log_cb)
    assert should_exit is True

    # 6b. Aktif atis sekansinda M ve F tuslari kilitlenmeli
    fcs_busy = FCSManager(control_mode="P")
    em_busy = EngagementManager()
    assert em_busy.trigger(now=10.0, is_locked=True, is_range_valid=True, hit_probability=80.0)[0] is True
    busy_events = []
    process_key_event(ord("m"), fcs_busy, em_busy, False, 10.05, True, lambda m, c: busy_events.append(m))
    assert fcs_busy.control_mode == "P"
    assert any("CANNOT SWITCH MODE" in e for e in busy_events)
    vff_before = fcs_busy.vff.enabled
    process_key_event(
        ord("f"), fcs_busy, em_busy, False, 10.05, True, lambda m, c: busy_events.append(m), allow_vff_toggle=True
    )
    assert fcs_busy.vff.enabled == vff_before
    assert any("CANNOT TOGGLE VFF" in e for e in busy_events)

    # 7. main.py ve turret_fcs.py AST cagri imzasi analizi
    project_root = Path(__file__).resolve().parents[2]
    required_kws = {
        "key_code", "fcs", "engagement", "is_estop", "now",
        "is_range_valid", "log_event_cb",
    }
    for rel_path in ["turret_fcs/main.py", "webots/controllers/webots_turret_fcs/webots_turret_fcs.py"]:
        file_path = project_root / rel_path
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        call_found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "process_key_event":
                call_found = True
                actual_kws = {kw.arg for kw in node.keywords}
                assert required_kws.issubset(actual_kws), f"{rel_path} eksik anahtar sozcuk: {required_kws - actual_kws}"
        assert call_found, f"{rel_path} icinde process_key_event cagrisi bulunamadi"


def test_fcs_keymap_vff_f_key_toggle_in_p_mode_only():
    """P modunda [F] tusuyla Kalman VFF darbesiz acilip kapanmali; RL modunda engellenmelidir."""
    fcs = FCSManager(control_mode="P")
    eng = EngagementManager()
    logs = []

    def log_cb(msg, color=(255, 255, 255)):
        logs.append((msg, color))

    # 1. allow_vff_toggle=False: 'F'/'f' yok sayilir
    initial_enabled = fcs.vff.enabled
    process_key_event(ord("f"), fcs, eng, False, 1.0, True, log_event_cb=log_cb)
    process_key_event(ord("F"), fcs, eng, False, 1.1, True, log_event_cb=log_cb)
    assert fcs.vff.enabled is initial_enabled
    assert logs == []

    # 2. allow_vff_toggle=True ve P modunda: darbesiz gecis (last_vff sifirlanir)
    fcs.vff.set_enabled(True)
    fcs.vff.last_vff_pan_deg_s = 4.5
    fcs.vff.last_vff_tilt_deg_s = -2.0

    process_key_event(ord("f"), fcs, eng, False, 1.2, True, log_event_cb=log_cb, allow_vff_toggle=True)
    assert fcs.vff.enabled is False
    assert fcs.vff.last_vff_pan_deg_s == 0.0
    assert fcs.vff.last_vff_tilt_deg_s == 0.0
    assert "DISABLED" in logs[-1][0]

    process_key_event(ord("F"), fcs, eng, False, 1.3, True, log_event_cb=log_cb, allow_vff_toggle=True)
    assert fcs.vff.enabled is True
    assert "ENABLED" in logs[-1][0]

    # 3. RL modunda F tusu VFF durumunu degistirmemeli
    fcs.control_mode = "RL"
    prev_vff = fcs.vff.enabled
    process_key_event(ord("f"), fcs, eng, False, 1.4, True, log_event_cb=log_cb, allow_vff_toggle=True)
    assert fcs.vff.enabled is prev_vff
    assert "ONLY AVAILABLE IN P MODE" in logs[-1][0]


def test_hud_presenter_render():
    """HUDPresenter render isleminin hedefli, hedefsiz ve geri beslemeli sozlesmelerini dogrular."""
    hud = TurretHUD()
    presenter = HUDPresenter(hud)
    fcs = FCSManager(control_mode="P")
    em = EngagementManager()

    state = em.update(now=0.0, is_locked=False)

    # 1. Hedef yokken render
    frame_idle = np.zeros((720, 1280, 3), dtype=np.uint8)
    presenter.render(
        frame=frame_idle,
        fcs=fcs,
        engagement_state=state,
        target_box=None,
        center_x=640,
        center_y=360,
        fps=30.0,
        dist_cm=250,
        strength=1200,
        is_estop=False,
    )
    assert frame_idle.shape == (720, 1280, 3)
    assert frame_idle.sum() > 0

    # 2. Hedef varken render (kilitli degilken takip cizgisi cizilir)
    frame_target = np.zeros((720, 1280, 3), dtype=np.uint8)
    presenter.render(
        frame=frame_target,
        fcs=fcs,
        engagement_state=state,
        target_box=(600, 340, 680, 420),
        center_x=640,
        center_y=360,
        fps=30.0,
        dist_cm=250,
        strength=1200,
        is_estop=False,
        hit_feedback=None,
    )
    assert frame_target.shape == (720, 1280, 3)
    assert frame_target.sum() > 0
    assert not np.array_equal(frame_idle, frame_target)

    # 3. Atis sonrasi merkeze donus (RTB) durumunda render farkli HUD icerigi uretmeli
    frame_rtb = np.zeros((720, 1280, 3), dtype=np.uint8)
    fcs.is_returning_to_center = True
    fcs.patrol_status = "RTB CENTER (8.5 deg)"
    presenter.render(
        frame=frame_rtb,
        fcs=fcs,
        engagement_state=state,
        target_box=None,
        center_x=640,
        center_y=360,
        fps=30.0,
        dist_cm=0,
        strength=0,
        is_estop=False,
        hit_feedback=None,
    )
    assert frame_rtb.shape == (720, 1280, 3)
    assert frame_rtb.sum() > 0
    assert not np.array_equal(frame_idle, frame_rtb)


def test_engagement_double_trigger_spinup_abort_and_extra_keys():
    """Cift tetikleme reddi, SPINUP hedef kaybi iptali ve N/R/ESC/E-Stop/M fallback tuslari dogrulanir."""
    em = EngagementManager()
    ok1, _ = em.trigger(now=0.0, is_locked=True, is_range_valid=True, hit_probability=90.0)
    assert ok1 is True
    ok2, msg2 = em.trigger(now=0.01, is_locked=True, is_range_valid=True, hit_probability=90.0)
    assert ok2 is False
    assert "ALREADY IN PROGRESS" in msg2

    # SPINUP fazinda hedef kaybolursa atis iptal edilmeli
    st = em.update(now=0.02, is_locked=True, target_present=False)
    assert st.is_active is False
    assert em.is_firing_sequence is False
    assert em.last_abort_reason == "TARGET LOST BEFORE FIRE"

    # N tusu tareti sifirlarken fiziksel/yazilimsal poz ve ego_model'i korumali
    fcs = FCSManager(control_mode="P")
    fcs.sync_turret_pose(14.5, -3.2, force=True)
    fcs.lock_mgr.is_locked = True
    events = []

    def log_cb(msg, color):
        events.append(msg)

    em.trigger(now=1.0, is_locked=True, is_range_valid=True, hit_probability=90.0)
    process_key_event(ord("n"), fcs, em, False, 1.05, True, log_cb)
    assert fcs.is_locked is False
    assert em.is_firing_sequence is False
    assert fcs.turret_pan_deg == pytest.approx(14.5)
    assert fcs.turret_tilt_deg == pytest.approx(-3.2)

    # E-Stop aktifken P ve Y reddedilmeli
    _, estop_p = process_key_event(ord("p"), fcs, em, True, 2.0, True, log_cb)
    assert estop_p is True and fcs.patrol_enabled is False
    fcs.lock_mgr.is_locked = True
    fcs.lock_mgr.hit_probability = 90.0
    process_key_event(ord("y"), fcs, em, True, 2.0, True, log_cb)
    assert em.is_firing_sequence is False
    assert any("CANNOT FIRE - E-STOP" in m for m in events)

    # M ile RL yuklenemezse P modunda kalmali; yukluyse RL -> P gecisi calismali
    fcs_no_rl = FCSManager(control_mode="P")
    fcs_no_rl.rl_controller = type("DummyRL", (), {"is_loaded": False, "reset": lambda self: None})()
    process_key_event(ord("m"), fcs_no_rl, em, False, 2.5, True, log_cb)
    assert fcs_no_rl.control_mode == "P"
    assert any("STAYING IN P" in m for m in events)

    process_key_event(ord("m"), fcs, em, False, 3.0, True, log_cb)
    assert fcs.control_mode == "RL"
    process_key_event(ord("m"), fcs, em, False, 3.5, True, log_cb)
    assert fcs.control_mode == "P"

    # R temizler ve ESC (27) cikis dondurur
    em.trigger(now=4.0, is_locked=True, is_range_valid=True, hit_probability=90.0)
    process_key_event(ord("r"), fcs, em, False, 4.05, True, log_cb)
    assert em.is_firing_sequence is False
    should_exit, _ = process_key_event(27, fcs, em, False, 4.1, True, log_cb)
    assert should_exit is True
