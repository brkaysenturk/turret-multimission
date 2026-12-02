"""Webots tuning: kontrolcu override, kırpma uyarısı ve profil tavanları."""
import json

import pytest

from turret_fcs.fcs_manager import FCSManager
from webots.controllers.webots_turret_fcs.webots_tuning import LIMITS, apply_tuning, load_tuning


def _write_tuning(tmp_path, payload):
    path = tmp_path / "tuning.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _no_ambient_profile(monkeypatch):
    monkeypatch.delenv("WEBOTS_BALLOON_PROFILE", raising=False)


def test_webots_tuning_application_clamping_and_profiles(tmp_path, monkeypatch, capsys):
    """Canli kazanc guncellemesi, profil tavan kirpmalari ve uyari mesajlarini dogrular."""
    # 1. Kontrolcü kazançlarının canlı güncellenmesi
    fcs = FCSManager("P")
    apply_tuning(
        fcs,
        {"label": "test", "kp_pan": 0.22, "kp_tilt": 0.11, "max_output_deg": 1.2},
    )
    assert fcs.p_controller.kp_frame_pan == pytest.approx(0.22)
    assert fcs.p_controller.kp_frame_tilt == pytest.approx(0.11)
    assert fcs.p_controller.max_output == pytest.approx(1.2)
    assert not hasattr(fcs.p_controller, "velocity_ff_gain")

    # 2. Profil tavanı aşımında otomatik kırpma ve görünür uyarı
    path = _write_tuning(tmp_path, {"kp_pan": 0.35})
    monkeypatch.setenv("WEBOTS_TUNING_JSON", str(path))
    monkeypatch.setenv("WEBOTS_BALLOON_PROFILE", "2")
    assert load_tuning()["kp_pan"] == pytest.approx(0.32)
    assert "TUNE UYARI" in capsys.readouterr().out

    # 3. Global limit tavanı kırpması
    path = _write_tuning(tmp_path, {"kp_pan": 0.90})
    monkeypatch.setenv("WEBOTS_TUNING_JSON", str(path))
    monkeypatch.setenv("WEBOTS_BALLOON_PROFILE", "0")
    assert load_tuning()["kp_pan"] == pytest.approx(LIMITS["kp_pan"][1])

    # 4. Tum profillerin tavan sinirlama haritasi
    path_prof = _write_tuning(tmp_path, {"kp_pan": 0.30, "kp_tilt": 0.13})
    monkeypatch.setenv("WEBOTS_TUNING_JSON", str(path_prof))
    expected = {"0": 0.30, "2": 0.30, "3": 0.25, "4": 0.15, "5": 0.27, "7": 0.30}
    for profile, value in expected.items():
        monkeypatch.setenv("WEBOTS_BALLOON_PROFILE", profile)
        assert load_tuning()["kp_pan"] == pytest.approx(value)

    # 5. Kalman VFF parametrelerinin load_tuning() tarafindan korunup apply_tuning() ile aktarilmasi
    path_vff = _write_tuning(
        tmp_path,
        {
            "vff_enabled": 1.0,
            "vff_gain": 0.65,
            "max_vff_speed_deg_s": 18.0,
            "vff_deadband_low_deg_s": 1.5,
            "vff_deadband_high_deg_s": 3.5,
        },
    )
    monkeypatch.setenv("WEBOTS_TUNING_JSON", str(path_vff))
    monkeypatch.setenv("WEBOTS_BALLOON_PROFILE", "0")
    loaded_vff = load_tuning()
    assert loaded_vff["vff_gain"] == pytest.approx(0.65)
    assert loaded_vff["vff_deadband_low_deg_s"] == pytest.approx(1.5)
    assert loaded_vff["vff_deadband_high_deg_s"] == pytest.approx(3.5)
    apply_tuning(fcs, loaded_vff)
    assert fcs.vff.enabled is True
    assert fcs.vff.gain == pytest.approx(0.65)
    assert fcs.vff.max_speed_deg_s == pytest.approx(18.0)
    assert fcs.vff.deadband_low_deg_s == pytest.approx(1.5)
    assert fcs.vff.deadband_high_deg_s == pytest.approx(3.5)


def test_webots_tuning_rl_ignore_limits_corrupt_json_and_vff_floor(tmp_path, monkeypatch):
    """RLController dallari, WEBOTS_IGNORE_PROFILE_LIMITS, bozuk JSON ve VFF deadband sinirini dogrular."""
    fcs_rl = FCSManager("RL")
    fcs_rl._init_rl()
    if fcs_rl.rl_controller is None:
        pytest.skip("RL modeli bulunamadi")

    tuned = apply_tuning(
        fcs_rl,
        {
            "rl_in_flight_damping": 0.42,
            "rl_deadband_pan_deg": 0.21,
            "rl_deadband_tilt_deg": 0.19,
            "rl_cmd_accel_pan_deg_s2": 300.0,
            "rl_cmd_accel_tilt_deg_s2": 150.0,
            "reversal_damping": 0.85,
            "taper_pan_deg": 0.12,
            "taper_tilt_deg": 0.14,
            "d_err_ema_alpha": 0.65,
            "vff_deadband_low_deg_s": 4.0,
            "vff_deadband_high_deg_s": 3.0,  # low + 0.1 altinda verilince yukari cekilmeli
        },
    )
    assert tuned["reversal_damping"] == pytest.approx(0.85)
    assert fcs_rl.rl_controller.in_flight_damping == pytest.approx(0.42)
    assert fcs_rl.rl_controller.deadband_pan_deg == pytest.approx(0.21)
    assert fcs_rl.rl_controller.cmd_accel_tilt_deg_s2 == pytest.approx(150.0)
    assert fcs_rl.rl_controller.reversal_damping == pytest.approx(0.85)
    assert fcs_rl.vff.deadband_high_deg_s == pytest.approx(4.1)

    # WEBOTS_IGNORE_PROFILE_LIMITS=1 iken profil-4 tavanina (0.15) takilmadan global limite kadar izin verilmeli
    p_path = _write_tuning(tmp_path, {"kp_pan": 0.28})
    monkeypatch.setenv("WEBOTS_TUNING_JSON", str(p_path))
    monkeypatch.setenv("WEBOTS_BALLOON_PROFILE", "4")
    monkeypatch.setenv("WEBOTS_IGNORE_PROFILE_LIMITS", "1")
    assert load_tuning()["kp_pan"] == pytest.approx(0.28)

    from webots.controllers.webots_turret_fcs.webots_tuning import DEFAULTS

    # Bozuk JSON ve sayisal olmayan alan DEFAULTS'a guvenli dusmeli
    bad_json = tmp_path / "bad_tune.json"
    bad_json.write_text("{broken", encoding="utf-8")
    monkeypatch.setenv("WEBOTS_TUNING_JSON", str(bad_json))
    assert load_tuning()["kp_pan"] == pytest.approx(DEFAULTS["kp_pan"])

    non_num = _write_tuning(tmp_path, {"kp_pan": "abc"})
    monkeypatch.setenv("WEBOTS_TUNING_JSON", str(non_num))
    assert load_tuning()["kp_pan"] == pytest.approx(DEFAULTS["kp_pan"])
