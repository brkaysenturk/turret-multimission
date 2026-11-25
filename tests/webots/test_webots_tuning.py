"""Webots tuning: kontrolcu override, kırpma uyarısı ve profil tavanları."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webots" / "controllers" / "webots_turret_fcs"))

from turret_fcs.fcs_manager import FCSManager
from webots_tuning import LIMITS, apply_tuning, load_tuning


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
