"""TurretEnv Gymnasium simulasyon ortami ve disli boslugu (backlash) birim testleri."""
import numpy as np
import pytest

from turret_fcs.rl.turret_env import TurretEnv


def test_turret_env_backlash_does_not_eat_deadband():
    """Simulasyon ortaminda backlash tam genisligini, sifir baslangic turevini ve aci sinirini dogrular."""
    env = TurretEnv(enable_randomization=False, backlash_deg=1.20)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    # Ilk sifirlama aninda kuyruktaki d_err bilesenleri 0.0 olmali (turev sicramasi yok)
    assert obs[2] == pytest.approx(0.0, abs=1e-6)
    assert obs[3] == pytest.approx(0.0, abs=1e-6)

    # Merkezlenmis play operatoru: toplam bosluk tam 1.20 deg (yarim bant 0.60 deg)
    assert env._apply_backlash(0.55, 0.0) == pytest.approx(0.0)
    fwd = env._apply_backlash(2.00, 0.0)
    assert fwd == pytest.approx(1.40)  # 2.00 - 0.60
    assert env._apply_backlash(0.85, fwd) == pytest.approx(1.40)  # 1.20 deg ters bosluk icinde sabit
    assert env._apply_backlash(0.20, fwd) == pytest.approx(0.80)  # 0.20 + 0.60 -> tam cikis

    env.cmd_pan_deg = 0.0
    env.servo_lag_pan_deg = 0.0
    env.backlash_pan_out = 0.0
    env.turret_pan = 0.0
    env.actual_pan_step = 0.0
    env.last_action = np.zeros(2, dtype=np.float32)

    # Yarim backlash (0.60 deg) asilana kadar cikis sabit kalmali
    env.step(np.array([0.4, 0.0], dtype=np.float32))
    assert env.servo_lag_pan_deg < 0.60
    assert env.turret_pan == pytest.approx(0.0)

    # Bosluk tukenince gercek donus baslamali
    for _ in range(3):
        obs_step, _, _, _, _ = env.step(np.array([1.0, 0.0], dtype=np.float32))
        assert env.observation_space.contains(obs_step)
    assert env.turret_pan > 0.0

    # >90 deg yan hedef tekilliginde (tan) hedef yanlis tarafa isinlanmamali
    env.turret_pan = -45.0
    env.target_pos_3d = np.array([2.0, 0.0, 0.5], dtype=np.float32)
    s_obs = env._get_sensor_obs()
    assert s_obs[0] == pytest.approx(1.5)
