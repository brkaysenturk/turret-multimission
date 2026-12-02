"""Uretim RL kontrolcusu konsolide testleri (Yol A: 15-D Saf Simetrik PPO)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from turret_fcs.config import CONFIG
from turret_fcs.fcs_manager import FCSManager
from turret_fcs.rl_controller import RLController, make_symmetry_sign_mask, rate_scaled_step_limits


class _FakeModel:
    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.float32)
        self.last_obs = None

    def predict(self, obs, deterministic=True):
        self.last_obs = np.asarray(obs, dtype=np.float32)
        return self.action, None


def test_rl_policy_loading_and_manager_wiring():
    """FCSManager entegrasyonu, 15-D simetrik NumPy politika yuklenmesi ve guvenlik limitlerini dogrular."""
    # 1. FCSManager wiring
    manager = FCSManager("RL")
    assert isinstance(manager.rl_controller, RLController)

    # 2. Varsayilan 15-D Saf Simetrik NumPy politika modeli
    rl = RLController()
    assert rl.is_loaded, rl.load_error
    assert rl.policy_format == "numpy"
    assert (rl.model.obs_dim, rl.model.act_dim) == (15, 2)
    assert rl.model.symmetric is True
    # Sifir hatada her mesafe icin cikis matematiksel olarak tam 0.0 olmali
    for dist_norm in (-1.0, 0.0, 1.0):
        zero_obs = np.zeros(15, dtype=np.float32)
        zero_obs[4] = dist_norm
        action, _ = rl.model.predict(zero_obs)
        assert action.shape == (2,)
        assert np.allclose(action, 0.0, atol=1e-7)
    # Tam tek-fonksiyon simetrisi: pi(x * SIGN_MASK) == -pi(x)
    mask = make_symmetry_sign_mask(15)
    sample = np.linspace(-0.35, 0.35, 15, dtype=np.float32)
    a_pos, _ = rl.model.predict(sample)
    a_neg, _ = rl.model.predict(sample * mask)
    assert np.allclose(a_pos, -a_neg, atol=1e-6)
    assert np.all(np.isfinite(a_pos))
    assert np.all(np.abs(a_pos) <= 1.0)

    # 4. SB3 .zip sarmalayicisinin .npz ile ayni tek-fonksiyon simetrisini uyguladigini dogrula
    from turret_fcs.rl_controller import _SymmetricSB3Policy

    class _AsymSB3:
        def predict(self, obs, deterministic=True):
            bias = np.array([0.4, -0.3], dtype=np.float32)
            return bias + 0.5 * obs[:2], None

    sym = _SymmetricSB3Policy(_AsymSB3(), 15)
    z = np.zeros(15, dtype=np.float32)
    z[4] = 0.25
    a_z, _ = sym.predict(z)
    assert np.allclose(a_z, 0.0, atol=1e-6)
    s_vec = np.linspace(-0.2, 0.3, 15, dtype=np.float32)
    a1, _ = sym.predict(s_vec)
    a2, _ = sym.predict(s_vec * mask)
    assert np.allclose(a1, -a2, atol=1e-6)

    # 3. Yuklenmemis denetleyici guvenligi ve P-blend yoklugu
    unloaded = RLController(auto_load=False)
    assert unloaded.is_loaded is False
    assert unloaded.predict_angles(700, 300, 640, 360, 1280, 720, 0, 0, 2.0, 0, 0, 0.033) == (0.0, 0.0)
    assert not hasattr(unloaded, "blend_with_p")
    assert not hasattr(unloaded, "blend_commands")


def test_rl_observation_and_action_history():
    """15-Boyutlu durum gozlem vektoru, 4-adimli eylem gecmisi ve disli yonu akisini dogrular."""
    fake = _FakeModel([0.5, -0.25])
    rl = RLController(
        auto_load=False, soft_deadband_enabled=False,
        cmd_accel_pan_deg_s2=2000.0, cmd_accel_tilt_deg_s2=2000.0,
    )
    rl.model = fake
    rl.is_loaded = True

    d_pan, d_tilt = rl.predict_angles(
        700.0, 360.0, 640.0, 360.0, 1280.0, 720.0,
        0.0, 0.0, 2.0, 0.0, 0.0, 0.03333,
    )
    assert fake.last_obs.shape == (15,)
    assert fake.last_obs[0] == pytest.approx(60.0 / 640.0)
    assert d_pan == pytest.approx(0.5 * CONFIG.actuator.max_step_pan_deg)
    assert d_tilt == pytest.approx(-0.25 * CONFIG.actuator.max_step_tilt_deg)
    assert rl.act_hist_1 == pytest.approx([0.5, -0.25], abs=1e-6)
    assert len(rl.act_history) == 4


def test_rl_deadband_taper_and_reversal_damping():
    """Olu bolge, yumusak taper, ivme limiti ve terslenme sonumunu dogrular."""
    fake = _FakeModel([1.0, 1.0])
    rl = RLController(
        auto_load=False,
        soft_deadband_enabled=True,
        reversal_damping=0.5,
        deadband_pan_deg=0.85,
        deadband_tilt_deg=0.95,
        taper_pan_deg=1.00,
        cmd_accel_pan_deg_s2=5000.0,
        cmd_accel_tilt_deg_s2=5000.0,
    )
    rl.model = fake
    rl.is_loaded = True

    # 1. Olu bolge icinde (0.50 deg ve tam 0.00 deg): sifir komut (piksele geri dusme olmamali)
    d_pan, d_tilt = rl.predict_angles(642.0, 360.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 0.50, 0.50, 0.033)
    assert d_pan == 0.0
    assert d_tilt == 0.0
    assert rl._in_deadband is True

    d_zero, d_zero_t = rl.predict_angles(800.0, 200.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 0.0, 0.0, 0.033)
    assert d_zero == 0.0 and d_zero_t == 0.0
    assert rl._in_deadband is True

    # 2. Taper bolgesinde (1.35 deg = db + 0.50): komut yumusatilir
    d_pan_taper, _ = rl.predict_angles(700.0, 360.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 1.35, 1.35, 0.033)
    assert 0.0 < d_pan_taper < CONFIG.actuator.max_step_pan_deg

    # 3. Buyuk hata, ayni yon: tam aksiyon
    d_pan, d_tilt = rl.predict_angles(800.0, 200.0, 640.0, 360.0, 1280.0, 720.0, 0.0, 0.0, 2.0, 5.0, 5.0, 0.033)
    assert d_pan == pytest.approx(CONFIG.actuator.max_step_pan_deg, abs=0.02)
    assert d_tilt == pytest.approx(CONFIG.actuator.max_step_tilt_deg, abs=0.02)

    # 4. Hizli yon degisimi: aksiyon yariya indirilir, rezonans sonumlenir
    fake.action = np.array([-1.0, -1.0], dtype=np.float32)
    d_pan_rev, d_tilt_rev = rl.predict_angles(800.0, 200.0, 640.0, 360.0, 1280.0, 720.0, 0.0, 0.0, 2.0, 5.0, 5.0, 0.033)
    assert d_pan_rev == pytest.approx(-0.5 * CONFIG.actuator.max_step_pan_deg, abs=0.02)
    assert d_tilt_rev == pytest.approx(-0.5 * CONFIG.actuator.max_step_tilt_deg, abs=0.02)

    # 5. Ivme sinirlama testi (accel * dt^2)
    rl_accel = RLController(auto_load=False, cmd_accel_pan_deg_s2=10.0)
    rl_accel.model = fake
    rl_accel.is_loaded = True
    d1, _ = rl_accel.predict_angles(800.0, 360.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 5.0, 0.0, 0.03333)
    assert d1 == pytest.approx(-10.0 * (0.03333 ** 2), abs=1e-5)


def test_rl_reset_and_rate_scaling():
    """Hedef kaybi, durum sifirlama ve kare hizina gore adim limitlerini dogrular."""
    fake = _FakeModel([0.4, 0.2])
    rl = RLController(auto_load=False)
    rl.model = fake
    rl.is_loaded = True

    # Eylem gecmisi olustur
    rl.predict_angles(700.0, 300.0, 640.0, 360.0, 1280.0, 720.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.03333)
    assert np.any(rl.act_hist_1 != 0.0)

    # Hedef kaybinda gecmis temizlenmeli
    rl.on_target_lost()
    assert np.all(rl.act_hist_1 == 0.0)
    assert rl.gear_dir_pan == 0.0
    assert rl.has_prev_target is False

    # Reset testi
    rl.predict_angles(700.0, 300.0, 640.0, 360.0, 1280.0, 720.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.03333)
    rl.reset()
    assert np.all(rl.act_hist_1 == 0.0)
    assert rl.last_action.tolist() == [0.0, 0.0]

    # Kare hizi olcek semantigi
    assert rate_scaled_step_limits(0.80, 0.50, 0.03333)[:2] == pytest.approx((0.80, 0.50), abs=1e-3)
    fast = rate_scaled_step_limits(0.80, 0.50, 0.01667)
    assert fast[:2] == pytest.approx((0.40, 0.25), abs=1e-3)
    slow = rate_scaled_step_limits(0.80, 0.50, 0.06666)
    assert slow[0] <= CONFIG.control.max_output_deg
    assert slow[1] <= CONFIG.control.max_output_deg


def test_rl_asymmetric_braking_eliminates_overshoot():
    """Oneri 1: RL kontrolcu tam hizla giderken hedef olu bolgeye girdiginde aninda 0.0 urettigini dogrular."""
    fake = _FakeModel([1.0, 1.0])
    rl = RLController(auto_load=False, soft_deadband_enabled=True, asymmetric_braking=True)
    rl.model = fake
    rl.is_loaded = True

    # Tam hiza cikana kadar 5 kare ilerle
    for _ in range(5):
        d_pan, _ = rl.predict_angles(800.0, 360.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 10.0, 0.0, 0.03333)
    assert d_pan == pytest.approx(CONFIG.actuator.max_step_pan_deg, abs=1e-4)

    # Hedef merkeze (0.20 deg <= deadband) girdigi anda aninda durmali (sifir overshoot)
    d_stop, _ = rl.predict_angles(642.0, 360.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 0.20, 0.0, 0.03333)
    assert d_stop == 0.0
    assert rl.command_speed_pan_deg_s == 0.0

    # Ters yone gecis freni: tam pozitif hizdayken ani negatif aksiyon pozitifte savrulmamali (<= 0.0)
    rl_rev = RLController(auto_load=False, soft_deadband_enabled=False, asymmetric_braking=True)
    rl_rev.model = _FakeModel([1.0, 0.0])
    rl_rev.is_loaded = True
    for _ in range(5):
        rl_rev.predict_angles(800.0, 360.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 10.0, 0.0, 0.03333)
    rl_rev.model = _FakeModel([-1.0, 0.0])
    d_rev_brake, _ = rl_rev.predict_angles(480.0, 360.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, -10.0, 0.0, 0.03333)
    assert d_rev_brake <= 0.0

    # Smith Predictor (_compensate_in_flight) cikisi sonumlerken gozlemdeki hata turevini (d_err) bozmamali:
    rl_smith = RLController(auto_load=False, soft_deadband_enabled=True, in_flight_damping=0.6875)
    rl_smith.model = fake
    rl_smith.is_loaded = True
    rl_smith.predict_angles(680.0, 360.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 1.60, 0.0, 0.03333)
    # Kameradaki hedef sabitken (bx=680.0) in-flight gecmisi degisse bile ham d_err_x 0.0 kalmali!
    rl_smith.cmd_hist_pan_1 = 0.0
    rl_smith.cmd_hist_pan_2 = 0.0
    rl_smith.cmd_hist_pan_3 = 0.0
    rl_smith.predict_angles(680.0, 360.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 1.60, 0.0, 0.03333)
    assert fake.last_obs[2] == pytest.approx(0.0, abs=1e-6)


def test_symmetric_turret_policy_and_zero_wrapper_env(tmp_path: Path):
    """Yapisal simetrik politika, CAPSPPO, tek-gecis .npz cikarimi, sifir accel bypass ve Webots-hizali TurretEnv."""
    PPO = pytest.importorskip("stable_baselines3").PPO
    from turret_fcs.rl.symmetric_policy import CAPSPPO, SymmetricTurretPolicy, extract_equivariant_weights
    from turret_fcs.rl.turret_env import TurretEnv
    from turret_fcs.rl_controller import _NumpyPolicy, make_axis_symmetry_masks

    env = TurretEnv(
        enable_randomization=True,
        ode_tau_s=0.015,
        scenario_mix="balanced",
        correlated_jitter=True,
        fractional_delay_dr=True,
        zero_wrapper_reward=True,
    )
    for s in range(15):
        obs, _ = env.reset(seed=s)
        assert env.observation_space.contains(obs)
        obs2, rew, _, _, _ = env.step([0.35, -0.25])
        assert env.observation_space.contains(obs2)
        assert np.all(np.isfinite(obs2))
        assert np.isfinite(rew)

    model = CAPSPPO(
        SymmetricTurretPolicy,
        env,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        caps_lambda_s=1.0,
        caps_lambda_t=0.5,
        seed=42,
        device="cpu",
    )
    model.learn(total_timesteps=128)
    zip_path = tmp_path / "sym_test.zip"
    model.save(str(zip_path))
    reloaded = PPO.load(str(zip_path), device="cpu")

    npz_path = tmp_path / "sym_test_policy.npz"
    np.savez_compressed(npz_path, **extract_equivariant_weights(reloaded.policy))
    np_pol = _NumpyPolicy(npz_path, target_obs_dim=15)
    assert np_pol.arch == "equivariant_film_v1"
    assert np_pol.symmetric is True

    for dist_norm in (-1.0, 0.0, 1.0):
        z = np.zeros(15, dtype=np.float32)
        z[4] = dist_norm
        a_zero, _ = np_pol.predict(z, deterministic=True)
        assert np.allclose(a_zero, 0.0, atol=1e-7)

    pan_m, tilt_m, both_m = make_axis_symmetry_masks(15)
    rng = np.random.default_rng(7)
    for _ in range(5):
        x = rng.uniform(-0.8, 0.8, size=15).astype(np.float32)
        sb3_a, _ = reloaded.predict(x, deterministic=True)
        a00, _ = np_pol.predict(x, deterministic=True)
        a10, _ = np_pol.predict(x * pan_m, deterministic=True)
        a01, _ = np_pol.predict(x * tilt_m, deterministic=True)
        a11, _ = np_pol.predict(x * both_m, deterministic=True)
        assert np.allclose(a00, np.clip(sb3_a, -1.0, 1.0), atol=1e-5)
        assert np.allclose(a00, a10 * np.array([-1.0, 1.0]), atol=1e-6)
        assert np.allclose(a00, a01 * np.array([1.0, -1.0]), atol=1e-6)
        assert np.allclose(a00, -a11, atol=1e-6)

    # Zero-wrapper RLController: accel <= 0 ve soft_deadband=False ile ham cikis
    rl_zw = RLController(
        auto_load=False,
        soft_deadband_enabled=False,
        cmd_accel_pan_deg_s2=0.0,
        cmd_accel_tilt_deg_s2=0.0,
        asymmetric_braking=False,
        in_flight_damping=0.0,
        reversal_damping=1.0,
    )
    rl_zw.model = _FakeModel([0.8, -0.6])
    rl_zw.is_loaded = True
    dp, dt_cmd = rl_zw.predict_angles(645.0, 362.0, 640.0, 360.0, 1280.0, 720.0, 0, 0, 2.0, 0.2, -0.1, 0.03333)
    assert dp == pytest.approx(0.8 * CONFIG.actuator.max_step_pan_deg, abs=1e-5)
    assert dt_cmd == pytest.approx(-0.6 * CONFIG.actuator.max_step_tilt_deg, abs=1e-5)


def test_21d_privileged_critic_zero_leakage_and_rl_controller(tmp_path: Path):
    """21-D ham gecmis + 30-D Privileged Critic sifir sizma, .npz aktarimi ve RLController cikarimi."""
    PPO = pytest.importorskip("stable_baselines3").PPO
    from turret_fcs.rl.symmetric_policy import CAPSPPO, SymmetricTurretPolicy, extract_equivariant_weights
    from turret_fcs.rl.turret_env import TurretEnv
    from turret_fcs.rl_controller import _NumpyPolicy, make_axis_symmetry_masks

    env = TurretEnv(
        enable_randomization=True,
        ode_tau_s=0.015,
        scenario_mix="balanced",
        correlated_jitter=True,
        fractional_delay_dr=True,
        zero_wrapper_reward=True,
        obs_mode="raw_history_21",
        privileged_critic=True,
    )
    obs, _ = env.reset(seed=11)
    assert obs.shape == (30,)
    assert env.observation_space.contains(obs)
    obs2, rew, _, _, _ = env.step([0.25, -0.35])
    assert obs2.shape == (30,)
    assert env.observation_space.contains(obs2)
    assert np.isfinite(rew)

    model = CAPSPPO(
        SymmetricTurretPolicy,
        env,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        caps_lambda_s=0.1,
        caps_lambda_t=0.05,
        policy_kwargs={"hidden_dim": 32, "vf_hidden_dim": 64, "actor_obs_dim": 21},
        seed=7,
        device="cpu",
    )
    model.learn(total_timesteps=128)
    zip_path = tmp_path / "priv_21d.zip"
    model.save(str(zip_path))
    reloaded = PPO.load(str(zip_path), device="cpu")

    # Privileged dims [21..29] aktor cikisini hic etkilememeli
    rng = np.random.default_rng(19)
    obs_a = rng.uniform(-0.8, 0.8, size=30).astype(np.float32)
    obs_b = obs_a.copy()
    obs_b[21:] = rng.uniform(-2.5, 2.5, size=9).astype(np.float32)
    act_a, _ = reloaded.predict(obs_a, deterministic=True)
    act_b, _ = reloaded.predict(obs_b, deterministic=True)
    assert np.allclose(act_a, act_b, atol=1e-7)

    # 21-D standalone .npz aktarimi ve 4-kadran simetri dogrulamasi
    npz_path = tmp_path / "priv_21d_policy.npz"
    np.savez_compressed(npz_path, **extract_equivariant_weights(reloaded.policy))
    np_pol = _NumpyPolicy(npz_path, target_obs_dim=21)
    assert np_pol.obs_dim == 21
    assert np_pol.arch == "equivariant_film_v1"

    z21 = np.zeros(21, dtype=np.float32)
    z21[12] = 0.45
    assert np.allclose(np_pol.predict(z21, deterministic=True)[0], 0.0, atol=1e-7)

    pan_m, tilt_m, both_m = make_axis_symmetry_masks(21)
    x21 = obs_a[:21]
    a00, _ = np_pol.predict(x21, deterministic=True)
    a10, _ = np_pol.predict(x21 * pan_m, deterministic=True)
    a01, _ = np_pol.predict(x21 * tilt_m, deterministic=True)
    a11, _ = np_pol.predict(x21 * both_m, deterministic=True)
    assert np.allclose(a00, np.clip(act_a, -1.0, 1.0), atol=1e-5)
    assert np.allclose(a00, a10 * np.array([-1.0, 1.0]), atol=1e-6)
    assert np.allclose(a00, a01 * np.array([1.0, -1.0]), atol=1e-6)
    assert np.allclose(a00, -a11, atol=1e-6)

    # RLController uretim cikarim yolu 21-D ham gecmisle calismali
    rl_21 = RLController(
        model_path=npz_path,
        soft_deadband_enabled=False,
        cmd_accel_pan_deg_s2=0.0,
        cmd_accel_tilt_deg_s2=0.0,
        asymmetric_braking=False,
        in_flight_damping=0.0,
        reversal_damping=1.0,
    )
    assert rl_21.is_loaded
    assert rl_21.active_obs_dim == 21
    dp, dt_cmd = rl_21.predict_angles(690.0, 340.0, 640.0, 360.0, 1280.0, 720.0, 0.0, 0.0, 2.0, dt=0.03333)
    assert np.isfinite(dp) and np.isfinite(dt_cmd)
    assert abs(dp) <= CONFIG.actuator.max_step_pan_deg + 1e-6
    assert abs(dt_cmd) <= CONFIG.actuator.max_step_tilt_deg + 1e-6
