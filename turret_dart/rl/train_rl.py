"""
================================================================================
DART CHALLENGE: 2. MODEL - SUPERVISED BC BALISTIK ACI VE VOLAN HIZI EGITIMI
================================================================================
Bu betik; RK4 fiziksel taban cozucusu (donanim) ve 3B Webots kinematigi ile
uretilen yer-gercegi (ground-truth) yorunge ornekleri uzerinde Denetimli
Davranis Klonlama (Supervised Behavioral Cloning - BC) ile hafif 2-64-64-2
NumPy MLP balistik aglarini egitir (-20.0 .. +28.0 deg, 4.0 .. 12.0 m/s) ve
50 atislik BallisticDartEnv ortaminda bullseye basari oranini dogrular.
================================================================================
"""

import math
import sys
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from turret_dart.config import CONFIG
from turret_dart.rl.dart_env import BallisticDartEnv, solve_rk4_dart_trajectory


class PolicyNet(nn.Module):
    """2 Girdi -> 64 -> 64 -> 2 Cikti NumPy-uyumlu Tanh MLP politika agi."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return torch.clamp(self.net(x), -1.0, 1.0)


def _export_npz(
    net: PolicyNet,
    npz_path: Path,
    tilt_min: Optional[float] = None,
    tilt_max: Optional[float] = None,
    speed_min: Optional[float] = None,
    speed_max: Optional[float] = None,
):
    w1 = net.net[0].weight.detach().cpu().numpy()
    b1 = net.net[0].bias.detach().cpu().numpy()
    w2 = net.net[2].weight.detach().cpu().numpy()
    b2 = net.net[2].bias.detach().cpu().numpy()
    w3 = net.net[4].weight.detach().cpu().numpy()
    b3 = net.net[4].bias.detach().cpu().numpy()
    payload = dict(w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)
    if tilt_min is not None:
        payload["tilt_min"] = np.array(tilt_min, dtype=np.float32)
    if tilt_max is not None:
        payload["tilt_max"] = np.array(tilt_max, dtype=np.float32)
    if speed_min is not None:
        payload["speed_min"] = np.array(speed_min, dtype=np.float32)
    if speed_max is not None:
        payload["speed_max"] = np.array(speed_max, dtype=np.float32)
    np.savez(str(npz_path), **payload)
    return w1, b1, w2, b2, w3, b3


def train_dart_ballistic_agent(model_save_name: str = "dart_ballistic_policy"):
    """Gercek donanim kinematigi icin 2. Model Balistik Politika Agini egitir."""
    output_dir = Path(__file__).resolve().parent / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / f"{model_save_name}.npz"

    tilt_min = float(CONFIG.rl.tilt_offset_min_deg)
    tilt_max = float(CONFIG.rl.tilt_offset_max_deg)
    speed_min = float(CONFIG.rl.speed_min_mps)
    speed_max = float(CONFIG.rl.speed_max_mps)
    tilt_center = 0.5 * (tilt_min + tilt_max)
    tilt_span = 0.5 * (tilt_max - tilt_min)
    speed_center = 0.5 * (speed_min + speed_max)
    speed_span = 0.5 * (speed_max - speed_min)

    print("=" * 65)
    print("DART CHALLENGE: 2. MODEL (DONANIM BALISTIK BULLSEYE POLITIKASI)")
    print(f"NumPy MLP Dosyasi   : {npz_path}")
    print("=" * 65)

    def solve_hardware_smooth(dist_m: float, delta_z_m: float) -> tuple[float, float]:
        """
        Duz ve kararli dart atisi icin once yuksek nominal hizda (10.0 m/s) bullseye'i
        vuran aciyi arar; alt veya ust aci sinirina dayanirsa aciyi sabitleyip
        volan hizini ikili aramayla cozer.
        """
        nominal_v = 10.0

        def eval_y(th_deg: float, v0: float) -> float:
            y, *_ = solve_rk4_dart_trajectory(
                dist_m=dist_m,
                v0=v0,
                theta_launch_rad=math.radians(th_deg),
                target_rel_y=delta_z_m,
                dt=0.002,
            )
            return y

        # 1. Nominal hizda (10 m/s) aciyi coz
        th_low = tilt_min + 0.5
        th_high = tilt_max - 0.5
        y_low = eval_y(th_low, nominal_v)
        y_high = eval_y(th_high, nominal_v)
        if y_low <= delta_z_m <= y_high:
            for _ in range(20):
                th_mid = 0.5 * (th_low + th_high)
                if eval_y(th_mid, nominal_v) < delta_z_m:
                    th_low = th_mid
                else:
                    th_high = th_mid
            return float(0.5 * (th_low + th_high)), nominal_v

        # 2. Ust veya alt egim sinirina dayanan hedefler: aciyi sinirda tutup hizi coz
        if delta_z_m > y_high:
            fixed_th = th_high
            v_low, v_high = nominal_v, speed_max
        else:
            fixed_th = th_low
            v_low, v_high = speed_min, nominal_v
        for _ in range(20):
            v_mid = 0.5 * (v_low + v_high)
            if eval_y(fixed_th, v_mid) < delta_z_m:
                v_low = v_mid
            else:
                v_high = v_mid
        return fixed_th, float(0.5 * (v_low + v_high))

    X_data, Y_data = [], []
    np.random.seed(42)
    torch.manual_seed(42)

    print("[GEN] 41x41 izgara + 10.000 karesel suruklemeli bullseye balistik yorunge ornegi uretiliyor...")
    # 1. Tum calisma araligi ve koseleri kapsayan yogun katmanli izgara (41x41 = 1681 ornek)
    for dist_val in np.linspace(1.00, 3.10, 41):
        for delta_val in np.linspace(-0.45, 0.45, 41):
            dist_m = float(dist_val)
            delta_z = float(delta_val)
            th_deg, best_v = solve_hardware_smooth(dist_m, delta_z)
            X_data.append([(dist_m - 2.05) / 1.05, delta_z / 0.45])
            Y_data.append([(th_deg - tilt_center) / tilt_span, (best_v - speed_center) / speed_span])

    # 2. Ek 10.000 tekduze rastgele ornek
    for _ in range(10000):
        dist_m = float(np.random.uniform(1.00, 3.10))
        delta_z = float(np.random.uniform(-0.45, 0.45))

        th_deg, best_v = solve_hardware_smooth(dist_m, delta_z)
        norm_dist = (dist_m - 2.05) / 1.05
        norm_h = delta_z / 0.45
        norm_th = (th_deg - tilt_center) / tilt_span
        norm_v = (best_v - speed_center) / speed_span

        X_data.append([norm_dist, norm_h])
        Y_data.append([norm_th, norm_v])

    X_train = torch.tensor(X_data, dtype=torch.float32)
    Y_train = torch.tensor(Y_data, dtype=torch.float32)

    net = PolicyNet()
    optimizer = optim.AdamW(net.parameters(), lr=6e-3, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1200)
    criterion = nn.MSELoss()

    for epoch in range(1, 1201):
        optimizer.zero_grad()
        pred = net(X_train)
        loss = criterion(pred, Y_train)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if epoch % 200 == 0:
            print(f"  [HW-MLP] Epoch {epoch}/1200 - MSE Loss: {loss.item():.7f}")

    w1, b1, w2, b2, w3, b3 = _export_npz(
        net,
        npz_path,
        tilt_min=tilt_min,
        tilt_max=tilt_max,
        speed_min=speed_min,
        speed_max=speed_max,
    )
    print(f"[OK] Donanim NumPy MLP kaydedildi: {npz_path}")

    # 50 atislik BallisticDartEnv dogrulamasi
    test_env = BallisticDartEnv(domain_randomization=True)
    bullseyes = 0
    total_score = 0
    total_shots = 50
    for ep in range(total_shots):
        obs, _ = test_env.reset(seed=100 + ep)
        h1 = np.tanh(np.dot(w1, obs) + b1)
        h2 = np.tanh(np.dot(w2, h1) + b2)
        action = np.clip(np.dot(w3, h2) + b3, -1.0, 1.0)
        _, _, _, _, step_info = test_env.step(action)
        total_score += int(step_info.get("score", 0))
        if step_info.get("bullseye"):
            bullseyes += 1

    rate = (bullseyes / total_shots) * 100.0
    print("=" * 65)
    print(f"TEST SONUCU: {bullseyes}/{total_shots} BULLSEYE (%{rate:.1f}) | ORT PUAN: {total_score/total_shots:.1f}/50")
    print("=" * 65)


def train_webots_dart_ballistic_agent(model_save_name: str = "webots_dart_ballistic_policy"):
    """
    Webots 3B namlu ucu (spawn_dart: +0.075m ileri, +0.0256m yukari) kinematigiyle
    dart tahtasi merkezini (bullseye) vuran balistik politika agini egitir.
    """
    output_dir = Path(__file__).resolve().parent / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / f"{model_save_name}.npz"

    print("\n" + "=" * 65)
    print("WEBOTS DIGITAL TWIN: 3B NAMLU UCU DARTBOARD BALISTIK EGITIMI")
    print(f"NumPy MLP Dosyasi   : {npz_path}")
    print("=" * 65)

    b = 0.05
    g = 9.81

    def eval_webots_z(dist_m: float, th_deg: float, v0: float) -> float:
        th = math.radians(th_deg)
        cos_th = math.cos(th)
        sin_th = math.sin(th)
        r_spawn = 0.075 * cos_th - 0.0256 * sin_th
        sz_launch = 1.0131 + 0.075 * sin_th + 0.0256 * cos_th
        d_flight = max(0.50, dist_m - r_spawn)
        vx0 = v0 * cos_th
        vz0 = v0 * sin_th
        arg = 1.0 - b * d_flight / max(1e-3, vx0)
        if arg <= 0.0:
            return -10.0
        t = -(1.0 / b) * math.log(arg)
        return sz_launch + ((vz0 + g / b) / b) * (1.0 - math.exp(-b * t)) - (g / b) * t

    def solve_webots_smooth(dist_m: float, delta_z_m: float) -> tuple[float, float]:
        # Webots kamera merkezi Z=0.9817m iken namlu ucu referansi 1.0451m
        target_z = 1.0451 + delta_z_m
        nominal_v = 10.0

        th_low, th_high = -4.5, 27.0
        z_low = eval_webots_z(dist_m, th_low, nominal_v)
        z_high = eval_webots_z(dist_m, th_high, nominal_v)
        if z_low <= target_z <= z_high:
            for _ in range(35):
                th_mid = 0.5 * (th_low + th_high)
                if eval_webots_z(dist_m, th_mid, nominal_v) < target_z:
                    th_low = th_mid
                else:
                    th_high = th_mid
            return float(0.5 * (th_low + th_high)), nominal_v

        if target_z > z_high:
            fixed_th = th_high
            v_low, v_high = nominal_v, 12.0
        else:
            fixed_th = th_low
            v_low, v_high = 4.0, nominal_v
        for _ in range(35):
            v_mid = 0.5 * (v_low + v_high)
            if eval_webots_z(dist_m, fixed_th, v_mid) < target_z:
                v_low = v_mid
            else:
                v_high = v_mid
        return fixed_th, float(0.5 * (v_low + v_high))

    X_data, Y_data = [], []
    np.random.seed(42)
    torch.manual_seed(42)

    for _ in range(30000):
        dist_m = float(np.random.uniform(1.05, 3.05))
        delta_z = float(np.random.uniform(-0.45, 0.45))
        th_deg, best_v = solve_webots_smooth(dist_m, delta_z)

        norm_dist = (dist_m - 2.05) / 1.05
        norm_h = delta_z / 0.45
        norm_th = (th_deg - 11.5) / 16.5
        norm_v = (best_v - 8.0) / 4.0

        X_data.append([norm_dist, norm_h])
        Y_data.append([norm_th, norm_v])

    X_train = torch.tensor(X_data, dtype=torch.float32)
    Y_train = torch.tensor(Y_data, dtype=torch.float32)

    net = PolicyNet()
    optimizer = optim.AdamW(net.parameters(), lr=8e-3, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)
    criterion = nn.MSELoss()

    for epoch in range(1, 501):
        optimizer.zero_grad()
        pred = net(X_train)
        loss = criterion(pred, Y_train)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if epoch % 100 == 0:
            print(f"  [WEBOTS-MLP] Epoch {epoch}/500 - MSE Loss: {loss.item():.7f}")

    _export_npz(
        net,
        npz_path,
        tilt_min=-5.0,
        tilt_max=28.0,
        speed_min=4.0,
        speed_max=12.0,
    )
    print(f"[OK] Webots 3B Dart Balistik MLP kaydedildi: {npz_path}")


if __name__ == "__main__":
    train_dart_ballistic_agent()
    train_webots_dart_ballistic_agent()
