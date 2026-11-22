"""
================================================================================
TURRET DART: AKADEMIK ANALIZ VE GRAFIK URETIM MOTORU (3 FIGUR)
================================================================================
3. Gorev (Turret Dart) icin 300 DPI akademik grafik setini uretir:
- Fig 1: 20-Dilim Dart Tahtasi 2B Ruzgar Telafisi (ILC) Yakinsama Analizi
- Fig 2: RL Balistik Karar Yuzeyi ve Sabit ~10 m/s Hizin Fiziksel Gerekcesi
- Fig 3: MG996R Backlash Altinda Alt-Piksel FFT Hizalamali post_frame Darbe Tespiti
================================================================================
"""

import math
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_dart.dartboard_targets import (
    DARTBOARD_NUMBERS,
    R_BOARD_M,
    R_DOUBLE_IN_M,
    R_DOUBLE_OUT_M,
    R_INNER_BULL_M,
    R_OUTER_BULL_M,
    R_TRIPLE_IN_M,
    R_TRIPLE_OUT_M,
    parse_target_spec,
)
from turret_dart.rl_ballistics import RLBallistics
from turret_dart.rl.dart_env import solve_rk4_dart_trajectory
from turret_dart.yolo.dart_detector import DartDetector

OUT_DIR = Path(__file__).resolve().parent / "figures" / "python"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
})


def _draw_dartboard_bg(ax):
    """38 cm dart tahtasini metre cinsinden (cm olcekli) arka plan olarak cizer."""
    ax.add_patch(Circle((0, 0), R_BOARD_M * 100, facecolor="#18181b", edgecolor="#3f3f46", lw=1.2, zorder=0))
    for i, num in enumerate(DARTBOARD_NUMBERS):
        ang_c = 90.0 - i * 18.0
        a1, a2 = ang_c - 9.0, ang_c + 9.0
        even = (i % 2 == 0)
        c_single = "#1f1f23" if even else "#f5eedc"
        c_ring = "#c82333" if even else "#198754"
        ax.add_patch(Wedge((0, 0), R_DOUBLE_OUT_M * 100, a1, a2, facecolor=c_ring, edgecolor="#71717a", lw=0.4, zorder=1))
        ax.add_patch(Wedge((0, 0), R_DOUBLE_IN_M * 100, a1, a2, facecolor=c_single, edgecolor="#71717a", lw=0.4, zorder=2))
        ax.add_patch(Wedge((0, 0), R_TRIPLE_OUT_M * 100, a1, a2, facecolor=c_ring, edgecolor="#71717a", lw=0.4, zorder=3))
        ax.add_patch(Wedge((0, 0), R_TRIPLE_IN_M * 100, a1, a2, facecolor=c_single, edgecolor="#71717a", lw=0.4, zorder=4))
        rad = math.radians(ang_c)
        tx, ty = 16.5 * math.cos(rad), 16.5 * math.sin(rad)
        ax.text(tx, ty, str(num), color="#f4f4f5", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=6)
    ax.add_patch(Circle((0, 0), R_OUTER_BULL_M * 100, facecolor="#198754", edgecolor="#e4e4e7", lw=0.6, zorder=5))
    ax.add_patch(Circle((0, 0), R_INNER_BULL_M * 100, facecolor="#c82333", edgecolor="#e4e4e7", lw=0.6, zorder=6))
    ax.set_xlim(-20.5, 20.5)
    ax.set_ylim(-20.5, 20.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Yatay Konum X (cm)")
    ax.set_ylabel("Dikey Konum Z (cm)")


def _simulate_wind_shot_2d(dist_m: float, v0: float, wind_mps: float, pan_trim_deg: float, tilt_err_m: float = 0.0):
    """Yanal aerodinamik ruzgar (k_side=0.53) altinda tahta duzlemindeki 2B sapmayi hesaplar."""
    k_side = 0.53
    t_f = dist_m / max(1.0, v0 * 0.96)
    vx = v0 * math.sin(math.radians(pan_trim_deg))
    x = 0.0
    dt = 0.002
    steps = max(1, int(round(t_f / dt)))
    for _ in range(steps):
        v_rel = wind_mps - vx
        ax = k_side * abs(v_rel) * v_rel
        vx += ax * dt
        x += vx * dt
    return x, tilt_err_m


def generate_fig1_windage_ilc():
    """Fig 1: 20-Dilim Hedefleme ve 2B Ruzgar Telafisi (ILC) Yakinsama Analizi."""
    scenarios = [
        ("BULL", +2.5, 2.00, "#38bdf8", "BULL (+2.5 m/s Ruzgar, 2.0 m)"),
        ("T20", -2.5, 1.85, "#facc15", "T20 (-2.5 m/s Ruzgar, 1.85 m)"),
        ("D16", +2.0, 1.75, "#fb7185", "D16 (+2.0 m/s Ruzgar, 1.75 m)"),
    ]

    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    _draw_dartboard_bg(ax_b)
    ax_b.set_title("20-Dilim Hedefleme & 2B Ruzgar Telafisi Vurus Izi")

    shots = np.arange(1, 6)
    for tgt_name, wind_mps, dist_m, color, label in scenarios:
        tgt = parse_target_spec(tgt_name)
        b = RLBallistics()
        # Kucuk sistematik baslangic dikey ofseti (+2.2 cm) ekleyerek 2B ogrenmeyi goster
        init_z_bias = 0.022
        xs_cm, zs_cm, errs_cm = [], [], []
        for _ in shots:
            lp = b.compute_launch_parameters(dist_m=dist_m, delta_z_m=0.0)
            y_end, _, _, _, _, _ = solve_rk4_dart_trajectory(
                dist_m=dist_m,
                v0=lp.speed_mps,
                theta_launch_rad=math.radians(lp.tilt_offset_deg),
                target_rel_y=0.0,
            )
            pan_trim = b.compute_pan_trim_deg(dist_m, speed_mps=lp.speed_mps)
            dx_drift, dz_drift = _simulate_wind_shot_2d(
                dist_m=dist_m,
                v0=lp.speed_mps,
                wind_mps=wind_mps,
                pan_trim_deg=pan_trim,
                tilt_err_m=init_z_bias + y_end,
            )
            imp_x = tgt.dx_m + dx_drift
            imp_z = tgt.dz_m + dz_drift
            xs_cm.append(imp_x * 100.0)
            zs_cm.append(imp_z * 100.0)
            errs_cm.append(math.hypot(dx_drift, dz_drift) * 100.0)
            b.record_shot_feedback(dz_drift, dist_m, horizontal_err_m=dx_drift, speed_mps=lp.speed_mps)

        ax_b.plot(xs_cm, zs_cm, "-o", color=color, lw=2.0, ms=6.5, label=label, zorder=10)
        ax_b.scatter([tgt.dx_m * 100.0], [tgt.dz_m * 100.0], marker="*", s=160, color="white", edgecolor="black", zorder=12)
        for idx, (px, pz) in enumerate(zip(xs_cm[:3], zs_cm[:3], strict=False), start=1):
            ax_b.annotate(f"#{idx}", (px, pz), textcoords="offset points", xytext=(5, 4), color=color, fontsize=8, fontweight="bold", zorder=13)

        ax_c.plot(shots, errs_cm, "-o", color=color, lw=2.3, ms=7, label=label)

    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.3, framealpha=0.95)
    ax_c.axhline(R_INNER_BULL_M * 100.0, color="#16a34a", ls="--", lw=1.6, label="Bullseye Yaricapi (1.5 cm)")
    ax_c.set_title("Atis-Arasi Kapali Cevrim Hata Yakinsamasi (2B ILC)")
    ax_c.set_xlabel("Atis Numarasi")
    ax_c.set_ylabel("Hedef Merkezinden Radyal Sapma (cm)")
    ax_c.set_xticks(shots)
    ax_c.set_ylim(0, max(9.5, ax_c.get_ylim()[1]))
    ax_c.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

    fig.suptitle("Turret Dart — 20-Dilim Geometrik Nisan & Sensörsüz 2B Rüzgar Öğrenmesi", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.12, 1, 0.94])
    out = OUT_DIR / "python_fig1_dart_windage_ilc_convergence.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG 1 OK] {out}")


def generate_fig2_ballistics_and_speed():
    """Fig 2: RL Balistik Karar Yuzeyi & Sabit ~10 m/s Hizin Fiziksel Gerekcesi."""
    b_hw = RLBallistics()
    dists = np.linspace(1.0, 3.0, 41)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    colors = {-0.25: "#2563eb", 0.0: "#16a34a", 0.25: "#dc2626"}
    for dz, col in colors.items():
        tilts = [b_hw.compute_launch_parameters(float(d), dz).tilt_offset_deg for d in dists]
        ax1.plot(dists, tilts, color=col, lw=2.2, label=f"Egim Acisi (dz = {dz:+.2f} m)")
    ax1_r = ax1.twinx()
    spds_nom = [b_hw.compute_launch_parameters(float(d), 0.0).speed_mps for d in dists]
    ax1_r.plot(dists, spds_nom, color="#f59e0b", ls="--", lw=2.2, label="RL Cikis Hizi (m/s)")
    ax1_r.set_ylim(4.0, 12.5)
    ax1_r.set_ylabel("Volan Cikis Hizi (m/s)", color="#b45309")
    ax1.set_title("Model 2 (RLBallistics): Menzil-Kot Karar Egrisi")
    ax1.set_xlabel("Yatay Menzil (m)")
    ax1.set_ylabel("Atis Egim Acisi (derece)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, framealpha=0.95)

    # Sag panel: 2.0 m menzilde hiza gore yercekimi dususu ve 2.0 m/s ruzgar sapmasi
    speeds = np.linspace(5.0, 12.0, 29)
    drops_cm, wind_drifts_cm = [], []
    for v0 in speeds:
        y_end, t_fl, _, _, _, _ = solve_rk4_dart_trajectory(dist_m=2.0, v0=float(v0), theta_launch_rad=0.0, target_rel_y=0.0)
        drops_cm.append(abs(y_end) * 100.0)
        dx_w, _ = _simulate_wind_shot_2d(dist_m=2.0, v0=float(v0), wind_mps=2.0, pan_trim_deg=0.0)
        wind_drifts_cm.append(abs(dx_w) * 100.0)

    ax2.plot(speeds, drops_cm, "-o", color="#2563eb", lw=2.2, ms=4.5, label="Yercekimi Dususu (2.0 m menzil)")
    ax2.plot(speeds, wind_drifts_cm, "-s", color="#dc2626", lw=2.2, ms=4.5, label="Yan Ruzgar Sapmasi (+2.0 m/s)")
    ax2.axvspan(9.5, 10.5, color="#16a34a", alpha=0.16, label="RL Secilen Sabit Hiz Bandi (~10 m/s)")
    ax2.set_title("Sabit ~10 m/s Hizin Fiziksel Avantaji (d = 2.0 m)")
    ax2.set_xlabel("Firlatma Hizi v0 (m/s)")
    ax2.set_ylabel("Sapma / Dusus Miktari (cm)")
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

    fig.suptitle("Turret Dart — Balistik Politika ve Sabit Yüksek Hız Seçiminin Fiziksel Analizi", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "python_fig2_dart_ballistics_policy_and_speed.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG 2 OK] {out}")


def _make_board_img(w=640, h=480, cx=320, cy=240, r=150):
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    cv2.circle(img, (cx, cy), r, (22, 22, 24), -1)
    cv2.circle(img, (cx, cy), int(r * 0.74), (35, 35, 210), -1)
    cv2.circle(img, (cx, cy), int(r * 0.67), (215, 232, 242), -1)
    cv2.circle(img, (cx, cy), int(r * 0.47), (35, 145, 25), -1)
    cv2.circle(img, (cx, cy), int(r * 0.41), (30, 30, 34), -1)
    cv2.circle(img, (cx, cy), int(r * 0.17), (35, 165, 25), -1)
    cv2.circle(img, (cx, cy), int(r * 0.08), (25, 25, 235), -1)
    return img


def generate_fig3_post_frame_alignment():
    """Fig 3: Sentetik Servo Backlash Altinda Hizalamasiz vs FFT Hizalamali post_frame Darbe Tespiti."""
    rng = np.random.default_rng(42)
    det = DartDetector(model_path=None)
    pre = _make_board_img()
    res = det.detect(pre)
    bx, by = 320, 240
    true_dart = (bx + 42, by - 18)

    post_base = pre.copy()
    cv2.circle(post_base, true_dart, 7, (245, 130, 15), -1)  # Mavi sunger dart

    # 12 px saga, 9 px yukari servo geri donus kaymasi + pozlama farki + hafif sensor gurultusu (std=3.0)
    M = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -9.0]], dtype=np.float32)
    post_shifted = cv2.warpAffine(post_base, M, (640, 480), borderMode=cv2.BORDER_REPLICATE)
    noise_main = rng.normal(0.0, 3.0, size=post_shifted.shape)
    post_shifted = np.clip(post_shifted.astype(np.float32) + 10.0 + noise_main, 0, 255).astype(np.uint8)

    x1, y1, x2, y2 = res.bbox
    raw_diff = np.max(cv2.absdiff(pre[y1:y2, x1:x2], post_shifted[y1:y2, x1:x2]), axis=2)

    sx, sy = det._estimate_post_frame_shift(pre, post_shifted, res.bbox, (bx, by))
    M_inv = np.array([[1.0, 0.0, -sx], [0.0, 1.0, -sy]], dtype=np.float32)
    post_aligned = cv2.warpAffine(post_shifted, M_inv, (640, 480), borderMode=cv2.BORDER_REPLICATE)
    aligned_diff = np.max(cv2.absdiff(pre[y1:y2, x1:x2], post_aligned[y1:y2, x1:x2]), axis=2)
    impact = det.detect_impact(pre, post_shifted, res.bbox, bullseye_px=(bx, by))

    # Kayma genligine gore piksel hata taramasi (0 .. 24 px)
    shifts = [0, 3, 6, 9, 12, 16, 20, 24]
    err_unaligned, err_aligned = [], []
    for sh in shifts:
        Ms = np.array([[1.0, 0.0, float(sh)], [0.0, 1.0, -0.75 * float(sh)]], dtype=np.float32)
        ps = cv2.warpAffine(post_base, Ms, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        ps = np.clip(ps.astype(np.float32) + rng.normal(0.0, 3.0, size=ps.shape), 0, 255).astype(np.uint8)
        # Hizalamasiz en buyuk kontur hatasi
        d_raw = np.max(cv2.absdiff(pre[y1:y2, x1:x2], ps[y1:y2, x1:x2]), axis=2)
        _, th_r = cv2.threshold(d_raw, 38, 255, cv2.THRESH_BINARY)
        cnts_r, _ = cv2.findContours(th_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts_r:
            c_big = max(cnts_r, key=cv2.contourArea)
            mr = cv2.moments(c_big)
            ux = x1 + (mr["m10"] / max(1e-5, mr["m00"]))
            uy = y1 + (mr["m01"] / max(1e-5, mr["m00"]))
            err_unaligned.append(math.hypot(ux - true_dart[0], uy - true_dart[1]))
        else:
            err_unaligned.append(120.0)

        imp_s = det.detect_impact(pre, ps, res.bbox, bullseye_px=(bx, by))
        if imp_s.hit_detected and imp_s.impact_px is not None:
            err_aligned.append(math.hypot(imp_s.impact_px[0] - true_dart[0], imp_s.impact_px[1] - true_dart[1]))
        else:
            err_aligned.append(120.0)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.6))
    ax1.imshow(raw_diff, cmap="inferno", vmin=0, vmax=180)
    ax1.set_title("Hizalamasiz Fark (+12, -9 px Kayma)\nTahta Halkalari Sahte Gurultu Uretir")
    ax1.axis("off")

    ax2.imshow(aligned_diff, cmap="inferno", vmin=0, vmax=180)
    if impact.impact_px is not None:
        ax2.scatter([impact.impact_px[0] - x1], [impact.impact_px[1] - y1], s=140, facecolors="none", edgecolors="#00ff88", lw=2.2)
    ax2.set_title(f"FFT Hizalamali Fark (Kestirim: {sx:+.1f}, {sy:+.1f} px)\nSadece Yeni Saplanan Dart Kalir")
    ax2.axis("off")

    ax3.plot(shifts, err_unaligned, "-s", color="#dc2626", lw=2.2, ms=6, label="Hizalamasiz Kare Farki")
    ax3.plot(shifts, err_aligned, "-o", color="#16a34a", lw=2.4, ms=6, label="FFT Hizalamali post_frame")
    ax3.set_title("Servo Backlash Kaymasina Gore Vurus Hatasi")
    ax3.set_xlabel("Servo Geri Donus Kaymasi (piksel)")
    ax3.set_ylabel("Darbe Konum Hatasi (piksel)")
    ax3.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Turret Dart — Sentetik Test Goruntusunde post_frame Alt-Piksel Hizalama Dogrulamasi", fontsize=12.5, fontweight="bold", y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = OUT_DIR / "python_fig3_post_frame_alignment_backlash.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG 3 OK] {out}")


if __name__ == "__main__":
    generate_fig1_windage_ilc()
    generate_fig2_ballistics_and_speed()
    generate_fig3_post_frame_alignment()
    print("Tum Turret Dart grafikleri basariyla uretildi.")
