#!/usr/bin/env python3
"""
================================================================================
240 FPS VIDEO PWM <-> DART CIKIS HIZI OLÇUM VE KALIBRASYON ARACI
================================================================================
Elektrik bandi referans cizgileri ile 240 FPS slow-motion videolardan gercek
namlu cikis hizini (v0, m/s) hesaplar, CSV'ye kaydeder, PWM <-> m/s tablosu
ve 300 DPI kalibrasyon grafigi uretir.

Kullanim Akisi:
  1. Videoyu acar: `python analysis/turret_basket/calibration/measure_240fps_video.py video.mp4`
  2. Ilk adimda iki elektrik bandina (namluya yakin olan 1. bant, sonraki 2. bant)
     sol tikla (`--ref-dist`, varsayilan 1.00 m). Olcek `px/m` otomatik hesaplanir.
  3. Her atis icin kare kare ilerle (`d`/`a`), dartin burnunun gorundugu en az 2
     (tercihen 3-5) karede sol tikla -> Dogrusal regresyon (OLS) ile `v_avg` ve
     aerodinamik surukleme telafili `v0` canli hesaplanir.
  4. `Enter`/`Space` ile atisi CSV'ye kaydet, `p` ile aktif PWM'i degistir, `q` ile
     cikarken ozet tabloyu + `np.interp` kod parcasini + 300 DPI grafigi uret.
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_basket.config import CONFIG

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "pwm_velocity_calibration.csv"
DEFAULT_PLOT_PATH = Path(__file__).resolve().parent / "pwm_vs_velocity_calibration.png"

CSV_COLUMNS = [
    "timestamp_utc",
    "video_name",
    "pwm",
    "fps",
    "ref_dist_m",
    "n_points",
    "frame_start",
    "frame_end",
    "dt_s",
    "dx_m",
    "x_mid_m",
    "v_avg_mps",
    "v0_mps",
    "r_squared",
    "rmse_mm",
    "voltage_v",
]


@dataclass(frozen=True)
class ShotMeasurement:
    """Tek bir atis icin 240 FPS dogrusal fit sonuc paketi."""

    pwm: int
    n_points: int
    frame_start: int
    frame_end: int
    dt_s: float
    dx_m: float
    v_avg_mps: float
    v0_mps: float
    r_squared: float
    rmse_mm: float
    x_mid_m: float


def compute_tape_calibration(
    p1: tuple[float, float],
    p2: tuple[float, float],
    ref_dist_m: float,
) -> tuple[float, tuple[float, float]]:
    """Iki elektrik bandi noktasi ve fiziksel mesafeden (px_per_m, birim_eksen) dondurur."""
    if ref_dist_m <= 0.0:
        raise ValueError("ref_dist_m pozitif olmalidir.")
    dx_px = float(p2[0]) - float(p1[0])
    dy_px = float(p2[1]) - float(p1[1])
    dist_px = math.hypot(dx_px, dy_px)
    if dist_px <= 1e-6:
        raise ValueError("Iki kalibrasyon noktasi ayni pikselde olamaz.")
    px_per_m = dist_px / float(ref_dist_m)
    axis_unit = (dx_px / dist_px, dy_px / dist_px)
    return px_per_m, axis_unit


def fit_shot_velocity(
    points: list[tuple[int, float, float]],
    origin_xy: tuple[float, float],
    axis_unit: tuple[float, float],
    px_per_m: float,
    fps: float,
    pwm: int,
    drag_k: float = CONFIG.ballistics.drag_k,
    muzzle_offset_m: float = 0.15,
) -> ShotMeasurement:
    """
    2 veya daha fazla (frame_idx, x_px, y_px) noktasindan en kucuk kareler
    dogrusal fit (OLS) ile hiz, R^2, RMSE ve surukleme telafili v0 hesaplar.
    """
    if len(points) < 2:
        raise ValueError("En az 2 kare noktasi gereklidir.")
    if fps <= 0.0:
        raise ValueError("fps pozitif olmalidir.")
    if px_per_m <= 0.0:
        raise ValueError("px_per_m pozitif olmalidir.")

    ordered = sorted(points, key=lambda item: int(item[0]))
    frames = np.array([int(p[0]) for p in ordered], dtype=np.float64)
    if np.ptp(frames) <= 0.0:
        raise ValueError("Secilen noktalar farkli karelerde olmalidir.")

    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    ux, uy = float(axis_unit[0]), float(axis_unit[1])

    s_m = np.array(
        [((float(x) - ox) * ux + (float(y) - oy) * uy) / float(px_per_m) for _, x, y in ordered],
        dtype=np.float64,
    )
    t_s = (frames - frames[0]) / float(fps)

    t_mean = float(np.mean(t_s))
    s_mean = float(np.mean(s_m))
    dt_centered = t_s - t_mean
    var_t = float(np.sum(dt_centered * dt_centered))
    if var_t <= 1e-15:
        raise ValueError("Zaman araligi sifir; gecerli fit yapilamadi.")

    slope = float(np.sum(dt_centered * (s_m - s_mean)) / var_t)
    intercept = s_mean - slope * t_mean
    s_pred = intercept + slope * t_s

    ss_res = float(np.sum((s_m - s_pred) ** 2))
    ss_tot = float(np.sum((s_m - s_mean) ** 2))
    if len(ordered) == 2:
        r_squared = 1.0
    elif ss_tot <= 1e-12:
        r_squared = 1.0 if ss_res <= 1e-12 else 0.0
    else:
        r_squared = max(0.0, min(1.0, 1.0 - (ss_res / ss_tot)))

    rmse_mm = math.sqrt(ss_res / float(len(ordered))) * 1000.0
    v_avg_mps = abs(slope)

    # Ucus yonune gore namludan ortalama mesafeyi hesapla (ters yonde cekimde de pozitif)
    along_flight = s_m if slope >= 0.0 else (s_m[0] - s_m)
    x_mid_m = max(0.0, float(muzzle_offset_m) + float(np.mean(along_flight)))
    v0_mps = v_avg_mps * math.exp(float(drag_k) * x_mid_m)

    frame_start = int(frames[0])
    frame_end = int(frames[-1])
    dt_total = (frame_end - frame_start) / float(fps)
    dx_total = abs(float(s_m[-1] - s_m[0]))

    return ShotMeasurement(
        pwm=int(pwm),
        n_points=len(ordered),
        frame_start=frame_start,
        frame_end=frame_end,
        dt_s=dt_total,
        dx_m=dx_total,
        v_avg_mps=v_avg_mps,
        v0_mps=v0_mps,
        r_squared=r_squared,
        rmse_mm=rmse_mm,
        x_mid_m=x_mid_m,
    )


def append_measurement_csv(
    csv_path: Path,
    m: ShotMeasurement,
    video_name: str,
    fps: float,
    ref_dist_m: float,
    voltage_v: Optional[float] = None,
) -> None:
    """Tek bir atis olcumunu CSV dosyasina ekler."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(CSV_COLUMNS)
        writer.writerow(
            [
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                video_name,
                m.pwm,
                round(float(fps), 3),
                round(float(ref_dist_m), 4),
                m.n_points,
                m.frame_start,
                m.frame_end,
                round(m.dt_s, 6),
                round(m.dx_m, 4),
                round(m.x_mid_m, 4),
                round(m.v_avg_mps, 4),
                round(m.v0_mps, 4),
                round(m.r_squared, 6),
                round(m.rmse_mm, 3),
                "" if voltage_v is None else round(float(voltage_v), 3),
            ]
        )


def load_calibration_csv(csv_path: Path) -> list[dict]:
    """Kalibrasyon CSV dosyasini okuyup tipli sozluk listesi dondurur."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []
    rows: list[dict] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            try:
                rows.append(
                    {
                        "video_name": raw.get("video_name", ""),
                        "pwm": int(float(raw["pwm"])),
                        "fps": float(raw["fps"]),
                        "ref_dist_m": float(raw["ref_dist_m"]),
                        "n_points": int(float(raw["n_points"])),
                        "dt_s": float(raw["dt_s"]),
                        "dx_m": float(raw["dx_m"]),
                        "v_avg_mps": float(raw["v_avg_mps"]),
                        "v0_mps": float(raw["v0_mps"]),
                        "r_squared": float(raw["r_squared"]),
                        "rmse_mm": float(raw["rmse_mm"]),
                        "voltage_v": float(raw["voltage_v"]) if raw.get("voltage_v") else None,
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def summarize_by_pwm(rows: list[dict]) -> list[dict]:
    """Olcumleri PWM bazinda gruplar ve istatistikleri dondurur."""
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["pwm"]), []).append(row)

    summary: list[dict] = []
    for pwm in sorted(grouped):
        grp = grouped[pwm]
        v_avgs = np.array([float(r["v_avg_mps"]) for r in grp], dtype=np.float64)
        v0s = np.array([float(r["v0_mps"]) for r in grp], dtype=np.float64)
        summary.append(
            {
                "pwm": pwm,
                "n": len(grp),
                "v_avg_mean": float(np.mean(v_avgs)),
                "v0_mean": float(np.mean(v0s)),
                "v0_std": float(np.std(v0s, ddof=1)) if len(v0s) > 1 else 0.0,
                "v0_min": float(np.min(v0s)),
                "v0_max": float(np.max(v0s)),
            }
        )
    return summary


def format_lookup_snippet(summary: list[dict]) -> str:
    """`compute_flywheel_pwm` icin dogrudan yapistirilabilir `np.interp` kod parcasi uretir."""
    if not summary:
        return "# Veri yok."

    pwms = [int(item["pwm"]) for item in summary]
    v0s = [round(float(item["v0_mean"]), 3) for item in summary]

    lines = [
        "# Olculen PWM <-> Cikis Hizi (v0) Esleme Tablosu (turret_basket / turret_dart):",
        f"MEASURED_PWMS = {pwms}",
        f"MEASURED_SPEEDS_MPS = {v0s}",
        "# speed_mps -> pwm:",
        "# pwm = float(np.interp(speed_mps, MEASURED_SPEEDS_MPS, MEASURED_PWMS))",
    ]
    if len(summary) >= 2:
        x = np.array(pwms, dtype=np.float64)
        y = np.array(v0s, dtype=np.float64)
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
        lines.append(
            f"# Lineer Fit: v0 = {slope:.5f} * pwm + {intercept:+.4f}  (R^2 = {r2:.4f})"
        )
    return "\n".join(lines)


def generate_calibration_plot(rows: list[dict], out_png: Path) -> Path:
    """Olculen atislar ve PWM ortalamalari ile 300 DPI kalibrasyon grafigi cizer."""
    if not rows:
        raise ValueError("Grafik cizmek icin en az bir olcum satiri gereklidir.")

    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.thesis_style import (
        PALETTE,
        apply_thesis_style,
        safe_savefig,
        style_axes,
    )

    apply_thesis_style()
    summary = summarize_by_pwm(rows)

    all_pwm = np.array([float(r["pwm"]) for r in rows], dtype=np.float64)
    all_v0 = np.array([float(r["v0_mps"]) for r in rows], dtype=np.float64)

    mean_pwm = np.array([float(s["pwm"]) for s in summary], dtype=np.float64)
    mean_v0 = np.array([float(s["v0_mean"]) for s in summary], dtype=np.float64)
    std_v0 = np.array([float(s["v0_std"]) for s in summary], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    style_axes(ax)

    ax.scatter(
        all_pwm,
        all_v0,
        color=PALETTE["sky"],
        alpha=0.55,
        s=34,
        label=f"Tekil Atislar (n={len(rows)})",
        zorder=3,
    )
    ax.errorbar(
        mean_pwm,
        mean_v0,
        yerr=std_v0,
        fmt="o-",
        color=PALETTE["navy"],
        ecolor=PALETTE["navy"],
        elinewidth=1.4,
        capsize=4,
        markersize=6,
        linewidth=2.0,
        label="PWM Ortalamasi +/- Std",
        zorder=4,
    )

    if len(summary) >= 2:
        slope, intercept = np.polyfit(mean_pwm, mean_v0, 1)
        x_grid = np.linspace(max(50.0, float(np.min(mean_pwm)) - 5.0), 255.0, 100)
        y_fit = slope * x_grid + intercept
        y_pred = slope * mean_pwm + intercept
        ss_res = float(np.sum((mean_v0 - y_pred) ** 2))
        ss_tot = float(np.sum((mean_v0 - np.mean(mean_v0)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
        ax.plot(
            x_grid,
            y_fit,
            "--",
            color=PALETTE["crimson"],
            linewidth=1.5,
            label=f"Lineer Fit: v0={slope:.4f}*PWM{intercept:+.2f} (R^2={r2:.3f})",
            zorder=2,
        )

    # Mevcut varsayilan lineer harita referansi (80..255 -> 3.0..12.0 m/s)
    ax.plot(
        [80.0, 255.0],
        [CONFIG.ballistics.min_speed_mps, CONFIG.ballistics.max_speed_mps],
        ":",
        color=PALETTE["slate"],
        linewidth=1.4,
        label="Mevcut Varsayilan (80..255 -> 3.0..12.0 m/s)",
        zorder=1,
    )

    ax.set_title("FF-180 + TB6612FNG PWM Duty vs. Gercek Dart Cikis Hizi (v0)")
    ax.set_xlabel("PWM Duty Degeri (50 - 255)")
    ax.set_ylabel("Namlu Cikis Hizi v0 (m/s)")
    ax.set_xlim(45, 262)
    ax.set_ylim(0.0, max(13.5, float(np.max(all_v0)) * 1.15))
    ax.legend(loc="upper left")

    return safe_savefig(fig, Path(out_png), dpi=300)


def _print_summary_and_snippet(csv_path: Path) -> list[dict]:
    rows = load_calibration_csv(csv_path)
    if not rows:
        print(f"[BILGI] Henuz kayitli olcum bulunamadi: {csv_path}")
        return []
    summary = summarize_by_pwm(rows)
    print("\n" + "=" * 72)
    print(f"KALIBRASYON OZETI ({len(rows)} atis) -> {csv_path}")
    print("-" * 72)
    print(f"{'PWM':>5} | {'N':>3} | {'v_ort (m/s)':>11} | {'v0 (m/s)':>10} | {'Std':>7} | {'Min..Max':>15}")
    print("-" * 72)
    for item in summary:
        rng = f"{item['v0_min']:.2f}..{item['v0_max']:.2f}"
        print(
            f"{item['pwm']:>5} | {item['n']:>3} | {item['v_avg_mean']:>11.3f} | "
            f"{item['v0_mean']:>10.3f} | {item['v0_std']:>7.3f} | {rng:>15}"
        )
    print("=" * 72)
    print(format_lookup_snippet(summary))
    print("=" * 72)
    return rows


def run_video_tool(args: argparse.Namespace) -> int:
    import cv2

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[HATA] Video dosyasi bulunamadi: {video_path}")
        return 1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[HATA] Video acilamadi: {video_path}")
        return 1

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    container_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = float(args.fps)

    print("=" * 72)
    print(f"Video          : {video_path.name} ({total_frames} kare)")
    print(f"Dosya FPS      : {container_fps:.2f} | Hesap FPS: {fps:.2f}")
    if container_fps > 0.0 and abs(container_fps - fps) > 5.0:
        print(
            f"[NOT] Telefon slow-motion videolari genelde {container_fps:.0f} FPS paketlenir; "
            f"gercek zaman hesabi --fps={fps:.1f} ile yapilacaktir."
        )
    print(f"Bant Araligi   : {args.ref_dist:.3f} m | Namlu-Bant1: {args.muzzle_offset:.3f} m")
    print("Tus Kisayollari: [D/A]=+/-1 kare | [W/S]=+/-10 | [E/F]=+/-60 | [Sol Tik]=Nokta")
    print("                 [Z]=Son noktayi geri al | [R]=Temizle | [C]=Bant yeniden sec")
    print("                 [P]=PWM degistir | [Enter/Space]=Atisi CSV'ye kaydet | [Q]=Bitir")
    print("=" * 72)

    state: dict = {
        "frame_idx": 0,
        "tape_pts": [],
        "px_per_m": None,
        "axis_unit": (1.0, 0.0),
        "shot_pts": [],
        "active_pwm": int(args.pwm),
        "saved_count": len(load_calibration_csv(Path(args.csv))),
        "frame": None,
        "dirty": True,
    }

    win_name = "240 FPS Dart Hiz Kalibrasyonu"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    def read_frame(idx: int):
        clamped = max(0, min(max(0, total_frames - 1), int(idx)))
        if clamped != state["frame_idx"] or state["frame"] is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
            ok, frm = cap.read()
            if ok and frm is not None:
                state["frame"] = frm
                state["frame_idx"] = clamped
                cv2.setTrackbarPos("Kare", win_name, clamped)

    def on_trackbar(pos: int) -> None:
        if pos != state["frame_idx"]:
            read_frame(pos)

    if total_frames > 1:
        cv2.createTrackbar("Kare", win_name, 0, total_frames - 1, on_trackbar)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if state["px_per_m"] is None:
                state["tape_pts"].append((float(x), float(y)))
                if len(state["tape_pts"]) == 2:
                    try:
                        px_per_m, unit = compute_tape_calibration(
                            state["tape_pts"][0],
                            state["tape_pts"][1],
                            args.ref_dist,
                        )
                        state["px_per_m"] = px_per_m
                        state["axis_unit"] = unit
                        print(f"[OLCEK] 1.00 m = {px_per_m * args.ref_dist:.1f} px -> {px_per_m:.1f} px/m")
                    except ValueError as exc:
                        print(f"[HATA] {exc}")
                        state["tape_pts"].clear()
            else:
                state["shot_pts"].append((state["frame_idx"], float(x), float(y)))
        elif event == cv2.EVENT_RBUTTONDOWN:
            if state["shot_pts"]:
                state["shot_pts"].pop()
            elif state["tape_pts"] and state["px_per_m"] is None:
                state["tape_pts"].pop()

    cv2.setMouseCallback(win_name, on_mouse)
    read_frame(0)

    while True:
        frm = state["frame"]
        if frm is None:
            break

        vis = frm.copy()
        h, w = vis.shape[:2]

        # Kalibrasyon elektrik bantlarini ciz
        for idx, pt in enumerate(state["tape_pts"]):
            px, py = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(vis, (px, py), 6, (0, 255, 255), -1)
            cv2.line(vis, (px, 0), (px, h), (0, 255, 255), 1)
            cv2.putText(vis, f"Bant {idx + 1}", (px + 8, max(25, py - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if len(state["tape_pts"]) == 2:
            p1 = (int(round(state["tape_pts"][0][0])), int(round(state["tape_pts"][0][1])))
            p2 = (int(round(state["tape_pts"][1][0])), int(round(state["tape_pts"][1][1])))
            cv2.line(vis, p1, p2, (0, 200, 255), 2)

        # Dart tiklama noktalarini ciz
        for i, (f_i, dx, dy) in enumerate(state["shot_pts"]):
            color = (0, 255, 0) if f_i == state["frame_idx"] else (255, 180, 0)
            px, py = int(round(dx)), int(round(dy))
            cv2.circle(vis, (px, py), 5, color, -1)
            cv2.putText(vis, f"#{i + 1} f={f_i}", (px + 8, py + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Ust bilgi paneli
        cv2.rectangle(vis, (10, 10), (min(w - 10, 860), 125), (15, 20, 30), -1)
        cv2.putText(
            vis,
            f"Kare: {state['frame_idx']}/{max(0, total_frames - 1)} | FPS: {fps:.1f} | "
            f"PWM: {state['active_pwm']}/255 | Kayitli Atis: {state['saved_count']}",
            (22, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 245, 255),
            2,
        )

        if state["px_per_m"] is None:
            status_txt = f"ADIM 1: Elektrik Bantlarina Sol Tikla ({len(state['tape_pts'])}/2) - {args.ref_dist:.2f} m"
            status_col = (0, 220, 255)
        elif len(state["shot_pts"]) < 2:
            status_txt = (
                f"OLCEK: {state['px_per_m']:.1f} px/m | "
                f"Dart ucuna en az 2 farkli karede tikla ({len(state['shot_pts'])} nokta)"
            )
            status_col = (0, 255, 160)
        else:
            try:
                m = fit_shot_velocity(
                    points=state["shot_pts"],
                    origin_xy=state["tape_pts"][0],
                    axis_unit=state["axis_unit"],
                    px_per_m=state["px_per_m"],
                    fps=fps,
                    pwm=state["active_pwm"],
                    drag_k=args.drag_k,
                    muzzle_offset_m=args.muzzle_offset,
                )
                status_txt = (
                    f"n={m.n_points} | v_ort={m.v_avg_mps:.2f} m/s | "
                    f"v0={m.v0_mps:.2f} m/s | R2={m.r_squared:.4f} | [ENTER]=Kaydet"
                )
                status_col = (0, 255, 128)
            except ValueError as exc:
                status_txt = f"Fit hatasi: {exc}"
                status_col = (0, 120, 255)

        cv2.putText(vis, status_txt, (22, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_col, 2)
        cv2.putText(
            vis,
            "[D/A]:+/-1  [W/S]:+/-10  [E/F]:+/-60  [Z]:Geri  [R]:Temizle  [C]:Bant  [P]:PWM  [G]:Grafik  [Q]:Cikis",
            (22, 106),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (180, 195, 215),
            1,
        )

        cv2.imshow(win_name, vis)
        key = cv2.waitKey(20) & 0xFF
        if key == 255:
            continue

        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("d"), ord(".")):
            read_frame(state["frame_idx"] + 1)
        elif key in (ord("a"), ord(",")):
            read_frame(state["frame_idx"] - 1)
        elif key in (ord("w"), ord("W")):
            read_frame(state["frame_idx"] + 10)
        elif key in (ord("s"), ord("S")):
            read_frame(state["frame_idx"] - 10)
        elif key in (ord("e"), ord("E")):
            read_frame(state["frame_idx"] + 60)
        elif key in (ord("f"), ord("F")):
            read_frame(state["frame_idx"] - 60)
        elif key in (ord("z"), ord("Z")):
            if state["shot_pts"]:
                state["shot_pts"].pop()
        elif key in (ord("r"), ord("R")):
            state["shot_pts"].clear()
        elif key in (ord("c"), ord("C")):
            state["tape_pts"].clear()
            state["shot_pts"].clear()
            state["px_per_m"] = None
            print("[BILGI] Bant kalibrasyonu sifirlandi; iki banda yeniden tiklayin.")
        elif key in (ord("p"), ord("P")):
            try:
                raw_pwm = input(f"\nYeni aktif PWM girin (50..255, mevcut={state['active_pwm']}): ").strip()
                if raw_pwm:
                    val = int(raw_pwm)
                    if 50 <= val <= 255:
                        state["active_pwm"] = val
                        print(f"[PWM] Aktif PWM = {val}")
                    else:
                        print("[UYARI] PWM 50..255 araliginda olmalidir.")
            except (ValueError, EOFError):
                print("[UYARI] Gecersiz PWM girisi.")
        elif key in (13, 10, 32):
            if state["px_per_m"] is None or len(state["shot_pts"]) < 2:
                print("[UYARI] Kaydetmek icin once bant olcegi ve en az 2 dart noktasi secin.")
                continue
            try:
                m = fit_shot_velocity(
                    points=state["shot_pts"],
                    origin_xy=state["tape_pts"][0],
                    axis_unit=state["axis_unit"],
                    px_per_m=state["px_per_m"],
                    fps=fps,
                    pwm=state["active_pwm"],
                    drag_k=args.drag_k,
                    muzzle_offset_m=args.muzzle_offset,
                )
                append_measurement_csv(
                    csv_path=Path(args.csv),
                    m=m,
                    video_name=video_path.name,
                    fps=fps,
                    ref_dist_m=args.ref_dist,
                    voltage_v=args.voltage,
                )
                state["saved_count"] += 1
                state["shot_pts"].clear()
                print(
                    f"[KAYIT #{state['saved_count']}] PWM={m.pwm} | "
                    f"v_ort={m.v_avg_mps:.3f} m/s | v0={m.v0_mps:.3f} m/s | R2={m.r_squared:.4f}"
                )
            except ValueError as exc:
                print(f"[HATA] {exc}")
        elif key in (ord("g"), ord("G")):
            rows = _print_summary_and_snippet(Path(args.csv))
            if rows:
                out_path = generate_calibration_plot(rows, Path(args.out_png))
                print(f"[GRAFIK] Kaydedildi -> {out_path}")

    cap.release()
    cv2.destroyAllWindows()

    rows = _print_summary_and_snippet(Path(args.csv))
    if rows:
        out_path = generate_calibration_plot(rows, Path(args.out_png))
        print(f"[GRAFIK] Kaydedildi -> {out_path}")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="240 FPS videoda iki elektrik bandi arasindaki dart hizini olcer ve PWM-hiz grafigi uretir."
    )
    parser.add_argument("video", nargs="?", default=None, help="240 FPS test videosunun yolu (--fit-only yoksa zorunlu).")
    parser.add_argument("--fps", type=float, default=240.0, help="Gercek cekim FPS degeri (varsayilan: 240.0).")
    parser.add_argument("--ref-dist", type=float, default=1.00, help="Iki elektrik bandi arasi gercek mesafe (metre, varsayilan: 1.00).")
    parser.add_argument("--muzzle-offset", type=float, default=0.15, help="Namlu cikisindan 1. banda olan mesafe (metre, varsayilan: 0.15).")
    parser.add_argument("--drag-k", type=float, default=CONFIG.ballistics.drag_k, help="Karesel surukleme katsayisi k (1/m).")
    parser.add_argument("--pwm", type=int, default=150, help="Baslangic aktif PWM degeri (50..255).")
    parser.add_argument("--voltage", type=float, default=None, help="Opsiyonel pil/kaynak voltaji (V).")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV_PATH), help="Olcumlerin yazilacagi CSV dosyasi.")
    parser.add_argument("--out-png", type=str, default=str(DEFAULT_PLOT_PATH), help="300 DPI kalibrasyon grafigi cikti yolu.")
    parser.add_argument("--fit-only", action="store_true", help="Video acmadan mevcut CSV'den ozet ve grafik uretir.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.fit_only:
        rows = _print_summary_and_snippet(Path(args.csv))
        if not rows:
            return 1
        out_path = generate_calibration_plot(rows, Path(args.out_png))
        print(f"[GRAFIK] Kaydedildi -> {out_path}")
        return 0

    if not args.video:
        print("[HATA] Video yolu vermelisiniz veya --fit-only kullanmalisiniz.")
        return 2
    return run_video_tool(args)


if __name__ == "__main__":
    raise SystemExit(main())
