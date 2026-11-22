#!/usr/bin/env python3
"""
Projedeki 3 gorev paketinin (`turret_fcs`, `turret_basket`, `turret_dart`)
README mimari, akis ve donanim SVG diyagramlarini guncel CONFIG ve Optuna JSON
parametrelerinden otomatik olarak yeniden uretir.

Cikti:
  turret_fcs/docs/assets/turret_fcs_architecture.svg
  turret_fcs/docs/assets/turret_fcs_flowchart.svg
  turret_fcs/docs/assets/turret_fcs_hardware.svg
  turret_basket/docs/assets/turret_basket_architecture.svg
  turret_basket/docs/assets/turret_basket_flowchart.svg
  turret_dart/docs/assets/turret_dart_architecture.svg
  turret_dart/docs/assets/turret_dart_flowchart.svg

Diyagramlar harici bir cizim araci gerektirmeyen saf SVG'dir; GitHub ve
tarayicilarda dogrudan goruntulenir.
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from turret_basket.config import CONFIG as BASKET_CONFIG  # noqa: E402
from turret_dart.config import CONFIG as DART_CONFIG  # noqa: E402
from turret_fcs.config import CONFIG  # noqa: E402
from turret_fcs.protocol import CMD_FRAME_LEN, TLM_FRAME_LEN  # noqa: E402

ASSETS = ROOT / "turret_fcs" / "docs" / "assets"
BASKET_ASSETS = ROOT / "turret_basket" / "docs" / "assets"
DART_ASSETS = ROOT / "turret_dart" / "docs" / "assets"
FONT = "Segoe UI, Arial, sans-serif"


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

INK = "#f8fafc"
MUTED = "#cbd5e1"
NOTE = "#94a3b8"
BG = "#121212"

DARK_CARD_FILLS = {
    "#7c3aed": "#181228",  # mor (YOLO / RL / C270)
    "#8b5cf6": "#181228",
    "#2563eb": "#0c182c",  # mavi (LiDAR / Host)
    "#1d4ed8": "#0c182c",
    "#3b82f6": "#0c182c",
    "#0ea5e9": "#071e2c",  # gok mavisi (Donanim / Kamera yakalama)
    "#0e7490": "#071e2c",  # siyan (STM32)
    "#0891b2": "#071e2c",
    "#06b6d4": "#071e2c",
    "#0f766e": "#07201c",  # teal (Hedef secici, devriye, Kalman, balistik)
    "#10b981": "#07201c",
    "#15803d": "#072118",  # yesil (Servolar, volan, solenoid eyleme)
    "#16a34a": "#072118",
    "#b45309": "#241606",  # kehribar / amber (Kilit yoneticisi, P kontrolcu, HUD)
    "#f59e0b": "#241606",
    "#ea580c": "#261306",  # turuncu (XL4015, motor hatti)
    "#c2410c": "#261306",
    "#f97316": "#261306",
    "#dc2626": "#260c12",  # kirmizi (Firlatma, solenoid darbe, atis sekansi)
    "#ef4444": "#260c12",
    "#64748b": "#141c28",  # arduvaz / slate (Mod secimi, bekleme, devriye dongusu)
}

BRIGHT_ACCENTS = {
    "#7c3aed": "#a78bfa",
    "#8b5cf6": "#c4b5fd",
    "#2563eb": "#60a5fa",
    "#1d4ed8": "#60a5fa",
    "#3b82f6": "#93c5fd",
    "#0ea5e9": "#38bdf8",
    "#0e7490": "#22d3ee",
    "#0891b2": "#22d3ee",
    "#06b6d4": "#67e8f9",
    "#0f766e": "#34d399",
    "#10b981": "#6ee7b7",
    "#15803d": "#4ade80",
    "#16a34a": "#86efac",
    "#b45309": "#fbbf24",
    "#f59e0b": "#fde68a",
    "#ea580c": "#fb923c",
    "#c2410c": "#fdba74",
    "#f97316": "#fdba74",
    "#dc2626": "#f87171",
    "#ef4444": "#fca5a5",
    "#64748b": "#94a3b8",
}

BORDER_ACCENTS = {
    "#7c3aed": "#8b5cf6",
    "#2563eb": "#3b82f6",
    "#1d4ed8": "#3b82f6",
    "#0ea5e9": "#0284c7",
    "#0e7490": "#0891b2",
    "#0891b2": "#0891b2",
    "#0f766e": "#0d9488",
    "#15803d": "#16a34a",
    "#b45309": "#d97706",
    "#ea580c": "#ea580c",
    "#c2410c": "#ea580c",
    "#dc2626": "#ef4444",
    "#64748b": "#475569",
}


class SVG:
    def __init__(self, width: int, height: int, background: str = BG):
        self.width = width
        self.height = height
        self.background = background
        self.parts: list[str] = []
        self.markers: dict[str, str] = {}

    def add(self, value: str) -> None:
        self.parts.append(value)

    def rect(self, x, y, w, h, fill, stroke="none", rx=10, sw=1.4, dash=None, opacity=1.0):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" ry="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash_attr} opacity="{opacity}"/>'
        )

    def text(self, x, y, value, size=12, color=INK, weight="normal", anchor="start", opacity=1.0):
        self.add(
            f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" '
            f'fill="{color}" font-weight="{weight}" text-anchor="{anchor}" opacity="{opacity}">'
            f"{escape(str(value))}</text>"
        )

    def lines(self, x, y, values, size=12, color=INK, leading=17, weight="normal", anchor="start"):
        tspans = []
        for index, value in enumerate(values):
            dy = 0 if index == 0 else leading
            tspans.append(f'<tspan x="{x}" dy="{dy}">{escape(str(value))}</tspan>')
        self.add(
            f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{"".join(tspans)}</text>'
        )

    def marker(self, color: str) -> str:
        key = color.replace("#", "")
        if key not in self.markers:
            self.markers[key] = color
        return f"arrow-{key}"

    def arrow(self, points, color, width=2.0, label=None, label_at=None, dash=None, curve=False):
        draw_color = BRIGHT_ACCENTS.get(color, color)
        marker = self.marker(draw_color)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        if curve and len(points) == 3:
            (x1, y1), (cx, cy), (x2, y2) = points
            path = f"M {x1} {y1} Q {cx} {cy} {x2} {y2}"
        else:
            path = "M " + " L ".join(f"{x} {y}" for x, y in points)
        self.add(
            f'<path d="{path}" fill="none" stroke="{draw_color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash_attr} '
            f'marker-end="url(#{marker})"/>'
        )
        if label and label_at:
            self.badge(label_at[0], label_at[1], label, color)

    def badge(self, x, y, label, color):
        width = max(44, len(label) * 6.3 + 14)
        border_color = BRIGHT_ACCENTS.get(color, color)
        self.rect(x - width / 2, y - 10, width, 20, "#111827", border_color, rx=5, sw=1.1)
        self.text(x, y + 3.6, label, size=9.5, color=border_color, weight="bold", anchor="middle")

    def card(self, x, y, w, h, title, subtitle, bullets, accent, fill=None, tag=None):
        card_fill = fill if fill is not None else DARK_CARD_FILLS.get(accent, "#141c28")
        border_color = BORDER_ACCENTS.get(accent, accent)
        accent_bar = BRIGHT_ACCENTS.get(accent, accent)
        self.rect(x, y, w, h, card_fill, border_color, rx=12, sw=1.6)
        self.rect(x, y, 6, h, accent_bar, "none", rx=3, sw=0)
        self.text(x + 18, y + 27, title, size=14.5, color=INK, weight="bold")
        if subtitle:
            sub_color = BRIGHT_ACCENTS.get(accent, accent)
            self.text(x + 18, y + 47, subtitle, size=10.5, color=sub_color, weight="bold")
        start = y + 68 if subtitle else y + 52
        for index, bullet in enumerate(bullets):
            self.text(x + 18, start + index * 17, f"- {bullet}", size=11.2, color=MUTED)
        if tag:
            self.text(x + w - 14, y + h - 10, tag, size=9, color=NOTE, anchor="end")

    def band(self, x, y, w, h, title, color, fill):
        border_color = BORDER_ACCENTS.get(color, color)
        title_color = BRIGHT_ACCENTS.get(color, color)
        self.rect(x, y, w, h, fill, border_color, rx=16, sw=1.3, dash="7 5")
        self.text(x + 18, y + 27, title, size=13.5, color=title_color, weight="bold")

    def diamond(self, cx, cy, w, h, lines, fill, stroke):
        points = f"{cx},{cy - h / 2} {cx + w / 2},{cy} {cx},{cy + h / 2} {cx - w / 2},{cy}"
        border_color = BRIGHT_ACCENTS.get(stroke, stroke)
        self.add(f'<polygon points="{points}" fill="{fill}" stroke="{border_color}" stroke-width="1.5"/>')
        start_y = cy - (len(lines) - 1) * 9
        self.lines(cx, start_y, lines, size=11.5, color=INK, leading=18, weight="bold", anchor="middle")

    def save(self, path: Path):
        marker_defs = []
        for key, color in self.markers.items():
            marker_defs.append(
                f'<marker id="arrow-{key}" viewBox="0 0 10 10" refX="9" refY="5" '
                f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{color}"/></marker>'
            )
        body = "\n".join(self.parts)
        output = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" style="background: {self.background}; background-color: {self.background}; color-scheme: dark;" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" role="img">\n'
            "<defs>\n" + "\n".join(marker_defs) + "\n</defs>\n"
            f'<rect width="{self.width}" height="{self.height}" fill="{self.background}"/>\n'
            f"{body}\n</svg>\n"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output, encoding="utf-8")
        print(f"[OK] {path.relative_to(ROOT)}")


def architecture() -> None:
    C = CONFIG
    svg = SVG(1600, 1120)
    svg.text(40, 34, "Turret FCS - Sistem Mimarisi", size=21, color=INK, weight="bold")
    svg.text(
        40, 57,
        "Kamera + LiDAR -> algilama -> kestirim/balistik -> P(+DOB) veya 15-D PPO -> STM32 -> servo/firlatma",
        size=12, color=NOTE,
    )

    # Katman 1
    svg.band(28, 78, 1544, 198, "1. ALGILAMA VE SENSOR FUSYONU", "#7c3aed", "#141022")
    svg.card(
        48, 112, 462, 146,
        "Logitech C270 Kamera",
        f"1280x720 @ 30 FPS | FOV {C.optics.h_fov_deg:.1f} x {C.optics.v_fov_deg:.1f} derece",
        [
            "camera_thread.py: ayri thread, en guncel kare",
            "Bayat kare korumasi (350 ms) ve kare kimligi",
            f"Piksel -> aci (fx {C.optics.compute_fx():.1f}, fy {C.optics.compute_fy():.1f})",
        ],
        "#7c3aed", tag="camera_thread.py",
    )
    svg.card(
        532, 112, 486, 146,
        "YOLOv8n + ByteTrack",
        "Yalnizca ozel best.pt (COCO fallback kapali)",
        [
            f"Arama esigi conf >= {C.selector.min_conf:.2f}",
            f"Kilitli takipte conf >= {C.selector.track_min_conf:.2f} (5 kare histerezis)",
            f"Sinir kutusu + track ID + {C.selector.spatial_gate_px:.0f} px uzamsal kapi",
        ],
        "#7c3aed", tag="target_selector.py",
    )
    svg.card(
        1040, 112, 514, 146,
        "TF-Luna ToF LiDAR",
        f"850 nm | {C.lidar.min_distance_m:.1f} - {C.lidar.max_distance_m:.1f} m | 100 Hz UART",
        [
            "STM32 USART1 atomik double-buffer (250 ms timeout)",
            "3.3 cm dikey paralaks + %60 cekirdek + duvar reddi",
            f"Sicrama ({C.lidar.jump_threshold_m:.2f} m) ve {C.lidar.stability_window} kare kararlilik kapisi",
        ],
        "#2563eb", tag="fcs_manager.py",
    )

    # Katman 2
    svg.band(28, 296, 1544, 254, "2. FCS CEKIRDEGI - KARAR, KESTIRIM VE BALISTIK", "#0f766e", "#071b18")
    svg.card(
        48, 330, 310, 104,
        "Hedef Secici",
        "TargetSelector",
        [
            "Alan / en-boy / guven filtreleri",
            f"ByteTrack ID ve {C.selector.max_lost_frames} kare kayip toleransi",
        ],
        "#0f766e", tag="target_selector.py",
    )
    svg.card(
        48, 448, 310, 84,
        "Devriye Ureteci",
        "PatrolGenerator + 100 Hz STM32",
        [
            f"{C.patrol.wait_delay_sec:.1f} s bekleme, vektorel donus",
            f"{C.patrol.scan_period_sec:.0f} s C1 smoothstep figure-8",
        ],
        "#0f766e", tag="patrol_generator.py",
    )
    svg.card(
        382, 330, 388, 202,
        "CV Kalman + Ego Telafisi",
        "[x, y, vx, vy] | Joseph formu",
        [
            f"Q/R: sigma_a {C.kalman.sigma_a:.1f} px/s^2, r_var {C.kalman.r_var:.1f} px^2",
            f"1. derece aktuator gozlemcisi (tau {C.control.ego_tau_s * 1000:.0f} ms)",
            f"{C.kalman.outlier_jump_px:.0f} px / %99.9 Ki-kare + aday geri oynatma",
            f"{C.kalman.velocity_deadband_low_px_s:.0f}-{C.kalman.velocity_deadband_high_px_s:.0f} px/s cikis hiz olu bolgesi",
        ],
        "#0f766e", tag="kalman_filter.py",
    )
    svg.card(
        794, 330, 354, 202,
        "Balistik ve Lead",
        "Karesel RK4 + yercekimi telafisi",
        [
            f"t_flight: RK4 + {C.control.lead_time_offset_s:.3f} s (max {C.control.lead_time_max_s:.2f} s)",
            f"1.2 g karesel surukleme (k={C.ballistics.drag_k:.4f} 1/m)",
            f"CAD v10 {C.ballistics.camera_to_muzzle_z_m * 100:.1f} cm namlu paralaksi",
            "Slew ileri beslemesi (delta_slew)",
        ],
        "#0f766e", tag="ballistics.py / fcs_manager.py",
    )
    svg.card(
        1172, 330, 382, 202,
        "Kilit Yoneticisi",
        "LockManager",
        [
            f"{C.lock.lock_threshold_frames} kare / {C.lock.lock_threshold_frames * C.rl.nominal_dt_s:.2f} s kararlilik",
            f"Dinamik esik {C.lock.gate_slow_deg:.2f} - {C.lock.gate_fast_deg:.2f} derece",
            f"+{C.lock.lock_exit_margin_deg:.2f} derece cikis histerezisi",
            "2B Gauss vurus olasiligi (ncx2, min %25)",
        ],
        "#b45309", tag="lock_manager.py",
    )

    # Katman 3
    svg.band(28, 568, 1544, 230, "3. KONTROL KATMANI - IKI BAGIMSIZ MOD", "#b45309", "#1a1408")
    dob_bullet = (
        f"DOB (Trial #108): gain {C.control.dob_gain:.2f}, tau {C.control.dob_tau_s * 1000:.1f} ms (3k)"
        if C.control.dob_enabled
        else "DOB kapali (yalnizca saf P)"
    )
    svg.card(
        48, 604, 470, 166,
        "P Kontrolcu + Ayristirilmis DOB",
        "Tip-1 P, tek EMA, asimetrik frenleme + in-flight sonum",
        [
            f"Kp {C.control.kp_pan:.4f}/{C.control.kp_tilt:.4f} | DB {C.control.deadband_pan_deg:.2f}/{C.control.deadband_tilt_deg:.2f} deg",
            dob_bullet,
            f"Ivme {C.control.cmd_accel_pan_deg_s2:.0f}/{C.control.cmd_accel_tilt_deg_s2:.0f} deg/s^2 | Adim {C.actuator.max_step_pan_deg:.2f}/{C.actuator.max_step_tilt_deg:.2f} deg",
        ],
        "#b45309", tag="p_controller.py / dob.py",
    )
    svg.card(
        542, 604, 322, 166,
        "Operator Mod Secimi",
        "[M] P/RL | [O] Webots P-DOB ac/kapat",
        [
            "P (+DOB): hassas, dusuk titresim",
            "RL: cevik manevra takibi (15-D PPO)",
            "[O]: Webots P'de darbesiz DOB gecisi",
        ],
        "#64748b", tag="keymap.py",
    )
    svg.card(
        890, 604, 664, 166,
        "RL Kontrolcu - Cevik Takip",
        "Saf PPO | 15-64-64-2 NumPy MLP (Simetrik)",
        [
            "15 boyut: hata(2), d_err(2), mesafe(1), eylem(t-1..4), disli yonu(2)",
            f"Sarmalayici (#99): DB {C.rl.deadband_pan_deg:.2f}/{C.rl.deadband_tilt_deg:.2f}, taper {C.rl.taper_pan_deg:.2f}/{C.rl.taper_tilt_deg:.2f} deg",
            f"Yon degistirme {C.rl.reversal_damping:.2f} (3k), in-flight {C.rl.in_flight_damping:.2f}, P harmani yok",
        ],
        "#7c3aed", tag="rl_controller.py",
    )

    # Katman 4
    svg.band(28, 818, 1544, 260, "4. GOMULU DENETLEYICI, EYLEME VE OPERATOR ARAYUZU", "#0e7490", "#061b24")
    svg.card(
        48, 854, 448, 198,
        "STM32F401RE",
        "ARM Cortex-M4 @ 84 MHz | 115200 Baud",
        [
            f"{CMD_FRAME_LEN} bayt TX / {TLM_FRAME_LEN} bayt RX ikili protokol",
            "100 Hz telemetri + devriye mikro-interpolatoru",
            "300 ms heartbeat + 800 ms IWDG + HardFault acil kesme",
            "Zaman tabanli Pan 45 / Tilt 22.5 deg/s servo siniri",
        ],
        "#0e7490", tag="turret_fcs/stm32",
    )
    svg.card(
        516, 854, 476, 198,
        "Eyleyiciler ve Firlatma",
        "2 eksen gimbal + TB6612FNG cift volan + solenoid",
        [
            f"Pan {C.mount.pan_limit_min:.0f}/+{C.mount.pan_limit_max:.0f} deg | Tilt {C.mount.tilt_limit_min:.0f}/+{C.mount.tilt_limit_max:.0f} deg",
            "MG996R / DS3218 servolar (50 Hz PWM, merkezli 1.61 deg bosluk)",
            "Cift FF-180 volan: PB0 TIM1_CH2N 20 kHz PWM + 150 ms soft-start",
            f"{C.ballistics.firing_pulse_s * 1000:.0f} ms solenoid darbe + 150 ms reload",
        ],
        "#dc2626", tag="servo_driver.c / flywheel_solenoid.c",
    )
    svg.card(
        1012, 854, 542, 198,
        "HUD, Telemetri ve Kayit",
        "MIL-STD taktik arayuz",
        [
            "Nisangah, kilit bari, LEAD ibresi, vurus olasiligi",
            "P (+DOB) / RL mod banneri, [O] Webots DOB ve olay gunlugu",
            "35 kolon CSV (sema 2.1) + meta.json + _events.csv",
            "Webots dijital ikiz: 96 ms gecikme, 30 ms ZOH lag, merkezli backlash",
        ],
        "#b45309", tag="fcs_hud.py / telemetry.py",
    )

    # Oklar
    svg.arrow([(510, 185), (532, 185)], "#7c3aed", label="kare", label_at=(521, 170))
    svg.arrow([(775, 258), (775, 282), (203, 282), (203, 330)], "#7c3aed", label="bbox + ID", label_at=(470, 276))
    svg.arrow([(1297, 258), (1297, 282), (576, 282), (576, 330)], "#2563eb", label="mesafe", label_at=(920, 276))
    svg.arrow([(358, 382), (382, 382)], "#0f766e")
    svg.arrow([(770, 430), (794, 430)], "#0f766e", label="durum", label_at=(782, 414))

    svg.arrow([(1148, 430), (1172, 430)], "#0f766e", label="hata", label_at=(1160, 414))
    svg.arrow([(970, 532), (970, 556), (283, 556), (283, 604)], "#b45309", label="aci + lead", label_at=(620, 550))
    svg.arrow([(1060, 532), (1060, 556), (1112, 556), (1112, 604)], "#7c3aed", label="15D gozlem", label_at=(1140, 574))
    svg.arrow([(542, 687), (518, 687)], "#b45309", label="P", label_at=(530, 673))
    svg.arrow([(864, 687), (890, 687)], "#7c3aed", label="RL", label_at=(877, 673))
    svg.arrow([(283, 770), (283, 854)], "#b45309", label="adim (P)", label_at=(283, 812))
    svg.arrow([(1112, 770), (1112, 790), (360, 790), (360, 854)], "#7c3aed", label="adim (RL)", label_at=(640, 780))
    svg.arrow([(496, 953), (516, 953)], "#dc2626", label="PWM", label_at=(506, 938))
    svg.arrow([(448, 854), (448, 814), (1100, 814), (1100, 854)], "#0e7490", label="UART telemetri", label_at=(774, 804))
    svg.arrow([(1352, 532), (1352, 836), (1284, 836), (1284, 854)], "#b45309", label="kilit + p_hit", label_at=(1318, 826))

    svg.text(40, 1104, "Not: Tum sayisal degerler turret_fcs/config.py (CONFIG) ile ayni kaynaktan gelir.", size=10.5, color=NOTE)
    svg.save(ASSETS / "turret_fcs_architecture.svg")


def flowchart() -> None:
    C = CONFIG
    svg = SVG(1180, 1860)
    svg.text(40, 36, "Turret FCS - Calisma Akisi", size=21, color=INK, weight="bold")
    svg.text(40, 58, "Her kamera karesinde tekrarlanan algilama, takip, kilit ve atis zinciri", size=12, color=NOTE)

    center = 590
    width = 560
    left = center - width // 2

    def step(y, h, title, bullets, color):
        svg.card(left, y, width, h, title, None, bullets, color)

    # Baslangic
    svg.rect(390, 84, 400, 52, "#062e24", "#059669", rx=26, sw=1.6)
    svg.text(center, 116, "BASLANGIC: sistem ve modeller yuklenir", size=13, color="#6ee7b7", weight="bold", anchor="middle")

    step(166, 86, "1. Donanim ve model baslatma", [
        "Kamera, STM32, LiDAR ve ozel weights/best.pt yuklenir",
        "Telemetri oturumu (sema 2.1) ve HUD olay gunlugu acilir",
    ], "#0ea5e9")
    step(282, 74, "2. Kare yakalama", [
        "camera_thread en guncel kareyi verir; bayat kare (350 ms) reddedilir",
    ], "#0ea5e9")
    step(386, 84, "3. YOLOv8n (best.pt) + ByteTrack", [
        "Yalnizca ozel best.pt ile hedef kutulari ve ID uretilir (COCO yok)",
        f"Arama ({C.selector.min_conf:.2f}) / kilitli takip ({C.selector.track_min_conf:.2f}) esikleri uygulanir",
    ], "#7c3aed")

    svg.diamond(center, 540, 300, 104, ["4. Guvenilir", "hedef var mi?"], "#1c142c", "#7c3aed")
    svg.arrow([(590, 252), (590, 282)], "#0ea5e9")
    svg.arrow([(590, 356), (590, 386)], "#0ea5e9")
    svg.arrow([(590, 470), (590, 488)], "#7c3aed")

    # Hedef yok -> devriye
    svg.card(54, 492, 310, 150, "HAYIR: Devriye", None, [
        f"{C.patrol.wait_delay_sec:.1f} s bekleme + vektorel donus",
        f"{C.patrol.scan_period_sec:.0f} s C1 smoothstep figure-8",
        "STM32 100 Hz mikro-interpolator",
        "Yeni karede tekrar ara",
    ], "#b45309", tag="patrol_generator.py")
    svg.arrow([(440, 540), (364, 540)], "#b45309", label="HAYIR", label_at=(402, 526))
    svg.arrow([(250, 492), (250, 310), (310, 310)], "#b45309", dash="6 5", label="dongu", label_at=(250, 410))

    # Hedef var -> secim ve kestirim
    step(620, 78, "5. Hedef secimi ve kimlik kapisi", [
        f"Merkeze en yakin guvenilir aday; {C.selector.spatial_gate_px:.0f} px kapi ve IoU handoff",
    ], "#0f766e")
    step(724, 92, "6. Kalman + menzil kapilama", [
        "CV Kalman: ego-telafisi + 100 px/Ki-kare + aday geri oynatma",
        "LiDAR: 3.3 cm iz + duvar reddi + 50 cm sicrama + 3 kare kararlilik",
    ], "#0f766e")
    step(842, 86, "7. Lead ve balistik", [
        "Karesel RK4 (1.2 g) + 5.7 cm CAD v10 dikey paralaks telafisi",
        "Nisan noktasi = olculen nokta + hiz * lead_time",
    ], "#0f766e")
    step(954, 86, "8. Kontrolcu + kayit", [
        "[P+DOB] ([O] Webots ac/kapat) veya [RL] 15-D Simetrik PPO",
        "Asimetrik frenleme + ivme siniri + DOB.record_applied()",
    ], "#b45309")
    svg.arrow([(590, 566), (590, 620)], "#7c3aed", label="EVET", label_at=(620, 596))
    svg.arrow([(590, 698), (590, 724)], "#0f766e")
    svg.arrow([(590, 816), (590, 842)], "#0f766e")
    svg.arrow([(590, 928), (590, 954)], "#0f766e")

    svg.diamond(center, 1100, 320, 112, ["9. Kilit", "dogrulandi mi?"], "#251708", "#b45309")
    svg.arrow([(590, 1040), (590, 1044)], "#b45309")
    svg.arrow([(430, 1100), (355, 1100)], "#b45309", label="HAYIR", label_at=(392, 1086))
    svg.card(44, 1052, 300, 112, "Takibe devam", None, [
        "Kilit sayaci azaltilir",
        "Yeni karede tekrar dene",
    ], "#64748b")
    svg.arrow([(194, 1052), (194, 325), (310, 325)], "#64748b", dash="6 5", label="dongu", label_at=(194, 780))

    step(1214, 80, "10. Kilitli hedef - atis izni", [
        "HUD: LEAD ibresi, kilit bari, 2B Gauss vurus olasiligi",
        "Operator [Y] ile atisi onaylar; [N] birakir",
    ], "#b45309")
    svg.diamond(center, 1390, 300, 104, ["11. [Y] ile", "atis onayi?"], "#251708", "#b45309")
    svg.arrow([(590, 1156), (590, 1214)], "#b45309", label="EVET", label_at=(620, 1188))
    svg.arrow([(590, 1294), (590, 1338)], "#b45309")
    svg.arrow([(440, 1390), (360, 1390)], "#64748b", label="HAYIR", label_at=(400, 1376))
    svg.card(48, 1342, 300, 96, "Beklemede kal", None, [
        "Atis baslatilmaz",
        "Kilit ve telemetri canli",
    ], "#64748b")

    step(1476, 116, "12. Kademeli atis sekansi", [
        f"SPINUP {C.flywheel.spinup_time_s:.2f} s + SLEW (hedef kaybinda iptal)",
        f"SETTLE {C.ballistics.settle_time_s:.2f} s -> FIRING {C.ballistics.firing_pulse_s * 1000:.0f} ms -> RECOVER {C.ballistics.recovery_time_s:.2f} s",
        f"EVAL {C.ballistics.eval_display_time_s:.2f} s; ilk {C.lock.post_fire_grace_duration_frames} kare kilit muafiyeti",
    ], "#dc2626")
    svg.arrow([(590, 1442), (590, 1476)], "#b45309", label="EVET", label_at=(620, 1460))
    svg.arrow([(590, 1592), (590, 1632)], "#dc2626")

    svg.rect(330, 1632, 520, 64, "#151e2e", "#475569", rx=16, sw=1.4)
    svg.text(center, 1660, "Yeni kare / yeni hedef: 2. adima don", size=13, color=INK, weight="bold", anchor="middle")
    svg.text(center, 1680, "E-STOP ve atis oncesi hedef kaybi iptali onceliklidir", size=11, color="#f87171", weight="bold", anchor="middle")
    svg.arrow([(330, 1664), (280, 1664), (280, 340), (310, 340)], "#64748b", dash="6 5", label="dongu", label_at=(280, 1550))

    svg.text(40, 1818, f"Kilit olcutu: {C.lock.lock_threshold_frames} kare kararlilik + dinamik esik ({C.lock.gate_slow_deg:.2f}-{C.lock.gate_fast_deg:.2f} deg) + histerezis. Atis yalnizca kilitli ve menzili dogrulanmisken tetiklenir.", size=10.5, color=NOTE)
    svg.save(ASSETS / "turret_fcs_flowchart.svg")


def hardware() -> None:
    C = CONFIG
    svg = SVG(1460, 900)
    svg.text(40, 38, "Turret FCS - Guc, Haberlesme ve Eyleme Mimarisi", size=21, color=INK, weight="bold")
    svg.text(40, 60, "12 V ana hat, 6 V motor hatti, izole solenoid surucusu ve STM32 cevre birimleri", size=12, color=NOTE)

    # Guc katmani
    svg.rect(28, 84, 660, 264, "#1f1208", "#c2410c", rx=16, sw=1.3, dash="7 5")
    svg.text(46, 110, "GUC DAGITIMI", size=13, color="#fdba74", weight="bold")
    svg.card(48, 128, 236, 88, "12 V DC Adaptor", "Ana guc girisi", ["KLD022 / 12 V hatti"], "#c2410c")
    svg.card(320, 128, 300, 88, "XL4015 DC-DC", "12 V -> 6 V buck", ["1000 uF dusuk ESR filtre"], "#ea580c")
    svg.card(48, 236, 572, 96, "6 V motor hatti", "Servolar ve volan motorlari", [
        "Pan / tilt servolar + TB6612FNG cift FF-180 volan",
        "Ortak ground yildiz noktasinda birlestirilir",
    ], "#ea580c")
    svg.card(710, 84, 340, 252, "Solenoid Surucu", "12 V darbe kolu", [
        "IRLZ44N logic-level N-MOSFET",
        "1N4007 ters EMK diyodu",
        "Optokuplor ile tetik izolasyonu",
        f"{C.ballistics.firing_pulse_s * 1000:.0f} ms darbe + 150 ms reload",
    ], "#dc2626", tag="flywheel_solenoid.c")
    svg.card(1080, 84, 332, 252, "Guvenlik ve Topraklama", "Donanim ve hata korumalari", [
        "Tum moduller ortak GND",
        "TIM1->CCER ve PB0/PB1 pull-down 0 V",
        "HardFault/BusFault/UsageFault acil kesme",
        "12 V ve 6 V hatlari ayri sigortali",
    ], "#0f766e")

    # Haberlesme / islem
    svg.rect(28, 360, 1384, 192, "#091428", "#1d4ed8", rx=16, sw=1.3, dash="7 5")
    svg.text(46, 386, "HABERLESME VE ISLEM", size=13, color="#93c5fd", weight="bold")
    svg.card(48, 404, 350, 122, "PC / Host", "Python 3.10-3.12", [
        "YOLOv8n + ByteTrack (best.pt)",
        "Kalman, Karesel RK4, P(+DOB) / RL",
        "MIL-STD HUD ve telemetri 2.1",
    ], "#1d4ed8")
    svg.card(430, 404, 360, 122, "STM32F401RE", "ARM Cortex-M4 @ 84 MHz", [
        "115200 Baud (8B TX / 10B RX) + ring lock",
        "100 Hz telemetri + devriye mikro-interpolatoru",
        "300 ms heartbeat / 800 ms IWDG / Fault kesme",
    ], "#1d4ed8")
    svg.card(822, 404, 350, 122, "TF-Luna LiDAR", "USART1 | 100 Hz", [
        "0.2 - 8.0 m ToF mesafe",
        "Atomik double-buffer + 250 ms timeout",
        "3.3 cm paralaks ve duvar reddi girdisi",
    ], "#0891b2")
    svg.card(1204, 404, 190, 122, "Kamera", "USB video", [
        "C270 1280x720",
        "30 FPS MJPG",
    ], "#7c3aed")

    # Eyleme
    svg.rect(28, 584, 1384, 246, "#071e14", "#15803d", rx=16, sw=1.3, dash="7 5")
    svg.text(46, 610, "EYLEME", size=13, color="#86efac", weight="bold")
    svg.card(48, 630, 330, 174, "Pan / Tilt Servolar", "MG996R / DS3218", [
        "50 Hz PWM (TIM3 CH1 / CH2)",
        f"Pan {C.mount.pan_limit_min:.0f}/+{C.mount.pan_limit_max:.0f} deg, Tilt {C.mount.tilt_limit_min:.0f}/+{C.mount.tilt_limit_max:.0f} deg (+45 Basket)",
        "Pan 45 / Tilt 22.5 deg/s hiz siniri",
        "0.1 deg cozunurluk + devriye mikro-interpol.",
    ], "#15803d")
    svg.card(408, 630, 330, 174, "Cift Volan", "FF-180 x 2 + TB6612FNG", [
        "23.500 RPM nominal atis devri",
        "PB0 TIM1_CH2N 20 kHz PWM",
        "150 ms inrush-korumali soft-start",
        "Atistan sonra kontrollu stop",
    ], "#15803d")
    svg.card(768, 630, 300, 174, "Solenoid", "JF-0530B", [
        "12 V darbe ile dart itisi",
        f"{C.ballistics.firing_pulse_s * 1000:.0f} ms enerjilenme",
        "150 ms mekanik reload",
        "Cift tetikleme kilidi",
    ], "#15803d")
    svg.card(1098, 630, 296, 174, "Operator Arayuzu", "HUD + klavye", [
        "Nisangah, kilit bari, LEAD, p_hit",
        "[M] P/RL, [O] Webots DOB, [P] devriye",
        "[Y] atis, [N] birak, [Space] E-stop",
        "35 kolon CSV + meta.json + _events.csv",
    ], "#b45309")

    # Oklar: guc
    svg.arrow([(284, 172), (320, 172)], "#c2410c", label="12 V", label_at=(302, 158))
    svg.arrow([(470, 216), (470, 236)], "#ea580c", label="6 V", label_at=(486, 226))
    svg.arrow([(284, 140), (710, 140)], "#c2410c", label="12 V", label_at=(497, 126))
    svg.arrow([(213, 332), (213, 630)], "#ea580c", label="6 V servo", label_at=(213, 365))
    svg.arrow([(573, 332), (573, 630)], "#ea580c", label="6 V volan", label_at=(573, 365))

    # Oklar: haberlesme
    svg.arrow([(398, 465), (430, 465)], "#1d4ed8", label="USB UART", label_at=(414, 450))
    svg.arrow([(822, 465), (790, 465)], "#0891b2", label="USART1", label_at=(806, 450))
    svg.arrow([(1204, 465), (1190, 465), (1190, 385), (223, 385), (223, 404)], "#7c3aed", dash="6 5", label="USB video", label_at=(707, 372))

    # Oklar: eyleme ve arayuz
    svg.arrow([(490, 526), (490, 580), (250, 580), (250, 630)], "#1d4ed8", label="50 Hz PWM", label_at=(370, 568))
    svg.arrow([(610, 526), (610, 630)], "#15803d", label="20 kHz PWM", label_at=(610, 580))
    svg.arrow([(730, 404), (730, 210), (710, 210)], "#dc2626", label="tetik", label_at=(745, 307))
    svg.arrow([(880, 336), (880, 630)], "#dc2626", label="12 V darbe", label_at=(880, 580))
    svg.arrow([(1246, 630), (1246, 545), (350, 545), (350, 526)], "#b45309", dash="6 5", label="HUD / Tus", label_at=(798, 532))

    svg.text(40, 872, "Not: Sinyal hatlari ile guc hatlari ayri tutulur; solenoid ve volan donuslerinde ortak ground tek noktada toplanir.", size=10.5, color=NOTE)
    svg.save(ASSETS / "turret_fcs_hardware.svg")


def basket_architecture() -> None:
    BC = BASKET_CONFIG
    tp = _load_json(ROOT / "turret_basket" / "rl" / "models" / "cup_tracker_params.json")
    db_p = float(tp.get("deadband_pan_deg", 0.095))
    db_t = float(tp.get("deadband_tilt_deg", 0.090))
    tp_p = float(tp.get("taper_pan_deg", 1.35))
    tp_t = float(tp.get("taper_tilt_deg", 0.60))
    inf_d = float(tp.get("in_flight_damping", 1.08))
    rev_d = float(tp.get("reversal_damping", 0.45))
    acc_p = float(tp.get("cmd_accel_pan_deg_s2", 196.88))
    acc_t = float(tp.get("cmd_accel_tilt_deg_s2", 121.88))
    aim_r = float(tp.get("aim_mouth_ratio", BC.cup.aim_mouth_ratio))
    total_seq = BC.ballistics.spinup_time_s + BC.ballistics.settle_time_s + BC.ballistics.firing_pulse_s + BC.ballistics.recovery_time_s

    svg = SVG(1600, 1120)
    svg.text(40, 34, "Turret Basket Challenge - Sistem Mimarisi", size=21, color=INK, weight="bold")
    svg.text(
        40, 57,
        "Kamera + LiDAR -> Kupa Agzi Tespiti -> 2-Asamali Hiyerarsik RL (15-D PPO + Reziduel RK4) -> STM32 -> Dart Basket Atisi",
        size=12, color=NOTE,
    )

    # Katman 1
    svg.band(28, 78, 1544, 198, "1. ALGILAMA VE SENSOR GIRDILERI", "#7c3aed", "#141022")
    svg.card(
        48, 112, 462, 146,
        "Logitech C270 Kamera",
        f"{BC.camera.width}x{BC.camera.height} @ {BC.camera.fps} FPS | FOV {BC.camera.h_fov_deg:.1f} x {BC.camera.v_fov_deg:.1f} deg",
        [
            "camera_thread.py: ayri thread, sifir kuyruk gecikmesi",
            f"Piksel -> aci donusumu (fx {BC.camera.fx:.1f}, fy {BC.camera.fy:.1f})",
            "Bayat kare korumasi (350 ms) ve anlik kare sayaci",
        ],
        "#7c3aed", tag="camera_thread.py",
    )
    svg.card(
        532, 112, 486, 146,
        "YOLOv8 Kupa Tespiti (CupDetector)",
        f"YOLOv8n | Sinif {BC.cup.target_classes} | conf >= {BC.cup.confidence_threshold:.2f}",
        [
            f"Titreme onleyici EMA kutu filtresi (alpha = {BC.cup.ema_alpha:.2f})",
            f"Kupa agzi hedefleme: kutu ustunden %{aim_r * 100:.0f} asagi",
            "8 kare gecici kayip histerezis korumasi",
        ],
        "#7c3aed", tag="yolo/cup_detector.py",
    )
    svg.card(
        1040, 112, 514, 146,
        "TF-Luna ToF LiDAR",
        f"850 nm | {BC.cup.lidar_range_min_m:.2f} - {BC.cup.lidar_range_max_m:.2f} m | 100 Hz UART",
        [
            "2-eksen kapilama: |err_pan| < 1.15 ve |err_tilt| < 1.35 deg",
            "Egik sin/cos ayristirma + arka duvar sicrama reddi",
            f"CAD v10 3B pivot-kamera-namlu trigonometrisi ({BC.cup.target_distance_min_m:.1f}-{BC.cup.target_distance_max_m:.1f} m)",
        ],
        "#2563eb", tag="basket_manager.py",
    )

    # Katman 2
    svg.band(28, 296, 1544, 254, "2. 2-ASAMALI HIYERARSIK YAPAY ZEKA VE KARAR CEKIRDEGI", "#0f766e", "#071b18")
    svg.card(
        48, 330, 480, 202,
        "1. Asama: Kupa Kilitlenme (RLTracker)",
        "15-64-64-2 Simetrik PPO | cup_tracker_policy.npz",
        [
            "Kupanin agzini ekran merkezine (err -> 0) optik kilitler",
            f"Webots Optuna #1: DB {db_p:.3f}/{db_t:.3f} deg, taper {tp_p:.2f}/{tp_t:.2f} deg",
            f"Yoldaki in-flight {inf_d:.2f} (tau 145 ms), reversal {rev_d:.2f}",
            f"Ivme {acc_p:.0f}/{acc_t:.0f} deg/s^2, maks {BC.hardware.max_step_deg:.2f} deg (45 deg/s)",
        ],
        "#0f766e", tag="rl_tracker.py",
    )
    svg.card(
        548, 330, 440, 202,
        "Kilit Kararliligi Yoneticisi",
        f"Lock Manager | {BC.cup.lock_threshold_frames} Kare Kararlilik",
        [
            "Kupa agzinin merkez sapma toleransi:",
            f"  |err_pan| < {BC.cup.lock_tolerance_pan_deg:.2f} deg ve |err_tilt| < {BC.cup.lock_tolerance_tilt_deg:.2f} deg",
            f"{BC.cup.lock_threshold_frames} araliksiz kare (%100 Lock Ratio)",
            "Kilit + gecerli 3B menzilde firlatma izni verilir",
        ],
        "#b45309", tag="basket_manager.py",
    )
    svg.card(
        1008, 330, 546, 202,
        "2. Asama: Karesel RK4 + Reziduel PPO Balistik",
        f"1.2 g Karesel Surukleme (k={BC.ballistics.drag_k:.4f} 1/m) | cup_ballistic_policy.npz",
        [
            "Girdi: [norm_dist, norm_height_offset] + 5.7 cm CAD v10 paralaks",
            f"Cikti 1: Super-elevasyon (+{BC.rl.tilt_offset_min_deg:.1f}..+{BC.rl.tilt_offset_max_deg:.1f} deg) + 0.5*bl",
            f"Cikti 2: Dinamik Volan Hizi ({BC.rl.speed_min_mps:.1f} - {BC.rl.speed_max_mps:.1f} m/s)",
            "2B kupa agzi duzlemi gecisi uzerinde egitimli reziduel duzeltme",
        ],
        "#7c3aed", tag="rl_ballistics.py / cup_env.py",
    )

    # Katman 3
    svg.band(28, 568, 1544, 230, "3. ANGAJMAN VE 4-ASAMALI ATIS DURUM MAKINESI (ENGAGEMENT FSM)", "#b45309", "#1a1408")
    svg.card(
        48, 604, 970, 166,
        "BasketEngagement: 4-Asamali Firlatma Sekansi",
        f"SPINUP_ELEVATE ({BC.ballistics.spinup_time_s:.2f} s) -> SETTLE ({BC.ballistics.settle_time_s:.2f} s) -> FIRING ({BC.ballistics.firing_pulse_s:.2f} s) -> RECOVER ({BC.ballistics.recovery_time_s:.2f} s)",
        [
            f"1. SPINUP_ELEVATE ({BC.ballistics.spinup_time_s:.2f} s): Taret super-elevasyona kalkar; volanlar hedef PWM'e cikar",
            f"2. SETTLE ({BC.ballistics.settle_time_s:.2f} s): Nisan sabitlenir; servo gecikmesi ve disli boslugu oturur",
            f"3. FIRING ({BC.ballistics.firing_pulse_s * 1000:.0f} ms): STM32 12 V solenoid darbesi (STATE_FIRING)",
            f"4. RECOVER ({BC.ballistics.recovery_time_s:.2f} s): Taret optik kilide doner (toplam {total_seq:.2f} s)",
        ],
        "#b45309", tag="engagement.py",
    )
    svg.card(
        1038, 604, 516, 166,
        "Operator Yetkilendirme ve Guvenlik",
        "Klavyeden Atis Kontrolu ve Acil E-Stop",
        [
            "[Y] / [F Webots]: Atisi Baslat (kilit %100 + menzil gecerli)",
            "[N]: Aktif Atis Sekansini Derhal Iptal Et",
            "[SPACE] / [E]: Mandalli E-Stop Freni (STATE_ESTOP)",
            "[R]: Takipciyi Sifirla (Webots'ta rastgele kupa)",
        ],
        "#64748b", tag="keymap.py",
    )

    # Katman 4
    svg.band(28, 818, 1544, 260, "4. GOMULU DENETLEYICI, EYLEME VE BAS-USTU GOSTERGESI (HUD)", "#0891b2", "#061b24")
    svg.card(
        48, 854, 460, 198,
        "STM32F401RE Denetleyici",
        "ARM Cortex-M4 @ 84 MHz | 115200 Baud UART",
        [
            f"{CMD_FRAME_LEN} bayt TX (speed_pwm dahil) / {TLM_FRAME_LEN} bayt RX",
            f"Tilt {BC.hardware.tilt_min_deg:.0f} - {BC.hardware.tilt_max_deg:.0f} deg (+45 deg super-elevasyon)",
            "TIM1_CH2N 20 kHz PWM + HardFault acil kesme",
            "250 ms atomik LiDAR zaman asimi + 300 ms PC WDG",
        ],
        "#0891b2", tag="basket_comm.py / stm32",
    )
    svg.card(
        528, 854, 470, 198,
        "Eyleyiciler, Firlatici ve Hedef Kupa",
        "MG996R Servolar + TB6612FNG FF-180 + DEF CUP",
        [
            f"Pan: {BC.hardware.pan_min_deg:.0f}-{BC.hardware.pan_max_deg:.0f} | Tilt: {BC.hardware.tilt_min_deg:.0f}-{BC.hardware.tilt_max_deg:.0f} deg (45 deg/s)",
            "Cift FF-180 Volan (dinamik PWM hizi, 150 ms soft-start)",
            f"JF-0530B 12 V darbe itici solenoid ({BC.ballistics.firing_pulse_s * 1000:.0f} ms)",
            f"DEF CUP: {BC.cup.mouth_diameter_m * 100:.1f} cm dis / {BC.cup.inner_mouth_diameter_m * 100:.1f} cm ic agiz, {BC.cup.height_m * 100:.1f} cm",
        ],
        "#dc2626", tag="webots/turret_basket.wbt",
    )
    svg.card(
        1018, 854, 536, 198,
        "BasketHUD ve Presenter Arayuzu",
        "Bas-Ustu Taktik Retikul ve Sim-to-Real",
        [
            f"Kupa agzi nisangahi (%{aim_r * 100:.0f} ofset) ve dikey hedef isareti",
            "Kilit Bari (% Lock Ratio), ToF Mesafe (cm), FPS gostergesi",
            "Model 2 Balistik Karti: Atis Acisi (+deg), Volan Devri (m/s)",
            "Webots: sifir GT, 96 ms gecikme, 30 ms ZOH, +/-0.805 deg backlash",
        ],
        "#b45309", tag="basket_hud.py / presenter.py",
    )

    # Oklar
    svg.arrow([(510, 185), (532, 185)], "#7c3aed", label="kare", label_at=(521, 170))
    svg.arrow([(775, 258), (775, 282), (288, 282), (288, 330)], "#7c3aed", label="agiz [cx,cy]", label_at=(531, 276))
    svg.arrow([(850, 258), (850, 282), (768, 282), (768, 330)], "#7c3aed", label="hata", label_at=(809, 276))
    svg.arrow([(1297, 258), (1297, 282), (1281, 282), (1281, 330)], "#2563eb", label="3B menzil", label_at=(1281, 276))
    svg.arrow([(988, 431), (1008, 431)], "#b45309", label="kilit", label_at=(998, 417))
    svg.arrow([(1281, 532), (1281, 556), (533, 556), (533, 604)], "#7c3aed", label="aci (+deg) & hiz", label_at=(907, 552))
    svg.arrow([(1038, 687), (1018, 687)], "#b45309", label="atis", label_at=(1028, 673))
    svg.arrow([(288, 532), (288, 854)], "#0f766e", label="takip adimi", label_at=(288, 794))
    svg.arrow([(533, 770), (533, 796), (380, 796), (380, 854)], "#b45309", label="atis adimi", label_at=(457, 794))
    svg.arrow([(508, 953), (528, 953)], "#dc2626", label="PWM", label_at=(518, 938))
    svg.arrow([(460, 854), (460, 814), (1050, 814), (1050, 854)], "#0891b2", label="UART telemetri", label_at=(763, 804))
    svg.arrow([(768, 532), (768, 836), (1286, 836), (1286, 854)], "#b45309", label="kilit orani (%)", label_at=(1042, 834))

    svg.text(40, 1104, "Not: Tum sayisal degerler turret_basket/config.py (CONFIG) ve cup_tracker_params.json ile ayni kaynaktan gelir.", size=10.5, color=NOTE)
    svg.save(BASKET_ASSETS / "turret_basket_architecture.svg")


def basket_flowchart() -> None:
    BC = BASKET_CONFIG
    tp = _load_json(ROOT / "turret_basket" / "rl" / "models" / "cup_tracker_params.json")
    aim_r = float(tp.get("aim_mouth_ratio", BC.cup.aim_mouth_ratio))
    total_seq = BC.ballistics.spinup_time_s + BC.ballistics.settle_time_s + BC.ballistics.firing_pulse_s + BC.ballistics.recovery_time_s

    svg = SVG(1180, 1860)
    svg.text(40, 36, "Turret Basket Challenge - Calisma Akisi", size=21, color=INK, weight="bold")
    svg.text(40, 58, "2-Asamali hiyerarsik yapay zeka ile kupa tespiti, optik kilitlenme ve 4-asamali basket sekansi", size=12, color=NOTE)

    center = 590
    width = 560
    left = center - width // 2

    def step(y, h, title, bullets, color):
        svg.card(left, y, width, h, title, None, bullets, color)

    svg.rect(370, 84, 440, 52, "#062e24", "#059669", rx=26, sw=1.6)
    svg.text(center, 116, "BASLANGIC: sistem ve 2-asamali modeller yuklenir", size=13, color="#6ee7b7", weight="bold", anchor="middle")

    step(166, 86, "1. Donanim ve model baslatma", [
        f"C270 kamera, STM32 UART ({BC.hardware.baudrate} Baud) ve TF-Luna LiDAR baslatilir",
        "YOLOv8 (yolov8n.pt), 15-D RLTracker ve Reziduel RLBallistics yuklenir",
    ], "#0ea5e9")
    step(282, 74, "2. Kare yakalama (CameraThread)", [
        f"camera_thread en guncel {BC.camera.width}x{BC.camera.height} kareyi verir; dt ve FPS olculur",
    ], "#0ea5e9")
    step(386, 84, "3. YOLOv8 Kupa Tespiti (CupDetector)", [
        f"Hedef siniflar {BC.cup.target_classes} tespiti (conf >= {BC.cup.confidence_threshold:.2f})",
        f"Kutu titremesini onleyen EMA filtresi uygulanir (alpha = {BC.cup.ema_alpha:.2f})",
    ], "#7c3aed")

    svg.diamond(center, 550, 300, 104, ["4. Kupa", "tespit edildi mi?"], "#1c142c", "#7c3aed")
    svg.arrow([(590, 252), (590, 282)], "#0ea5e9")
    svg.arrow([(590, 356), (590, 386)], "#0ea5e9")
    svg.arrow([(590, 470), (590, 498)], "#7c3aed")

    svg.card(54, 492, 310, 136, "HAYIR: Hedef Arama", None, [
        "RLTracker.on_target_lost() cagrilir",
        "STM32'ye sifir adim iletilir (0.0, 0.0)",
        "Kilit sayaci azaltilir (lock - 2)",
        "Yeni karede kupa aranir",
    ], "#b45309")
    svg.arrow([(440, 550), (364, 550)], "#b45309", label="HAYIR", label_at=(402, 536))
    svg.arrow([(209, 492), (209, 310), (310, 310)], "#b45309", dash="6 5", label="dongu", label_at=(209, 400))

    step(630, 84, "5. Kupa agzi elips koordinati hesabi", [
        f"aim_x = x1 + (w / 2) | aim_y = y1 + (h * {aim_r:.2f})",
        "Ekran merkezine gore nisan hatalari cikarilir (err_pan, err_tilt)",
    ], "#0f766e")
    step(744, 84, "6. 2-Eksenli LiDAR Kapilama + 3B Geometri", [
        f"|err_pan| < 1.15 ve |err_tilt| < 1.35 deg iken {BC.cup.lidar_range_min_m:.2f}-{BC.cup.lidar_range_max_m:.2f} m guncellenir",
        "Egik sin/cos + CAD v10 pivot-kamera-namlu 3B mesafe & kot hesabi",
    ], "#0f766e")
    step(858, 86, "7. 1. Model: Kupa kilitlenme motoru (RLTracker)", [
        "15-D Simetrik PPO 15-64-64-2 NumPy MLP (cup_tracker_policy.npz)",
        "Optuna #1: sifir asimli (overshoot 0.06 deg) d_pan/d_tilt adimlari",
    ], "#0f766e")
    svg.arrow([(590, 576), (590, 630)], "#7c3aed", label="EVET", label_at=(620, 606))
    svg.arrow([(590, 714), (590, 744)], "#0f766e")
    svg.arrow([(590, 828), (590, 858)], "#0f766e")

    svg.diamond(center, 1026, 320, 104, ["8. Kilit kriteri", "saglandi mi?"], "#251708", "#b45309")
    svg.arrow([(590, 944), (590, 974)], "#0f766e")
    svg.arrow([(430, 1026), (355, 1026)], "#b45309", label="HAYIR", label_at=(392, 1012))
    svg.card(44, 978, 310, 106, "Takibe devam (Yaklasma)", None, [
        "Kilit sayaci azaltilir (lock_counter - 1)",
        "STM32'ye takip adimi iletilir (STATE_TRACKING)",
        "Yeni karede kilit aranir",
    ], "#64748b")
    svg.arrow([(199, 978), (199, 325), (310, 325)], "#64748b", dash="6 5", label="dongu", label_at=(199, 740))

    step(1104, 84, f"9. Kilit kararliligi ve sayaci ({BC.cup.lock_threshold_frames} Kare)", [
        f"|err_pan| < {BC.cup.lock_tolerance_pan_deg:.2f} deg ve |err_tilt| < {BC.cup.lock_tolerance_tilt_deg:.2f} deg kosulu",
        f"{BC.cup.lock_threshold_frames} araliksiz kare (%100 Lock) onaylandiginda STATE_LOCKED verilir",
    ], "#b45309")
    step(1218, 86, "10. 2. Model: Karesel RK4 + Reziduel PPO Balistik", [
        f"Karesel RK4 (k={BC.ballistics.drag_k:.4f} 1/m) + Reziduel PPO (+0.5*backlash on-telafi)",
        "3B agiz ucus mesafesi icin optimal super-elevasyon ve volan PWM hesaplanir",
    ], "#7c3aed")
    svg.diamond(center, 1386, 300, 104, ["11. [Y] / [F Webots]", "atis onayi?"], "#251708", "#b45309")
    svg.arrow([(590, 1078), (590, 1104)], "#b45309", label="EVET", label_at=(620, 1092))
    svg.arrow([(590, 1188), (590, 1218)], "#7c3aed")
    svg.arrow([(590, 1304), (590, 1334)], "#b45309")
    svg.arrow([(440, 1386), (360, 1386)], "#64748b", label="HAYIR", label_at=(400, 1372))
    svg.card(48, 1338, 300, 96, "Kilitli beklemede kal", None, [
        "Atis baslatilmaz",
        "Optik kilit ve telemetri canli tutulur",
    ], "#64748b")

    step(1468, 120, "12. 4-Asamali firlatma sekansi (BasketEngagement)", [
        f"1. SPINUP_ELEVATE {BC.ballistics.spinup_time_s:.2f} s: super-elevasyona kalkis + volan devri",
        f"2. SETTLE {BC.ballistics.settle_time_s:.2f} s: mekanik oturma ve servo stabilizasyonu",
        f"3. FIRING {BC.ballistics.firing_pulse_s * 1000:.0f} ms: solenoid kenar tetiklemeli 12 V darbe",
        f"4. RECOVER {BC.ballistics.recovery_time_s:.2f} s: optik kilide donus (toplam {total_seq:.2f} s)",
    ], "#dc2626")
    svg.arrow([(590, 1438), (590, 1468)], "#b45309", label="EVET", label_at=(620, 1452))
    svg.arrow([(590, 1588), (590, 1628)], "#dc2626")

    svg.rect(330, 1628, 520, 64, "#151e2e", "#475569", rx=16, sw=1.4)
    svg.text(center, 1656, "Basket atisi tamamlandi / Yeni cevrim: 2. adima don", size=13, color=INK, weight="bold", anchor="middle")
    svg.text(center, 1676, "[SPACE] / [E] E-STOP ve [N] iptal her asamada aninda keser", size=11, color="#f87171", weight="bold", anchor="middle")
    svg.arrow([(330, 1660), (260, 1660), (260, 340), (310, 340)], "#64748b", dash="6 5", label="dongu", label_at=(260, 1530))

    svg.text(40, 1818, f"Kilit olcutu: {BC.cup.lock_threshold_frames} araliksiz kare + |err_pan| < {BC.cup.lock_tolerance_pan_deg:.2f} deg + |err_tilt| < {BC.cup.lock_tolerance_tilt_deg:.2f} deg. Atis yalnizca kilit ve 2-eksenli LiDAR onayliyken tetiklenir.", size=10.5, color=NOTE)
    svg.save(BASKET_ASSETS / "turret_basket_flowchart.svg")


def dart_architecture() -> None:
    DC = DART_CONFIG
    tp = _load_json(ROOT / "turret_dart" / "rl" / "models" / "dart_tracker_params.json")
    db_p = float(tp.get("deadband_pan_deg", 0.095))
    db_t = float(tp.get("deadband_tilt_deg", 0.090))
    tp_p = float(tp.get("taper_pan_deg", 1.35))
    tp_t = float(tp.get("taper_tilt_deg", 0.60))
    inf_d = float(tp.get("in_flight_damping", 1.08))
    rev_d = float(tp.get("reversal_damping", 0.45))
    total_seq = DC.ballistics.spinup_time_s + DC.ballistics.settle_time_s + DC.ballistics.firing_pulse_s + DC.ballistics.recovery_time_s

    svg = SVG(1600, 1120)
    svg.text(40, 34, "Turret Dart Challenge - Sistem Mimarisi", size=21, color=INK, weight="bold")
    svg.text(
        40, 57,
        "C270 + LiDAR -> Hibrit CV/YOLO + 20-Dilim -> 15-D PPO + 1.25g RK4 MLP + 2B Online ILC -> FFT Puanlama",
        size=12, color=NOTE,
    )

    # Katman 1
    svg.band(28, 78, 1544, 198, "1. ALGILAMA, 20-DILIM HEDEFLEME VE DARBE TESPITI", "#7c3aed", "#141022")
    svg.card(
        48, 112, 462, 146,
        "Logitech C270 + Pre/Post Frame",
        f"{DC.camera.width}x{DC.camera.height} @ {DC.camera.fps} FPS | FOV {DC.camera.h_fov_deg:.1f} x {DC.camera.v_fov_deg:.1f} deg",
        [
            "camera_thread.py: ayri thread, 350 ms bayat kare korumasi",
            f"Piksel -> aci (fx {DC.camera.fx:.1f}, fy {DC.camera.fy:.1f})",
            "Atis oncesi pre_frame / donuste post_frame kaydi",
        ],
        "#7c3aed", tag="camera_thread.py",
    )
    svg.card(
        532, 112, 486, 146,
        "DartDetector (Hibrit CV + YOLO & FFT)",
        f"Sinif {DC.board.target_classes} (0=person yasakli) | {DC.board.board_diameter_m * 100:.0f} cm tahta",
        [
            f"EMA alpha = {DC.board.ema_alpha:.2f} ile sabit tahta kutu kararliligi",
            "cv2.phaseCorrelate FFT alt-piksel geri donus hizalamasi (<=3 px)",
            "Parlak dart ucu fark tespiti ve 2B puan okuma",
        ],
        "#7c3aed", tag="yolo/dart_detector.py",
    )
    svg.card(
        1040, 112, 514, 146,
        "TF-Luna ToF LiDAR",
        f"850 nm | {DC.board.lidar_range_min_m:.2f} - {DC.board.lidar_range_max_m:.2f} m | 100 Hz UART",
        [
            "2-eksen kapilama: |err_pan| < 2.5 ve |err_tilt| < 2.5 deg",
            f"Nominal test kurulumu: {DC.board.nominal_distance_m:.2f} m sabit mesafe",
            "Egik sin/cos yatay mesafe ve kot farki ayristirmasi",
        ],
        "#2563eb", tag="dart_manager.py",
    )

    # Katman 2
    svg.band(28, 296, 1544, 254, "2. 20-DILIM HEDEFLEME, TAKIP VE 2B ILC BALISTIK", "#0f766e", "#071b18")
    svg.card(
        48, 330, 480, 202,
        "1. Asama: Sektor Merkezi Kilidi (RLTracker)",
        "15-64-64-2 Simetrik PPO | dart_tracker_policy.npz",
        [
            "20-dilim polar ofseti (BULL, T20, D16...) ile merkezleme",
            f"Optuna #1: DB {db_p:.3f}/{db_t:.3f} deg, taper {tp_p:.2f}/{tp_t:.2f} deg",
            f"Yoldaki in-flight {inf_d:.2f} (tau 145 ms), reversal {rev_d:.2f}",
            "1-6 hizli sektorler ve [T] konsol ozel dilim/puan girisi",
        ],
        "#0f766e", tag="rl_tracker.py / dartboard_targets.py",
    )
    svg.card(
        548, 330, 440, 202,
        "Kilit ve 2B Puanlama Yoneticisi",
        f"DartManager | {DC.board.lock_threshold_frames} Kare Kararlilik",
        [
            f"Kilitleme: |err_pan| < {DC.board.lock_tolerance_pan_deg:.2f}, |err_tilt| < {DC.board.lock_tolerance_tilt_deg:.2f} deg",
            f"Bullseye r={DC.board.bullseye_radius_m * 100:.1f} cm, 3x={DC.board.triple_ring_radius_m * 100:.1f} cm, dis={DC.board.board_radius_m * 100:.1f} cm",
            "Her atista skor (0..60) + (dx_m, dz_m) sapma olcumu",
            "Atislar arasi online 2B windage/elevation guncellemesi",
        ],
        "#b45309", tag="dart_manager.py",
    )
    svg.card(
        1008, 330, 546, 202,
        "2. Asama: Balistik MLP + 2B Online ILC",
        f"1.25 g RK4 (k={DC.ballistics.drag_k:.5f} 1/m) | %100 Bullseye",
        [
            f"Super-elevasyon ({DC.rl.tilt_offset_min_deg:.0f}..+{DC.rl.tilt_offset_max_deg:.0f} deg) + hiz ({DC.rl.speed_min_mps:.1f}-{DC.rl.speed_max_mps:.1f} m/s)",
            "5.7 cm CAD v10 dikey paralaks telafisi",
            "2B Online ILC (lr=0.65): effective_wind, pan_trim, tilt_trim",
            "Yan ruzgarda 2-3 atista hedef dilime otomatik yakinsama",
        ],
        "#7c3aed", tag="rl_ballistics.py / dart_env.py",
    )

    # Katman 3
    svg.band(28, 568, 1544, 230, "3. ANGAJMAN VE 4-ASAMALI ATIS DURUM MAKINESI (ENGAGEMENT FSM)", "#b45309", "#1a1408")
    svg.card(
        48, 604, 970, 166,
        "DartEngagement: Pre/Post Frame Senkronlu Atis Sekansi",
        f"SPINUP_ELEVATE ({DC.ballistics.spinup_time_s:.2f} s) -> SETTLE ({DC.ballistics.settle_time_s:.2f} s) -> FIRING ({DC.ballistics.firing_pulse_s:.2f} s) -> RECOVER ({DC.ballistics.recovery_time_s:.2f} s)",
        [
            f"1. SPINUP_ELEVATE ({DC.ballistics.spinup_time_s:.2f} s): pre_frame alinir, pan_trim + elevasyona kalkilir",
            f"2. SETTLE ({DC.ballistics.settle_time_s:.2f} s): nisan acisi sabitlenir; servo mekanik salinimi sonumlenir",
            f"3. FIRING ({DC.ballistics.firing_pulse_s * 1000:.0f} ms): STM32 12 V solenoid darbesi (STATE_FIRING)",
            f"4. RECOVER ({DC.ballistics.recovery_time_s:.2f} s): optik merkeze donus + post_frame FFT skor + 2B ILC (toplam {total_seq:.2f} s)",
        ],
        "#b45309", tag="engagement.py",
    )
    svg.card(
        1038, 604, 516, 166,
        "Operator Kontrolleri ve Bozucu Testi",
        "20-Dilim Secimi, Ruzgar ve Guvenlik",
        [
            "[1-6] hizli dilim | [T] ozel dilim/puan (or. T17, D16)",
            "[Y] / [F Webots] atis | [N] iptal | [SPACE]/[E] E-Stop",
            "[W] / [X] / [Z] Webots yan ruzgar (-3.0..+3.0 m/s)",
            "[R] takipci + 2B ruzgar/elevasyon trim hafizasini sifirla",
        ],
        "#64748b", tag="keymap.py",
    )

    # Katman 4
    svg.band(28, 818, 1544, 260, "4. ORTAK GOMULU DENETLEYICI, EYLEME VE DART HUD", "#0891b2", "#061b24")
    svg.card(
        48, 854, 460, 198,
        "STM32F401RE (turret_basket.bin)",
        "ARM Cortex-M4 @ 84 MHz | 115200 Baud UART",
        [
            f"turret_basket ile %100 ortak {CMD_FRAME_LEN}B TX / {TLM_FRAME_LEN}B RX protokol",
            f"Tilt {DC.hardware.tilt_min_deg:.0f} - {DC.hardware.tilt_max_deg:.0f} deg, Pan {DC.hardware.pan_min_deg:.0f} - {DC.hardware.pan_max_deg:.0f} deg",
            "TIM1_CH2N 20 kHz dinamik volan + HardFault acil kesme",
            "250 ms atomik LiDAR zaman asimi + 300 ms PC WDG",
        ],
        "#0891b2", tag="dart_comm.py / turret_basket/stm32",
    )
    svg.card(
        528, 854, 470, 198,
        "Eyleyiciler, Dart Tahtasi ve Dijital Ikiz",
        "MG996R + FF-180 + 38 cm Dartboard (1:1)",
        [
            f"Cirt uclu {DC.ballistics.projectile_mass_kg * 1000:.2f} g dart, 12 mm cap",
            f"1:1 baski sablonu (dartboard_38cm_print.pdf) & {DC.board.nominal_distance_m:.2f} m Webots",
            "Webots 3B yerel-tahta 20 alt-adim CCD yapismasi",
            "Webots yan surukleme (k_side = 0.53) + 96 ms/30 ms/1.61 deg plant",
        ],
        "#dc2626", tag="webots/turret_dart.wbt",
    )
    svg.card(
        1018, 854, 536, 198,
        "DartHUD ve Skor Arayuzu",
        "Sektor Retikulu, Ruzgar ve 2B ILC Izleme",
        [
            "Aktif hedef dilim (or. T20=60, BULL=50) ve toplam oturum skoru",
            "Canli etkin ruzgar kestirimi, pan_trim ve tilt_trim gostergesi",
            "Kilit Bari (% Lock Ratio), ToF Mesafe (cm), FPS",
            "FFT hizalama ofseti (px) ve atis sonu vurus halkasi",
        ],
        "#b45309", tag="dart_hud.py / presenter.py",
    )

    # Oklar
    svg.arrow([(510, 185), (532, 185)], "#7c3aed", label="kare", label_at=(521, 170))
    svg.arrow([(775, 258), (775, 282), (288, 282), (288, 330)], "#7c3aed", label="tahta + FFT", label_at=(531, 276))
    svg.arrow([(850, 258), (850, 282), (768, 282), (768, 330)], "#7c3aed", label="dx / dz", label_at=(809, 276))
    svg.arrow([(1297, 258), (1297, 282), (1281, 282), (1281, 330)], "#2563eb", label="egik menzil", label_at=(1281, 276))
    svg.arrow([(988, 431), (1008, 431)], "#b45309", label="kilit + trim", label_at=(998, 417))
    svg.arrow([(1281, 532), (1281, 556), (533, 556), (533, 604)], "#7c3aed", label="pan_trim, tilt & hiz", label_at=(907, 552))
    svg.arrow([(1038, 687), (1018, 687)], "#b45309", label="dilim / atis", label_at=(1028, 673))
    svg.arrow([(288, 532), (288, 854)], "#0f766e", label="takip adimi", label_at=(288, 794))
    svg.arrow([(533, 770), (533, 796), (380, 796), (380, 854)], "#b45309", label="atis adimi", label_at=(457, 794))
    svg.arrow([(508, 953), (528, 953)], "#dc2626", label="PWM", label_at=(518, 938))
    svg.arrow([(460, 854), (460, 814), (1050, 814), (1050, 854)], "#0891b2", label="UART telemetri", label_at=(763, 804))
    svg.arrow([(768, 532), (768, 836), (1286, 836), (1286, 854)], "#b45309", label="skor & 2B ILC", label_at=(1042, 834))

    svg.text(40, 1104, "Not: Tum sayisal degerler turret_dart/config.py (CONFIG) ile ayni kaynaktan gelir; ortak STM32 firmware turret_basket.bin kullanilir.", size=10.5, color=NOTE)
    svg.save(DART_ASSETS / "turret_dart_architecture.svg")


def dart_flowchart() -> None:
    DC = DART_CONFIG
    total_seq = DC.ballistics.spinup_time_s + DC.ballistics.settle_time_s + DC.ballistics.firing_pulse_s + DC.ballistics.recovery_time_s

    svg = SVG(1180, 1860)
    svg.text(40, 36, "Turret Dart Challenge - Calisma Akisi", size=21, color=INK, weight="bold")
    svg.text(40, 58, "20-dilim hedefleme, 15-D PPO merkezleme, RK4 balistik, FFT darbe tespiti ve 2B online ILC dongusu", size=12, color=NOTE)

    center = 590
    width = 560
    left = center - width // 2

    def step(y, h, title, bullets, color):
        svg.card(left, y, width, h, title, None, bullets, color)

    svg.rect(370, 84, 440, 52, "#062e24", "#059669", rx=26, sw=1.6)
    svg.text(center, 116, "BASLANGIC: sistem, 20-dilim haritasi ve modeller yuklenir", size=13, color="#6ee7b7", weight="bold", anchor="middle")

    step(166, 86, "1. Donanim ve model baslatma", [
        f"C270 kamera, STM32 ({DC.hardware.baudrate} Baud, turret_basket.bin) ve TF-Luna baslatilir",
        "DartDetector (person=0 yasakli), 15-D RLTracker ve 1.25 g RLBallistics yuklenir",
    ], "#0ea5e9")
    step(282, 74, "2. Kare yakalama ve dilim secimi", [
        f"{DC.camera.width}x{DC.camera.height} kare alinir; operator [1-6] veya [T] ile hedef dilimi secer",
    ], "#0ea5e9")
    step(386, 84, "3. Hibrit CV + YOLO Tahta Tespiti", [
        f"38 cm dart tahtasi cember/renk + sinif {DC.board.target_classes} ile bulunur",
        f"EMA filtresi (alpha = {DC.board.ema_alpha:.2f}) ile kutu titresimi bastirilir",
    ], "#7c3aed")

    svg.diamond(center, 550, 300, 104, ["4. Dart tahtasi", "tespit edildi mi?"], "#1c142c", "#7c3aed")
    svg.arrow([(590, 252), (590, 282)], "#0ea5e9")
    svg.arrow([(590, 356), (590, 386)], "#0ea5e9")
    svg.arrow([(590, 470), (590, 498)], "#7c3aed")

    svg.card(54, 492, 310, 136, "HAYIR: Arama Beklemesi", None, [
        "RLTracker.on_target_lost() cagrilir",
        "STM32'ye sifir adim iletilir (0.0, 0.0)",
        "Kilit sayaci azaltilir (lock - 2)",
        "Yeni karede dart tahtasi aranir",
    ], "#b45309")
    svg.arrow([(440, 550), (364, 550)], "#b45309", label="HAYIR", label_at=(402, 536))
    svg.arrow([(209, 492), (209, 310), (310, 310)], "#b45309", dash="6 5", label="dongu", label_at=(209, 400))

    step(630, 84, "5. 20-Dilim polar ofset -> piksel hedefi", [
        "Secilen dilim (BULL, T20, D16 vb.) r_norm ve theta_rad koordinatina cevrilir",
        "Tahta kutusu uzerinde hedef nokta (aim_x, aim_y) ve nisan hatasi hesaplanir",
    ], "#0f766e")
    step(744, 84, "6. 2-Eksenli LiDAR Kapilama + Egik Menzil", [
        f"|err_pan| < 2.5 ve |err_tilt| < 2.5 deg iken {DC.board.lidar_range_min_m:.2f}-{DC.board.lidar_range_max_m:.2f} m okunur",
        "Egik mesafe sin/cos ile yatay menzil ve kot farkina ayrilir",
    ], "#0f766e")
    step(858, 86, "7. 1. Model: Dilim merkezleme (RLTracker)", [
        "15-D Simetrik PPO 15-64-64-2 NumPy MLP (dart_tracker_policy.npz)",
        "Optuna #1 wrapper ile d_pan/d_tilt uretilir (sifir asimli kilitleme)",
    ], "#0f766e")
    svg.arrow([(590, 576), (590, 630)], "#7c3aed", label="EVET", label_at=(620, 606))
    svg.arrow([(590, 714), (590, 744)], "#0f766e")
    svg.arrow([(590, 828), (590, 858)], "#0f766e")

    svg.diamond(center, 1026, 320, 104, ["8. Kilit kriteri", "saglandi mi?"], "#251708", "#b45309")
    svg.arrow([(590, 944), (590, 974)], "#0f766e")
    svg.arrow([(430, 1026), (355, 1026)], "#b45309", label="HAYIR", label_at=(392, 1012))
    svg.card(44, 978, 310, 106, "Takibe devam", None, [
        "Kilit sayaci azaltilir",
        "STM32'ye takip adimi iletilir (STATE_TRACKING)",
        "Hedef dilime yaklasilir",
    ], "#64748b")
    svg.arrow([(199, 978), (199, 325), (310, 325)], "#64748b", dash="6 5", label="dongu", label_at=(199, 740))

    step(1104, 84, f"9. Kilit kararliligi ve sayaci ({DC.board.lock_threshold_frames} Kare)", [
        f"|err_pan| < {DC.board.lock_tolerance_pan_deg:.2f} deg ve |err_tilt| < {DC.board.lock_tolerance_tilt_deg:.2f} deg kosulu",
        f"{DC.board.lock_threshold_frames} kare saglandiginda STATE_LOCKED verilir",
    ], "#b45309")
    step(1218, 86, "10. 2. Model: Balistik MLP + 2B ILC Trim Ekleme", [
        f"1.25 g RK4 Balistik MLP (%100 Bullseye) + 5.7 cm paralaks + {DC.rl.speed_min_mps:.0f}-{DC.rl.speed_max_mps:.0f} m/s",
        "Onceki atislardan ogrenilen pan_trim ve tilt_trim nişana eklenir",
    ], "#7c3aed")
    svg.diamond(center, 1386, 300, 104, ["11. [Y] / [F Webots]", "atis onayi?"], "#251708", "#b45309")
    svg.arrow([(590, 1078), (590, 1104)], "#b45309", label="EVET", label_at=(620, 1092))
    svg.arrow([(590, 1188), (590, 1218)], "#7c3aed")
    svg.arrow([(590, 1304), (590, 1334)], "#b45309")
    svg.arrow([(440, 1386), (360, 1386)], "#64748b", label="HAYIR", label_at=(400, 1372))
    svg.card(48, 1338, 300, 96, "Kilitli beklemede kal", None, [
        "Atis baslatilmaz",
        "Dilim kilidi ve trim degerleri korunur",
    ], "#64748b")

    step(1468, 120, "12. Atis, FFT Darbe Tespiti ve 2B ILC Ogrenme", [
        f"SPINUP_ELEVATE {DC.ballistics.spinup_time_s:.2f} s (pre_frame) -> SETTLE {DC.ballistics.settle_time_s:.2f} s -> FIRING {DC.ballistics.firing_pulse_s * 1000:.0f} ms",
        f"RECOVER {DC.ballistics.recovery_time_s:.2f} s (toplam {total_seq:.2f} s): taret optik kilide geri doner ve post_frame alinir",
        "cv2.phaseCorrelate FFT alt-piksel hizalama ile gercek sapma (dx_m, dz_m) olculur",
        "update_from_impact(lr=0.65): pan_trim, tilt_trim ve ruzgar guncellenir -> 2-3. atista isabet",
    ], "#dc2626")
    svg.arrow([(590, 1438), (590, 1468)], "#b45309", label="EVET", label_at=(620, 1452))
    svg.arrow([(590, 1588), (590, 1628)], "#dc2626")

    svg.rect(330, 1628, 520, 64, "#151e2e", "#475569", rx=16, sw=1.4)
    svg.text(center, 1656, "Skor & 2B ILC guncellendi / Siradaki atis: 2. adima don", size=13, color=INK, weight="bold", anchor="middle")
    svg.text(center, 1676, "[W/X/Z] ruzgar testi | [R] trim sifirla | [SPACE] / [E] E-STOP", size=11, color="#f87171", weight="bold", anchor="middle")
    svg.arrow([(330, 1660), (260, 1660), (260, 340), (310, 340)], "#64748b", dash="6 5", label="dongu", label_at=(260, 1530))

    svg.text(40, 1818, f"Not: 38.0 cm tahta ({DC.board.nominal_distance_m:.2f} m Webots/test); 2B Online ILC yan ruzgar veya paralaks hatasini 2-3 atis icinde otomatik olarak sifirlar.", size=10.5, color=NOTE)
    svg.save(DART_ASSETS / "turret_dart_flowchart.svg")


if __name__ == "__main__":
    architecture()
    flowchart()
    hardware()
    basket_architecture()
    basket_flowchart()
    dart_architecture()
    dart_flowchart()
