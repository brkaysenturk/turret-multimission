#!/usr/bin/env python3
"""
================================================================================
MODUL: TEZ TIPI VEKTOREL SVG MIMARI, AKIS VE DONANIM DIYAGRAMI URETECİ
================================================================================
Uc gorev paketi (`turret_fcs`, `turret_basket`, `turret_dart`) icin canli
`CONFIG` ve Optuna JSON parametrelerinden tez kalitesinde Ingilizce vektorel
SVG diyagramlarini otomatik olarak yeniden uretir:
- docs/turret_fcs/assets/turret_fcs_architecture.svg
- docs/turret_fcs/assets/turret_fcs_flowchart.svg
- docs/turret_fcs/assets/turret_fcs_hardware.svg
- docs/turret_basket/assets/turret_basket_architecture.svg
- docs/turret_basket/assets/turret_basket_flowchart.svg
- docs/turret_dart/assets/turret_dart_architecture.svg
- docs/turret_dart/assets/turret_dart_flowchart.svg
================================================================================
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from turret_basket.config import CONFIG as BASKET_CONFIG  # noqa: E402
from turret_dart.config import CONFIG as DART_CONFIG  # noqa: E402
from turret_fcs.config import CONFIG  # noqa: E402
from turret_fcs.protocol import CMD_FRAME_LEN, TLM_FRAME_LEN  # noqa: E402

ASSETS = ROOT / "docs" / "turret_fcs" / "assets"
BASKET_ASSETS = ROOT / "docs" / "turret_basket" / "assets"
DART_ASSETS = ROOT / "docs" / "turret_dart" / "assets"
FONT = "Arial, Helvetica, Segoe UI, sans-serif"


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


INK = "#0F172A"
MUTED = "#334155"
NOTE = "#64748B"
BG = "#FFFFFF"

LIGHT_BAND_FILLS = {
    "#7c3aed": "#F5F3FF",  # Soft indigo/violet (Perception / RL)
    "#2563eb": "#EFF6FF",  # Soft navy/blue (Comms / Host)
    "#1d4ed8": "#EFF6FF",
    "#0ea5e9": "#F0F9FF",  # Soft sky (Capture / Init)
    "#0e7490": "#ECFEFF",  # Soft cyan (Embedded STM32)
    "#0891b2": "#ECFEFF",
    "#0f766e": "#F0FDFA",  # Soft teal (FCS Core / Estimation)
    "#15803d": "#F0FDF4",  # Soft emerald (Actuation)
    "#b45309": "#FFFBEB",  # Soft amber (Control / Lock / Engagement)
    "#ea580c": "#FFF7ED",  # Soft orange (Power)
    "#c2410c": "#FFF7ED",
    "#dc2626": "#FEF2F2",  # Soft crimson (Firing / Safety)
    "#64748b": "#F8FAFC",  # Soft slate (Loop / Mode select)
}

DEEP_ACCENTS = {
    "#7c3aed": "#5B21B6",
    "#8b5cf6": "#5B21B6",
    "#2563eb": "#1B4F72",
    "#1d4ed8": "#1B4F72",
    "#3b82f6": "#1B4F72",
    "#0ea5e9": "#0369A1",
    "#0e7490": "#0E7490",
    "#0891b2": "#0E7490",
    "#06b6d4": "#0E7490",
    "#0f766e": "#0F766E",
    "#10b981": "#0F766E",
    "#15803d": "#15803D",
    "#16a34a": "#15803D",
    "#b45309": "#B45309",
    "#f59e0b": "#B45309",
    "#ea580c": "#C2410C",
    "#c2410c": "#C2410C",
    "#f97316": "#C2410C",
    "#dc2626": "#B91C1C",
    "#ef4444": "#B91C1C",
    "#64748b": "#475569",
}

BORDER_ACCENTS = {
    "#7c3aed": "#A78BFA",
    "#2563eb": "#93C5FD",
    "#1d4ed8": "#93C5FD",
    "#0ea5e9": "#7DD3FC",
    "#0e7490": "#67E8F9",
    "#0891b2": "#67E8F9",
    "#0f766e": "#5EEAD4",
    "#15803d": "#86EFAC",
    "#b45309": "#FCD34D",
    "#ea580c": "#FDBA74",
    "#c2410c": "#FDBA74",
    "#dc2626": "#FCA5A5",
    "#64748b": "#CBD5E1",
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

    def rect(self, x, y, w, h, fill, stroke="none", rx=10, sw=1.2, dash=None, opacity=1.0):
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

    def arrow(self, points, color, width=1.8, label=None, label_at=None, dash=None, curve=False):
        draw_color = DEEP_ACCENTS.get(color, color)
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
        width = max(48, len(label) * 6.8 + 16)
        border_color = DEEP_ACCENTS.get(color, color)
        self.rect(x - width / 2, y - 10, width, 20, "#FFFFFF", border_color, rx=5, sw=1.1)
        self.text(x, y + 3.6, label, size=9.5, color=border_color, weight="bold", anchor="middle")

    def card(self, x, y, w, h, title, subtitle, bullets, accent, fill=None, tag=None):
        card_fill = fill if fill is not None else "#FFFFFF"
        border_color = BORDER_ACCENTS.get(accent, "#CBD5E1")
        accent_bar = DEEP_ACCENTS.get(accent, accent)
        self.rect(x, y, w, h, card_fill, border_color, rx=10, sw=1.3)
        self.rect(x, y, 5, h, accent_bar, "none", rx=2.5, sw=0)
        self.text(x + 16, y + 26, title, size=14, color=INK, weight="bold")
        if subtitle:
            self.text(x + 16, y + 46, subtitle, size=10.5, color=accent_bar, weight="bold")
        start = y + 67 if subtitle else y + 51
        for index, bullet in enumerate(bullets):
            self.text(x + 16, start + index * 17, f"- {bullet}", size=11, color=MUTED)
        if tag:
            self.text(x + w - 14, y + h - 10, tag, size=9, color=NOTE, anchor="end")

    def band(self, x, y, w, h, title, color, fill=None):
        band_fill = fill if fill is not None else LIGHT_BAND_FILLS.get(color, "#F8FAFC")
        border_color = BORDER_ACCENTS.get(color, "#CBD5E1")
        title_color = DEEP_ACCENTS.get(color, color)
        self.rect(x, y, w, h, band_fill, border_color, rx=14, sw=1.2, dash="6 4")
        self.text(x + 18, y + 26, title, size=13, color=title_color, weight="bold")

    def diamond(self, cx, cy, w, h, lines, fill, stroke):
        border_color = DEEP_ACCENTS.get(stroke, stroke)
        light_fill = LIGHT_BAND_FILLS.get(stroke, fill)
        points = f"{cx},{cy - h / 2} {cx + w / 2},{cy} {cx},{cy + h / 2} {cx - w / 2},{cy}"
        self.add(f'<polygon points="{points}" fill="{light_fill}" stroke="{border_color}" stroke-width="1.6"/>')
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
            f'<svg xmlns="http://www.w3.org/2000/svg" style="background: {self.background}; background-color: {self.background}; color-scheme: light;" width="{self.width}" height="{self.height}" '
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
    svg.text(40, 34, "Turret FCS - System Architecture", size=21, color=INK, weight="bold")
    svg.text(
        40, 57,
        "Camera + LiDAR -> Detection -> Estimation / Ballistics -> P(+VFF) or 15-D PPO -> STM32 -> Servos / Launcher",
        size=12, color=NOTE,
    )

    # Layer 1
    svg.band(28, 78, 1544, 198, "1. PERCEPTION AND SENSOR FUSION", "#7c3aed")
    svg.card(
        48, 112, 462, 146,
        "Logitech C270 Camera",
        f"1280x720 @ 30 FPS | FOV {C.optics.h_fov_deg:.1f} x {C.optics.v_fov_deg:.1f} deg",
        [
            "camera_thread.py: dedicated thread, latest frame",
            "Stale-frame guard (350 ms) and frame ID tracking",
            f"Pixel -> angle projection (fx {C.optics.compute_fx():.1f}, fy {C.optics.compute_fy():.1f})",
        ],
        "#7c3aed", tag="camera_thread.py",
    )
    svg.card(
        532, 112, 486, 146,
        "YOLOv8n + ByteTrack",
        "Custom best.pt weights only (COCO fallback disabled)",
        [
            f"Search threshold conf >= {C.selector.min_conf:.2f}",
            f"Locked tracking conf >= {C.selector.track_min_conf:.2f} (5-frame hysteresis)",
            f"Bounding box + track ID + {C.selector.spatial_gate_px:.0f} px spatial gate",
        ],
        "#7c3aed", tag="target_selector.py",
    )
    svg.card(
        1040, 112, 514, 146,
        "TF-Luna ToF LiDAR",
        f"850 nm | {C.lidar.min_distance_m:.1f} - {C.lidar.max_distance_m:.1f} m | 100 Hz UART",
        [
            "STM32 USART1 atomic double-buffer (200 ms timeout)",
            "3.3 cm vertical parallax + 60% core + wall rejection",
            f"Jump ({C.lidar.jump_threshold_m:.2f} m) and {C.lidar.stability_window}-frame stability gate",
        ],
        "#2563eb", tag="fcs_manager.py",
    )

    # Layer 2
    svg.band(28, 296, 1544, 254, "2. FCS CORE - DECISION, ESTIMATION AND BALLISTICS", "#0f766e")
    svg.card(
        48, 330, 310, 104,
        "Target Selector",
        "TargetSelector",
        [
            "Area / aspect-ratio / confidence filters",
            f"ByteTrack ID & {C.selector.max_lost_frames}-frame coast tolerance",
        ],
        "#0f766e", tag="target_selector.py",
    )
    svg.card(
        48, 448, 310, 84,
        "Patrol Generator",
        "PatrolGenerator + 100 Hz STM32",
        [
            f"{C.patrol.wait_delay_sec:.1f} s hold, vector return-to-center",
            f"{C.patrol.scan_period_sec:.0f} s C1 smoothstep figure-8 scan",
        ],
        "#0f766e", tag="patrol_generator.py",
    )
    svg.card(
        382, 330, 388, 202,
        "CV Kalman + Ego Compensation",
        "[x, y, vx, vy] | Joseph form",
        [
            f"Q/R: sigma_a {C.kalman.sigma_a:.1f} px/s^2, r_var {C.kalman.r_var:.1f} px^2",
            f"1st-order actuator observer (tau {C.control.ego_tau_s * 1000:.0f} ms)",
            f"{C.kalman.outlier_jump_px:.0f} px / 99.9% Chi-sq + candidate replay",
            f"{C.kalman.velocity_deadband_low_px_s:.0f}-{C.kalman.velocity_deadband_high_px_s:.0f} px/s output velocity deadband",
        ],
        "#0f766e", tag="kalman_filter.py",
    )
    svg.card(
        794, 330, 354, 202,
        "Ballistics & Lead",
        "Quadratic RK4 + gravity compensation",
        [
            f"t_flight: RK4 + {C.control.lead_time_offset_s:.3f} s (max {C.control.lead_time_max_s:.2f} s)",
            f"1.2 g quadratic drag (k={C.ballistics.drag_k:.4f} 1/m)",
            f"CAD v10 {C.ballistics.camera_to_muzzle_z_m * 100:.1f} cm muzzle parallax",
            "Slew feedforward (delta_slew)",
        ],
        "#0f766e", tag="ballistics.py / fcs_manager.py",
    )
    svg.card(
        1172, 330, 382, 202,
        "Lock Manager",
        "LockManager",
        [
            f"{C.lock.lock_threshold_frames} frames / {C.lock.lock_threshold_frames * C.rl.nominal_dt_s:.2f} s stability",
            f"Dynamic gate {C.lock.gate_slow_deg:.2f} - {C.lock.gate_fast_deg:.2f} deg",
            f"+{C.lock.lock_exit_margin_deg:.2f} deg exit hysteresis",
            "2D Gaussian hit probability (ncx2, min 25%)",
        ],
        "#b45309", tag="lock_manager.py",
    )

    # Layer 3
    svg.band(28, 568, 1544, 230, "3. CONTROL LAYER - TWO INDEPENDENT MODES", "#b45309")
    vff_bullet = (
        f"Kalman VFF (#62): gain {C.control.vff_gain:.2f}, DB {C.control.vff_deadband_low_deg_s:.2f}-{C.control.vff_deadband_high_deg_s:.2f} deg/s"
        if C.control.vff_enabled
        else "Kalman VFF disabled ([F] toggle in P mode)"
    )
    svg.card(
        48, 604, 470, 166,
        "P Controller + Kalman VFF",
        "Type-1 P, single EMA, asymmetric braking + in-flight damping",
        [
            f"Kp {C.control.kp_pan:.4f}/{C.control.kp_tilt:.4f} | DB {C.control.deadband_pan_deg:.2f}/{C.control.deadband_tilt_deg:.2f} deg",
            vff_bullet,
            f"Accel {C.control.cmd_accel_pan_deg_s2:.0f}/{C.control.cmd_accel_tilt_deg_s2:.0f} deg/s^2 | Step {C.actuator.max_step_pan_deg:.2f}/{C.actuator.max_step_tilt_deg:.2f} deg",
        ],
        "#b45309", tag="p_controller.py / velocity_ff.py",
    )
    svg.card(
        542, 604, 322, 166,
        "Operator Mode Selection",
        "[M] P/RL | [F] P-VFF toggle",
        [
            "P (+VFF): precision, low jitter",
            "RL: agile tracking (15-D PPO)",
            "[F]: bumpless Kalman FF toggle in P mode",
        ],
        "#64748b", tag="keymap.py",
    )
    svg.card(
        890, 604, 664, 166,
        "RL Controller - Agile Tracking",
        "Pure PPO | 15-64-64-2 NumPy MLP (Symmetric)",
        [
            "15-D obs: err(2), d_err(2), dist(1), action(t-1..4), gear_dir(2)",
            f"Wrapper (#5): DB {C.rl.deadband_pan_deg:.2f}/{C.rl.deadband_tilt_deg:.2f}, taper {C.rl.taper_pan_deg:.2f}/{C.rl.taper_tilt_deg:.2f} deg",
            f"Reversal damping {C.rl.reversal_damping:.2f} (3f), in-flight {C.rl.in_flight_damping:.2f}, no P blend",
        ],
        "#7c3aed", tag="rl_controller.py",
    )

    # Layer 4
    svg.band(28, 818, 1544, 260, "4. EMBEDDED CONTROLLER, ACTUATION AND OPERATOR INTERFACE", "#0e7490")
    svg.card(
        48, 854, 448, 198,
        "STM32F401RE",
        "ARM Cortex-M4 @ 84 MHz | 115200 Baud",
        [
            f"{CMD_FRAME_LEN}-byte TX / {TLM_FRAME_LEN}-byte RX binary protocol",
            "100 Hz telemetry + patrol micro-interpolator",
            "300 ms heartbeat + 800 ms IWDG + HardFault cutoff",
            "60 deg/s firmware ceiling (PC: 45 / 22.5 deg/s)",
        ],
        "#0e7490", tag="stm32",
    )
    svg.card(
        516, 854, 476, 198,
        "Actuators & Launcher",
        "2-axis gimbal + TB6612FNG dual flywheel + solenoid",
        [
            f"Pan {C.mount.pan_limit_min:.0f}/+{C.mount.pan_limit_max:.0f} deg | Tilt {C.mount.tilt_limit_min:.0f}/+{C.mount.tilt_limit_max:.0f} deg",
            "MG996R servos (50 Hz PWM, 1.61 deg backlash)",
            "Dual FF-180 flywheels: PB0 TIM1_CH2N 20 kHz + 150 ms soft-start",
            f"{C.ballistics.firing_pulse_s * 1000:.0f} ms solenoid pulse + 150 ms reload",
        ],
        "#dc2626", tag="servo_driver.c / flywheel_solenoid.c",
    )
    svg.card(
        1012, 854, 542, 198,
        "HUD, Telemetry & Logging",
        "MIL-STD Tactical Interface",
        [
            "Reticle, lock bar, LEAD vector, hit probability",
            "P (+VFF) / RL mode banner, [F] Kalman FF toggle & event log",
            "35-column CSV (schema 2.1) + meta.json + _events.csv",
            "Webots digital twin: 96 ms delay, 30 ms ZOH lag, backlash",
        ],
        "#b45309", tag="fcs_hud.py / telemetry.py",
    )

    # Arrows
    svg.arrow([(510, 185), (532, 185)], "#7c3aed", label="frame", label_at=(521, 170))
    svg.arrow([(775, 258), (775, 282), (203, 282), (203, 330)], "#7c3aed", label="bbox + ID", label_at=(470, 276))
    svg.arrow([(1297, 258), (1297, 282), (576, 282), (576, 330)], "#2563eb", label="range", label_at=(920, 276))
    svg.arrow([(358, 382), (382, 382)], "#0f766e")
    svg.arrow([(770, 430), (794, 430)], "#0f766e", label="state", label_at=(782, 414))

    svg.arrow([(1148, 430), (1172, 430)], "#0f766e", label="error", label_at=(1160, 414))
    svg.arrow([(970, 532), (970, 556), (283, 556), (283, 604)], "#b45309", label="angle + lead", label_at=(620, 550))
    svg.arrow([(1060, 532), (1060, 556), (1112, 556), (1112, 604)], "#7c3aed", label="15-D obs", label_at=(1140, 574))
    svg.arrow([(542, 687), (518, 687)], "#b45309", label="P", label_at=(530, 673))
    svg.arrow([(864, 687), (890, 687)], "#7c3aed", label="RL", label_at=(877, 673))
    svg.arrow([(283, 770), (283, 854)], "#b45309", label="step (P)", label_at=(283, 812))
    svg.arrow([(1112, 770), (1112, 790), (360, 790), (360, 854)], "#7c3aed", label="step (RL)", label_at=(640, 780))
    svg.arrow([(496, 953), (516, 953)], "#dc2626", label="PWM", label_at=(506, 938))
    svg.arrow([(448, 854), (448, 814), (1100, 814), (1100, 854)], "#0e7490", label="UART telemetry", label_at=(774, 804))
    svg.arrow([(1352, 532), (1352, 836), (1284, 836), (1284, 854)], "#b45309", label="lock + p_hit", label_at=(1318, 826))

    svg.text(40, 1104, "Note: All numerical parameters are sourced directly from turret_fcs/config.py (CONFIG).", size=10.5, color=NOTE)
    svg.save(ASSETS / "turret_fcs_architecture.svg")


def flowchart() -> None:
    C = CONFIG
    svg = SVG(1180, 1860)
    svg.text(40, 36, "Turret FCS - Algorithmic Flowchart", size=21, color=INK, weight="bold")
    svg.text(40, 58, "Closed-loop detection, tracking, target lock, and engagement sequence executed per camera frame", size=12, color=NOTE)

    center = 590
    width = 560
    left = center - width // 2

    def step(y, h, title, bullets, color):
        svg.card(left, y, width, h, title, None, bullets, color)

    # Start
    svg.rect(390, 84, 400, 52, "#ECFDF5", "#15803D", rx=26, sw=1.6)
    svg.text(center, 116, "START: Initialize system and models", size=13, color="#065F46", weight="bold", anchor="middle")

    step(166, 86, "1. Hardware and model initialization", [
        "Initialize camera, STM32, LiDAR, and custom weights/best.pt",
        "Open telemetry session (schema 2.1) and HUD event logger",
    ], "#0ea5e9")
    step(282, 74, "2. Frame acquisition", [
        "camera_thread yields latest frame; stale frames (350 ms) rejected",
    ], "#0ea5e9")
    step(386, 84, "3. YOLOv8n (best.pt) + ByteTrack", [
        "Generate bounding boxes and IDs via custom best.pt only (no COCO)",
        f"Apply search ({C.selector.min_conf:.2f}) / locked tracking ({C.selector.track_min_conf:.2f}) thresholds",
    ], "#7c3aed")

    svg.diamond(center, 540, 300, 104, ["4. Valid target", "detected?"], "#F5F3FF", "#7c3aed")
    svg.arrow([(590, 252), (590, 282)], "#0ea5e9")
    svg.arrow([(590, 356), (590, 386)], "#0ea5e9")
    svg.arrow([(590, 470), (590, 488)], "#7c3aed")

    # No target -> patrol
    svg.card(54, 492, 310, 150, "NO: Autonomous Patrol", None, [
        f"{C.patrol.wait_delay_sec:.1f} s hold + vector return",
        f"{C.patrol.scan_period_sec:.0f} s C1 smoothstep figure-8",
        "STM32 100 Hz micro-interpolator",
        "Search again on next frame",
    ], "#b45309", tag="patrol_generator.py")
    svg.arrow([(440, 540), (364, 540)], "#b45309", label="NO", label_at=(402, 526))
    svg.arrow([(250, 492), (250, 310), (310, 310)], "#b45309", dash="6 5", label="loop", label_at=(250, 410))

    # Target found -> selection & estimation
    step(620, 78, "5. Target selection and identity gate", [
        f"Closest reliable candidate; {C.selector.spatial_gate_px:.0f} px spatial gate & IoU handoff",
    ], "#0f766e")
    step(724, 92, "6. Kalman filter + range gating", [
        "CV Kalman: ego-compensation + 100 px/Chi-sq + candidate replay",
        "LiDAR: 3.3 cm beam + wall rejection + 50 cm jump + 3-frame gate",
    ], "#0f766e")
    step(842, 86, "7. Lead and ballistics", [
        "Quadratic RK4 (1.2 g) + 5.7 cm CAD v10 vertical parallax offset",
        "Aim point = measured center + velocity * lead_time",
    ], "#0f766e")
    step(954, 86, "8. Controller execution + logging", [
        "[P+VFF] ([F] toggle) or [RL] 15-D Symmetric PPO",
        "Asymmetric braking + accel limit + Kalman VFF",
    ], "#b45309")
    svg.arrow([(590, 566), (590, 620)], "#7c3aed", label="YES", label_at=(620, 596))
    svg.arrow([(590, 698), (590, 724)], "#0f766e")
    svg.arrow([(590, 816), (590, 842)], "#0f766e")
    svg.arrow([(590, 928), (590, 954)], "#0f766e")

    svg.diamond(center, 1100, 320, 112, ["9. Target lock", "confirmed?"], "#FFFBEB", "#b45309")
    svg.arrow([(590, 1040), (590, 1044)], "#b45309")
    svg.arrow([(430, 1100), (355, 1100)], "#b45309", label="NO", label_at=(392, 1086))
    svg.card(44, 1052, 300, 112, "Continue tracking", None, [
        "Decrement lock counter",
        "Retry on next camera frame",
    ], "#64748b")
    svg.arrow([(194, 1052), (194, 325), (310, 325)], "#64748b", dash="6 5", label="loop", label_at=(194, 780))

    step(1214, 80, "10. Target locked - firing clearance", [
        "HUD: LEAD vector, lock bar, 2D Gaussian hit probability",
        "Operator authorizes fire via [Y]; [N] aborts",
    ], "#b45309")
    svg.diamond(center, 1390, 300, 104, ["11. Fire auth", "via [Y]?"], "#FFFBEB", "#b45309")
    svg.arrow([(590, 1156), (590, 1214)], "#b45309", label="YES", label_at=(620, 1188))
    svg.arrow([(590, 1294), (590, 1338)], "#b45309")
    svg.arrow([(440, 1390), (360, 1390)], "#64748b", label="NO", label_at=(400, 1376))
    svg.card(48, 1342, 300, 96, "Hold in standby", None, [
        "Firing not triggered",
        "Lock & telemetry remain active",
    ], "#64748b")

    step(1476, 116, "12. Staged engagement sequence", [
        f"SPINUP {C.flywheel.spinup_time_s:.2f} s + SLEW (abort on target loss)",
        f"SETTLE {C.ballistics.settle_time_s:.2f} s -> FIRING {C.ballistics.firing_pulse_s * 1000:.0f} ms -> RECOVER {C.ballistics.recovery_time_s:.2f} s",
        f"EVAL {C.ballistics.eval_display_time_s:.2f} s; {C.lock.post_fire_grace_duration_frames}-frame post-fire lock grace",
    ], "#dc2626")
    svg.arrow([(590, 1442), (590, 1476)], "#b45309", label="YES", label_at=(620, 1460))
    svg.arrow([(590, 1592), (590, 1632)], "#dc2626")

    svg.rect(330, 1632, 520, 64, "#F8FAFC", "#475569", rx=14, sw=1.4)
    svg.text(center, 1660, "Next frame / new target: return to Step 2", size=13, color=INK, weight="bold", anchor="middle")
    svg.text(center, 1680, "E-STOP and pre-fire target-loss abort take highest priority", size=11, color="#B91C1C", weight="bold", anchor="middle")
    svg.arrow([(330, 1664), (280, 1664), (280, 340), (310, 340)], "#64748b", dash="6 5", label="loop", label_at=(280, 1550))

    svg.text(40, 1818, f"Lock criteria: {C.lock.lock_threshold_frames}-frame stability + dynamic gate ({C.lock.gate_slow_deg:.2f}-{C.lock.gate_fast_deg:.2f} deg) + hysteresis. Firing is gated on confirmed lock and valid range.", size=10.5, color=NOTE)
    svg.save(ASSETS / "turret_fcs_flowchart.svg")


def hardware() -> None:
    C = CONFIG
    svg = SVG(1460, 900)
    svg.text(40, 38, "Turret FCS - Power, Communication and Actuation Architecture", size=21, color=INK, weight="bold")
    svg.text(40, 60, "12 V main bus, 6 V motor rail, isolated solenoid driver, and STM32 peripherals", size=12, color=NOTE)

    # Power Layer
    svg.band(28, 84, 660, 264, "POWER DISTRIBUTION", "#c2410c")
    svg.card(48, 128, 236, 88, "12 V DC Adapter", "Main power input", ["KLD022 / 12 V main rail"], "#c2410c")
    svg.card(320, 128, 300, 88, "XL4015 DC-DC", "12 V -> 6 V buck", ["1000 uF low-ESR filter cap"], "#ea580c")
    svg.card(48, 236, 572, 96, "6 V Motor Rail", "Servos and flywheel motors", [
        "Pan / tilt servos + TB6612FNG dual FF-180 flywheels",
        "Common ground bonded at star ground point",
    ], "#ea580c")
    svg.card(710, 84, 340, 252, "Solenoid Driver", "12 V pulsed branch", [
        "IRLZ44N logic-level N-MOSFET",
        "1N4007 flyback diode",
        "Optocoupler trigger isolation",
        f"{C.ballistics.firing_pulse_s * 1000:.0f} ms pulse + 150 ms reload",
    ], "#dc2626", tag="flywheel_solenoid.c")
    svg.card(1080, 84, 332, 252, "Safety & Grounding", "Hardware & fault protection", [
        "All modules share common GND",
        "TIM1->CCER & PB0/PB1 pull-down 0 V",
        "HardFault/BusFault/UsageFault cutoff",
        "Separate fuses on 12 V and 6 V rails",
    ], "#0f766e")

    # Communication / Compute Layer
    svg.band(28, 360, 1384, 192, "COMMUNICATION AND COMPUTING", "#1d4ed8")
    svg.card(48, 404, 350, 122, "PC / Host", "Python 3.10-3.12", [
        "YOLOv8n + ByteTrack (best.pt)",
        "Kalman, Quadratic RK4, P(+VFF) / RL",
        "MIL-STD HUD and telemetry schema 2.1",
    ], "#1d4ed8")
    svg.card(430, 404, 360, 122, "STM32F401RE", "ARM Cortex-M4 @ 84 MHz", [
        "115200 Baud (8B TX / 10B RX) + ring lock",
        "100 Hz telemetry + patrol micro-interpolator",
        "300 ms heartbeat / 800 ms IWDG / Fault ISR",
    ], "#1d4ed8")
    svg.card(822, 404, 350, 122, "TF-Luna LiDAR", "USART1 | 100 Hz", [
        "0.2 - 8.0 m ToF range measurement",
        "Atomic double-buffer + 200 ms timeout",
        "3.3 cm parallax & wall rejection input",
    ], "#0891b2")
    svg.card(1204, 404, 190, 122, "Camera", "USB UVC video", [
        "C270 1280x720",
        "30 FPS MJPG",
    ], "#7c3aed")

    # Actuation Layer
    svg.band(28, 584, 1384, 246, "ACTUATION AND OPERATOR INTERFACE", "#15803d")
    svg.card(48, 630, 330, 174, "Pan / Tilt Servos", "MG996R", [
        "50 Hz PWM (TIM3 CH1 / CH2)",
        f"Pan {C.mount.pan_limit_min:.0f}/+{C.mount.pan_limit_max:.0f} deg, Tilt {C.mount.tilt_limit_min:.0f}/+{C.mount.tilt_limit_max:.0f} deg (+45 Basket)",
        "PC 45/22.5 deg/s (STM32 60 deg/s max)",
        "0.1 deg resolution + patrol micro-interp.",
    ], "#15803d")
    svg.card(408, 630, 330, 174, "Dual Flywheel", "FF-180 x 2 + TB6612FNG", [
        "23,500 RPM nominal firing speed",
        "PB0 TIM1_CH2N 20 kHz PWM",
        "150 ms inrush-protected soft-start",
        "Controlled spin-down post-shot",
    ], "#15803d")
    svg.card(768, 630, 300, 174, "Solenoid", "JF-0530B", [
        "12 V pulsed dart pusher",
        f"{C.ballistics.firing_pulse_s * 1000:.0f} ms energize pulse",
        "150 ms mechanical reload",
        "Double-trigger interlock",
    ], "#15803d")
    svg.card(1098, 630, 296, 174, "Operator Interface", "HUD + keyboard", [
        "Reticle, lock bar, LEAD, p_hit",
        "[M] P/RL, [F] P-VFF, [P] patrol",
        "[Y] fire, [N] abort, [Space] E-stop",
        "35-col CSV + meta.json + _events.csv",
    ], "#b45309")

    # Arrows: Power
    svg.arrow([(284, 172), (320, 172)], "#c2410c", label="12 V", label_at=(302, 158))
    svg.arrow([(470, 216), (470, 236)], "#ea580c", label="6 V", label_at=(486, 226))
    svg.arrow([(284, 140), (710, 140)], "#c2410c", label="12 V", label_at=(497, 126))
    svg.arrow([(213, 332), (213, 630)], "#ea580c", label="6 V servo", label_at=(213, 365))
    svg.arrow([(573, 332), (573, 630)], "#ea580c", label="6 V flywheel", label_at=(573, 365))

    # Arrows: Comms
    svg.arrow([(398, 465), (430, 465)], "#1d4ed8", label="USB UART", label_at=(414, 450))
    svg.arrow([(822, 465), (790, 465)], "#0891b2", label="USART1", label_at=(806, 450))
    svg.arrow([(1204, 465), (1190, 465), (1190, 385), (223, 385), (223, 404)], "#7c3aed", dash="6 5", label="USB video", label_at=(707, 372))

    # Arrows: Actuation & UI
    svg.arrow([(490, 526), (490, 580), (250, 580), (250, 630)], "#1d4ed8", label="50 Hz PWM", label_at=(370, 568))
    svg.arrow([(610, 526), (610, 630)], "#15803d", label="20 kHz PWM", label_at=(610, 580))
    svg.arrow([(730, 404), (730, 210), (710, 210)], "#dc2626", label="trigger", label_at=(745, 307))
    svg.arrow([(880, 336), (880, 630)], "#dc2626", label="12 V pulse", label_at=(880, 580))
    svg.arrow([(1246, 630), (1246, 545), (350, 545), (350, 526)], "#b45309", dash="6 5", label="HUD / Key", label_at=(798, 532))

    svg.text(40, 872, "Note: Signal lines are routed separately from high-current power buses; solenoid and flywheel return currents meet at a single star ground.", size=10.5, color=NOTE)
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
    svg.text(40, 34, "Turret Basket Challenge - System Architecture", size=21, color=INK, weight="bold")
    svg.text(
        40, 57,
        "Camera + LiDAR -> Cup Rim Detection -> 2-Stage Hierarchical RL (15-D PPO + Residual RK4) -> STM32 -> Curved Basket Launch",
        size=12, color=NOTE,
    )

    # Layer 1
    svg.band(28, 78, 1544, 198, "1. PERCEPTION AND SENSOR INPUTS", "#7c3aed")
    svg.card(
        48, 112, 462, 146,
        "Logitech C270 Camera",
        f"{BC.camera.width}x{BC.camera.height} @ {BC.camera.fps} FPS | FOV {BC.camera.h_fov_deg:.1f} x {BC.camera.v_fov_deg:.1f} deg",
        [
            "camera_thread.py: dedicated thread, zero queue latency",
            f"Pixel -> angle transform (fx {BC.camera.fx:.1f}, fy {BC.camera.fy:.1f})",
            "Stale-frame guard (350 ms) and live frame counter",
        ],
        "#7c3aed", tag="camera_thread.py",
    )
    svg.card(
        532, 112, 486, 146,
        "YOLOv8 Cup Detection (CupDetector)",
        f"YOLOv8n | Classes {BC.cup.target_classes} | conf >= {BC.cup.confidence_threshold:.2f}",
        [
            f"Anti-jitter EMA bbox filter (alpha = {BC.cup.ema_alpha:.2f})",
            f"Cup rim targeting: {aim_r * 100:.0f}% down from top edge",
            "8-frame transient loss hysteresis protection",
        ],
        "#7c3aed", tag="yolo/cup_detector.py",
    )
    svg.card(
        1040, 112, 514, 146,
        "TF-Luna ToF LiDAR",
        f"850 nm | {BC.cup.lidar_range_min_m:.2f} - {BC.cup.lidar_range_max_m:.2f} m | 100 Hz UART",
        [
            "2-axis gating: |err_pan| < 1.15 and |err_tilt| < 1.35 deg",
            "Slant sin/cos projection + back-wall jump rejection",
            f"CAD v10 3D pivot-camera-muzzle trig ({BC.cup.target_distance_min_m:.1f}-{BC.cup.target_distance_max_m:.1f} m)",
        ],
        "#2563eb", tag="basket_manager.py",
    )

    # Layer 2
    svg.band(28, 296, 1544, 254, "2. 2-STAGE HIERARCHICAL AI AND DECISION CORE", "#0f766e")
    svg.card(
        48, 330, 480, 202,
        "Stage 1: Cup Lock-On (RLTracker)",
        "15-64-64-2 Symmetric PPO | cup_tracker_policy.npz",
        [
            "Aligns cup mouth to optical boresight (err -> 0)",
            f"Webots Optuna #158: DB {db_p:.3f}/{db_t:.3f} deg, taper {tp_p:.2f}/{tp_t:.2f} deg",
            f"In-flight damping {inf_d:.2f} (tau 145 ms), reversal {rev_d:.2f}",
            f"Accel {acc_p:.0f}/{acc_t:.0f} deg/s^2, max {BC.hardware.max_step_deg:.2f} deg (45 deg/s)",
        ],
        "#0f766e", tag="rl_tracker.py",
    )
    svg.card(
        548, 330, 440, 202,
        "Lock Stability Manager",
        f"Lock Manager | {BC.cup.lock_threshold_frames}-Frame Stability",
        [
            "Cup rim centering tolerance:",
            f"  |err_pan| < {BC.cup.lock_tolerance_pan_deg:.2f} deg and |err_tilt| < {BC.cup.lock_tolerance_tilt_deg:.2f} deg",
            f"{BC.cup.lock_threshold_frames} consecutive frames (100% Lock Ratio)",
            "Firing cleared when locked with valid 3D range",
        ],
        "#b45309", tag="basket_manager.py",
    )
    svg.card(
        1008, 330, 546, 202,
        "Stage 2: Quadratic RK4 + Residual PPO Ballistics",
        f"1.2 g Quadratic Drag (k={BC.ballistics.drag_k:.4f} 1/m) | cup_ballistic_policy.npz",
        [
            "Input: [norm_dist, norm_height_offset] + 5.7 cm CAD v10 parallax",
            f"Output 1: Superelevation (+{BC.rl.tilt_offset_min_deg:.1f}..+{BC.rl.tilt_offset_max_deg:.1f} deg) + 0.5*bl",
            f"Output 2: Dynamic Flywheel Speed ({BC.rl.speed_min_mps:.1f} - {BC.rl.speed_max_mps:.1f} m/s)",
            "Residual correction trained on 2D cup-mouth crossing plane",
        ],
        "#7c3aed", tag="rl_ballistics.py / cup_env.py",
    )

    # Layer 3
    svg.band(28, 568, 1544, 230, "3. ENGAGEMENT AND 4-STAGE LAUNCH STATE MACHINE (FSM)", "#b45309")
    svg.card(
        48, 604, 970, 166,
        "BasketEngagement: 4-Stage Launch Sequence",
        f"SPINUP_ELEVATE ({BC.ballistics.spinup_time_s:.2f} s) -> SETTLE ({BC.ballistics.settle_time_s:.2f} s) -> FIRING ({BC.ballistics.firing_pulse_s:.2f} s) -> RECOVER ({BC.ballistics.recovery_time_s:.2f} s)",
        [
            f"1. SPINUP_ELEVATE ({BC.ballistics.spinup_time_s:.2f} s): Turret elevates to firing angle; flywheels ramp to PWM",
            f"2. SETTLE ({BC.ballistics.settle_time_s:.2f} s): Aim angle held steady; servo lag & gear backlash settle",
            f"3. FIRING ({BC.ballistics.firing_pulse_s * 1000:.0f} ms): STM32 triggers 12 V solenoid pulse (STATE_FIRING)",
            f"4. RECOVER ({BC.ballistics.recovery_time_s:.2f} s): Turret returns to optical lock (total {total_seq:.2f} s)",
        ],
        "#b45309", tag="engagement.py",
    )
    svg.card(
        1038, 604, 516, 166,
        "Operator Authorization & Safety",
        "Keyboard Launch Control & Emergency Stop",
        [
            "[Y] / [F Webots]: Trigger Launch (100% lock + valid range)",
            "[N]: Immediately Abort Active Firing Sequence",
            "[SPACE] / [E]: Latched E-Stop Brake (STATE_ESTOP)",
            "[R]: Reset Tracker (randomize cup pose in Webots)",
        ],
        "#64748b", tag="keymap.py",
    )

    # Layer 4
    svg.band(28, 818, 1544, 260, "4. EMBEDDED CONTROLLER, ACTUATION AND HUD", "#0891b2")
    svg.card(
        48, 854, 460, 198,
        "STM32F401RE Controller",
        "ARM Cortex-M4 @ 84 MHz | 115200 Baud UART",
        [
            f"{CMD_FRAME_LEN}-byte TX (incl. speed_pwm) / {TLM_FRAME_LEN}-byte RX",
            f"Tilt {BC.hardware.tilt_min_deg:.0f} - {BC.hardware.tilt_max_deg:.0f} deg (+45 deg superelevation)",
            "TIM1_CH2N 20 kHz PWM + HardFault cutoff",
            "250 ms atomic LiDAR timeout + 300 ms PC WDG",
        ],
        "#0891b2", tag="basket_comm.py / stm32",
    )
    svg.card(
        528, 854, 470, 198,
        "Actuators, Launcher & Target Cup",
        "MG996R Servos + TB6612FNG FF-180 + DEF CUP",
        [
            f"Pan: {BC.hardware.pan_min_deg:.0f}-{BC.hardware.pan_max_deg:.0f} | Tilt: {BC.hardware.tilt_min_deg:.0f}-{BC.hardware.tilt_max_deg:.0f} deg (45 deg/s)",
            "Dual FF-180 Flywheels (dynamic PWM speed, 150 ms soft-start)",
            f"JF-0530B 12 V pusher solenoid ({BC.ballistics.firing_pulse_s * 1000:.0f} ms)",
            f"DEF CUP: {BC.cup.mouth_diameter_m * 100:.1f} cm OD / {BC.cup.inner_mouth_diameter_m * 100:.1f} cm ID, H={BC.cup.height_m * 100:.1f} cm",
        ],
        "#dc2626", tag="webots/turret_basket.wbt",
    )
    svg.card(
        1018, 854, 536, 198,
        "BasketHUD & Presenter Interface",
        "Tactical Reticle & Sim-to-Real Visualization",
        [
            f"Cup rim crosshair ({aim_r * 100:.0f}% offset) and vertical target marker",
            "Lock Bar (Lock Ratio %), ToF Range (cm), live FPS readout",
            "Stage 2 Ballistics Card: Launch Angle (+deg), Speed (m/s)",
            "Webots: zero GT, 96 ms delay, 30 ms ZOH, +/-0.805 deg backlash",
        ],
        "#b45309", tag="basket_hud.py / presenter.py",
    )

    # Arrows
    svg.arrow([(510, 185), (532, 185)], "#7c3aed", label="frame", label_at=(521, 170))
    svg.arrow([(775, 258), (775, 282), (288, 282), (288, 330)], "#7c3aed", label="rim [cx,cy]", label_at=(531, 276))
    svg.arrow([(850, 258), (850, 282), (768, 282), (768, 330)], "#7c3aed", label="error", label_at=(809, 276))
    svg.arrow([(1297, 258), (1297, 282), (1281, 282), (1281, 330)], "#2563eb", label="3D range", label_at=(1281, 276))
    svg.arrow([(988, 431), (1008, 431)], "#b45309", label="lock", label_at=(998, 417))
    svg.arrow([(1281, 532), (1281, 556), (533, 556), (533, 604)], "#7c3aed", label="angle & speed", label_at=(907, 552))
    svg.arrow([(1038, 687), (1018, 687)], "#b45309", label="fire", label_at=(1028, 673))
    svg.arrow([(288, 532), (288, 854)], "#0f766e", label="track step", label_at=(288, 794))
    svg.arrow([(533, 770), (533, 796), (380, 796), (380, 854)], "#b45309", label="fire step", label_at=(457, 794))
    svg.arrow([(508, 953), (528, 953)], "#dc2626", label="PWM", label_at=(518, 938))
    svg.arrow([(460, 854), (460, 814), (1050, 814), (1050, 854)], "#0891b2", label="UART telemetry", label_at=(763, 804))
    svg.arrow([(768, 532), (768, 836), (1286, 836), (1286, 854)], "#b45309", label="lock ratio (%)", label_at=(1042, 834))

    svg.text(40, 1104, "Note: All numerical values are sourced from turret_basket/config.py (CONFIG) and cup_tracker_params.json.", size=10.5, color=NOTE)
    svg.save(BASKET_ASSETS / "turret_basket_architecture.svg")


def basket_flowchart() -> None:
    BC = BASKET_CONFIG
    tp = _load_json(ROOT / "turret_basket" / "rl" / "models" / "cup_tracker_params.json")
    aim_r = float(tp.get("aim_mouth_ratio", BC.cup.aim_mouth_ratio))
    total_seq = BC.ballistics.spinup_time_s + BC.ballistics.settle_time_s + BC.ballistics.firing_pulse_s + BC.ballistics.recovery_time_s

    svg = SVG(1180, 1860)
    svg.text(40, 36, "Turret Basket Challenge - Algorithmic Flowchart", size=21, color=INK, weight="bold")
    svg.text(40, 58, "Cup detection, optical lock-on via 2-stage hierarchical AI, and 4-stage basket launch sequence", size=12, color=NOTE)

    center = 590
    width = 560
    left = center - width // 2

    def step(y, h, title, bullets, color):
        svg.card(left, y, width, h, title, None, bullets, color)

    svg.rect(370, 84, 440, 52, "#ECFDF5", "#15803D", rx=26, sw=1.6)
    svg.text(center, 116, "START: Initialize system and 2-stage models", size=13, color="#065F46", weight="bold", anchor="middle")

    step(166, 86, "1. Hardware and model initialization", [
        f"Initialize C270 camera, STM32 UART ({BC.hardware.baudrate} Baud), and TF-Luna LiDAR",
        "Load YOLOv8 (yolov8n.pt), 15-D RLTracker, and Residual RLBallistics",
    ], "#0ea5e9")
    step(282, 74, "2. Frame capture (CameraThread)", [
        f"camera_thread yields latest {BC.camera.width}x{BC.camera.height} frame; compute dt and FPS",
    ], "#0ea5e9")
    step(386, 84, "3. YOLOv8 Cup Detection (CupDetector)", [
        f"Detect target classes {BC.cup.target_classes} (conf >= {BC.cup.confidence_threshold:.2f})",
        f"Apply anti-jitter EMA bounding-box filter (alpha = {BC.cup.ema_alpha:.2f})",
    ], "#7c3aed")

    svg.diamond(center, 550, 300, 104, ["4. Cup", "detected?"], "#F5F3FF", "#7c3aed")
    svg.arrow([(590, 252), (590, 282)], "#0ea5e9")
    svg.arrow([(590, 356), (590, 386)], "#0ea5e9")
    svg.arrow([(590, 470), (590, 498)], "#7c3aed")

    svg.card(54, 492, 310, 136, "NO: Target Search", None, [
        "Call RLTracker.on_target_lost()",
        "Send zero step to STM32 (0.0, 0.0)",
        "Decrement lock counter (lock - 2)",
        "Search for cup on next frame",
    ], "#b45309")
    svg.arrow([(440, 550), (364, 550)], "#b45309", label="NO", label_at=(402, 536))
    svg.arrow([(209, 492), (209, 310), (310, 310)], "#b45309", dash="6 5", label="loop", label_at=(209, 400))

    step(630, 84, "5. Cup rim ellipse coordinate calculation", [
        f"aim_x = x1 + (w / 2) | aim_y = y1 + (h * {aim_r:.2f})",
        "Compute optical aiming errors (err_pan, err_tilt)",
    ], "#0f766e")
    step(744, 84, "6. 2-Axis LiDAR Gating + 3D Geometry", [
        f"Update {BC.cup.lidar_range_min_m:.2f}-{BC.cup.lidar_range_max_m:.2f} m when |err_pan| < 1.15 & |err_tilt| < 1.35 deg",
        "Slant sin/cos projection + CAD v10 3D range & elevation offset",
    ], "#0f766e")
    step(858, 86, "7. Stage 1: Cup lock-on policy (RLTracker)", [
        "15-D Symmetric PPO 15-64-64-2 NumPy MLP (cup_tracker_policy.npz)",
        "Optuna #158: near-zero overshoot (0.004 deg) d_pan/d_tilt increments",
    ], "#0f766e")
    svg.arrow([(590, 576), (590, 630)], "#7c3aed", label="YES", label_at=(620, 606))
    svg.arrow([(590, 714), (590, 744)], "#0f766e")
    svg.arrow([(590, 828), (590, 858)], "#0f766e")

    svg.diamond(center, 1026, 320, 104, ["8. Lock criteria", "satisfied?"], "#FFFBEB", "#b45309")
    svg.arrow([(590, 944), (590, 974)], "#0f766e")
    svg.arrow([(430, 1026), (355, 1026)], "#b45309", label="NO", label_at=(392, 1012))
    svg.card(44, 978, 310, 106, "Continue tracking", None, [
        "Decrement lock counter (lock_counter - 1)",
        "Send tracking step to STM32 (STATE_TRACKING)",
        "Acquire lock on next frame",
    ], "#64748b")
    svg.arrow([(199, 978), (199, 325), (310, 325)], "#64748b", dash="6 5", label="loop", label_at=(199, 740))

    step(1104, 84, f"9. Lock stability counter ({BC.cup.lock_threshold_frames} Frames)", [
        f"Condition: |err_pan| < {BC.cup.lock_tolerance_pan_deg:.2f} deg and |err_tilt| < {BC.cup.lock_tolerance_tilt_deg:.2f} deg",
        f"STATE_LOCKED granted after {BC.cup.lock_threshold_frames} consecutive frames (100% Lock)",
    ], "#b45309")
    step(1218, 86, "10. Stage 2: Quadratic RK4 + Residual PPO Ballistics", [
        f"Quadratic RK4 (k={BC.ballistics.drag_k:.4f} 1/m) + Residual PPO (+0.5*backlash pre-comp)",
        "Compute optimal superelevation & flywheel PWM for 3D cup rim flight",
    ], "#7c3aed")
    svg.diamond(center, 1386, 300, 104, ["11. [Y] / [F Webots]", "launch auth?"], "#FFFBEB", "#b45309")
    svg.arrow([(590, 1078), (590, 1104)], "#b45309", label="YES", label_at=(620, 1092))
    svg.arrow([(590, 1188), (590, 1218)], "#7c3aed")
    svg.arrow([(590, 1304), (590, 1334)], "#b45309")
    svg.arrow([(440, 1386), (360, 1386)], "#64748b", label="NO", label_at=(400, 1372))
    svg.card(48, 1338, 300, 96, "Hold in locked standby", None, [
        "Launch not triggered",
        "Optical lock & telemetry remain active",
    ], "#64748b")

    step(1468, 120, "12. 4-Stage launch sequence (BasketEngagement)", [
        f"1. SPINUP_ELEVATE {BC.ballistics.spinup_time_s:.2f} s: slew to superelevation + flywheel ramp",
        f"2. SETTLE {BC.ballistics.settle_time_s:.2f} s: mechanical settling & servo stabilization",
        f"3. FIRING {BC.ballistics.firing_pulse_s * 1000:.0f} ms: edge-triggered 12 V solenoid pulse",
        f"4. RECOVER {BC.ballistics.recovery_time_s:.2f} s: return to optical lock (total {total_seq:.2f} s)",
    ], "#dc2626")
    svg.arrow([(590, 1438), (590, 1468)], "#b45309", label="YES", label_at=(620, 1452))
    svg.arrow([(590, 1588), (590, 1628)], "#dc2626")

    svg.rect(330, 1628, 520, 64, "#F8FAFC", "#475569", rx=14, sw=1.4)
    svg.text(center, 1656, "Shot completed / Next cycle: return to Step 2", size=13, color=INK, weight="bold", anchor="middle")
    svg.text(center, 1676, "[SPACE] / [E] E-STOP and [N] abort interrupt immediately at any stage", size=11, color="#B91C1C", weight="bold", anchor="middle")
    svg.arrow([(330, 1660), (260, 1660), (260, 340), (310, 340)], "#64748b", dash="6 5", label="loop", label_at=(260, 1530))

    svg.text(40, 1818, f"Lock criteria: {BC.cup.lock_threshold_frames} consecutive frames + |err_pan| < {BC.cup.lock_tolerance_pan_deg:.2f} deg + |err_tilt| < {BC.cup.lock_tolerance_tilt_deg:.2f} deg. Launch requires lock and 2-axis LiDAR gate.", size=10.5, color=NOTE)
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
    svg.text(40, 34, "Turret Dart Challenge - System Architecture", size=21, color=INK, weight="bold")
    svg.text(
        40, 57,
        "C270 + LiDAR -> Hybrid CV/YOLO + 20-Sector -> 15-D PPO + 1.25g Direct RK4 + 2D Online ILC -> FFT Scoring",
        size=12, color=NOTE,
    )

    # Layer 1
    svg.band(28, 78, 1544, 198, "1. PERCEPTION, 20-SECTOR TARGETING AND IMPACT DETECTION", "#7c3aed")
    svg.card(
        48, 112, 462, 146,
        "Logitech C270 + Pre/Post Frame",
        f"{DC.camera.width}x{DC.camera.height} @ {DC.camera.fps} FPS | FOV {DC.camera.h_fov_deg:.1f} x {DC.camera.v_fov_deg:.1f} deg",
        [
            "camera_thread.py: dedicated thread, 350 ms stale guard",
            f"Pixel -> angle transform (fx {DC.camera.fx:.1f}, fy {DC.camera.fy:.1f})",
            "Pre-shot pre_frame / post-recovery post_frame capture",
        ],
        "#7c3aed", tag="camera_thread.py",
    )
    svg.card(
        532, 112, 486, 146,
        "DartDetector (Hybrid CV + YOLO & FFT)",
        f"Classes {DC.board.target_classes} (0=person banned) | {DC.board.board_diameter_m * 100:.0f} cm board",
        [
            f"EMA alpha = {DC.board.ema_alpha:.2f} for steady board bounding box",
            "cv2.phaseCorrelate FFT sub-pixel alignment (<= 3 px)",
            "Bright dart-tip diffing & 2D polar score readout",
        ],
        "#7c3aed", tag="yolo/dart_detector.py",
    )
    svg.card(
        1040, 112, 514, 146,
        "TF-Luna ToF LiDAR",
        f"850 nm | {DC.board.lidar_range_min_m:.2f} - {DC.board.lidar_range_max_m:.2f} m | 100 Hz UART",
        [
            "2-axis gating: |err_pan| < 2.5 and |err_tilt| < 2.5 deg",
            f"Nominal test setup: {DC.board.nominal_distance_m:.2f} m range",
            "Slant sin/cos horizontal range and height decomposition",
        ],
        "#2563eb", tag="dart_manager.py",
    )

    # Layer 2
    svg.band(28, 296, 1544, 254, "2. 20-SECTOR TARGETING, TRACKING AND 2D ILC BALLISTICS", "#0f766e")
    svg.card(
        48, 330, 480, 202,
        "Stage 1: Sector Center Lock (RLTracker)",
        "15-64-64-2 Symmetric PPO | dart_tracker_policy.npz",
        [
            "20-sector polar offset centering (BULL, T20, D16...)",
            f"Optuna #95: DB {db_p:.3f}/{db_t:.3f} deg, taper {tp_p:.2f}/{tp_t:.2f} deg",
            f"In-flight {inf_d:.2f} (tau 145 ms), reversal {rev_d:.2f}",
            "1-6 quick sectors & [T] console custom sector/score input",
        ],
        "#0f766e", tag="rl_tracker.py / dartboard_targets.py",
    )
    svg.card(
        548, 330, 440, 202,
        "Lock & 2D Scoring Manager",
        f"DartManager | {DC.board.lock_threshold_frames}-Frame Stability",
        [
            f"Lock gate: |err_pan| < {DC.board.lock_tolerance_pan_deg:.2f}, |err_tilt| < {DC.board.lock_tolerance_tilt_deg:.2f} deg",
            f"Bullseye r={DC.board.bullseye_radius_m * 100:.1f} cm, 3x={DC.board.triple_ring_radius_m * 100:.1f} cm, outer={DC.board.board_radius_m * 100:.1f} cm",
            "Per-shot score (0..60) + (dx_m, dz_m) miss vector",
            "Online 2D windage/elevation update between shots",
        ],
        "#b45309", tag="dart_manager.py",
    )
    svg.card(
        1008, 330, 546, 202,
        "Stage 2: Direct RK4 Ballistics + 2D Online ILC",
        f"1.25 g Direct RK4 (k={DC.ballistics.drag_k:.5f} 1/m) | <0.02 mm Error",
        [
            f"Superelevation ({DC.rl.tilt_offset_min_deg:.0f}..+{DC.rl.tilt_offset_max_deg:.0f} deg) + speed ({DC.rl.speed_min_mps:.1f}-{DC.rl.speed_max_mps:.1f} m/s)",
            "5.7 cm CAD v10 vertical parallax + 1 mm floor cache",
            "2D Online ILC (gain=0.60/0.75): effective_wind, pan/tilt_trim",
            "Automatic sector convergence within 2-3 shots under crosswind",
        ],
        "#7c3aed", tag="rl_ballistics.py / dart_env.py",
    )

    # Layer 3
    svg.band(28, 568, 1544, 230, "3. ENGAGEMENT AND 4-STAGE LAUNCH STATE MACHINE (FSM)", "#b45309")
    svg.card(
        48, 604, 970, 166,
        "DartEngagement: Pre/Post-Frame Synced Shot Sequence",
        f"SPINUP_ELEVATE ({DC.ballistics.spinup_time_s:.2f} s) -> SETTLE ({DC.ballistics.settle_time_s:.2f} s) -> FIRING ({DC.ballistics.firing_pulse_s:.2f} s) -> RECOVER ({DC.ballistics.recovery_time_s:.2f} s)",
        [
            f"1. SPINUP_ELEVATE ({DC.ballistics.spinup_time_s:.2f} s): capture pre_frame, slew to pan_trim + elevation",
            f"2. SETTLE ({DC.ballistics.settle_time_s:.2f} s): hold aiming angle; damp mechanical servo oscillation",
            f"3. FIRING ({DC.ballistics.firing_pulse_s * 1000:.0f} ms): STM32 12 V solenoid pulse (STATE_FIRING)",
            f"4. RECOVER ({DC.ballistics.recovery_time_s:.2f} s): return to center + post_frame FFT score + 2D ILC ({total_seq:.2f} s)",
        ],
        "#b45309", tag="engagement.py",
    )
    svg.card(
        1038, 604, 516, 166,
        "Operator Controls & Disturbance Test",
        "20-Sector Selection, Crosswind & Safety",
        [
            "[1-6] quick sectors | [T] custom sector/score (e.g. T17, D16)",
            "[Y] / [F Webots] fire | [N] abort | [SPACE]/[E] E-Stop",
            "[W] / [X] / [Z] Webots crosswind (-3.0..+3.0 m/s)",
            "[R] reset tracker + 2D windage/elevation trim memory",
        ],
        "#64748b", tag="keymap.py",
    )

    # Layer 4
    svg.band(28, 818, 1544, 260, "4. SHARED EMBEDDED CONTROLLER, ACTUATION AND DART HUD", "#0891b2")
    svg.card(
        48, 854, 460, 198,
        "STM32F401RE (turret_multimission.bin)",
        "ARM Cortex-M4 @ 84 MHz | 115200 Baud UART",
        [
            f"Unified {CMD_FRAME_LEN}B TX / {TLM_FRAME_LEN}B RX protocol (all 3 missions)",
            f"Tilt {DC.hardware.tilt_min_deg:.0f} - {DC.hardware.tilt_max_deg:.0f} deg, Pan {DC.hardware.pan_min_deg:.0f} - {DC.hardware.pan_max_deg:.0f} deg",
            "TIM1_CH2N 20 kHz dynamic flywheel + HardFault cutoff",
            "200 ms atomic LiDAR timeout + 300 ms PC WDG",
        ],
        "#0891b2", tag="dart_comm.py / stm32",
    )
    svg.card(
        528, 854, 470, 198,
        "Actuators, Dartboard & Digital Twin",
        "MG996R + FF-180 + 38 cm Dartboard (1:1)",
        [
            f"Velcro-tip {DC.ballistics.projectile_mass_kg * 1000:.2f} g dart, 12 mm diameter",
            f"1:1 print template (dartboard_38cm_a2_print.pdf) & {DC.board.nominal_distance_m:.2f} m Webots",
            "Webots 3D local-board 20-substep CCD sticking physics",
            f"Webots lateral drag (k_side = {DC.ballistics.wind_side_drag_k:.2f}) + 96 ms/30 ms/1.61 deg plant",
        ],
        "#dc2626", tag="webots/turret_dart.wbt",
    )
    svg.card(
        1018, 854, 536, 198,
        "DartHUD & Scoring Interface",
        "Sector Reticle, Wind & 2D ILC Telemetry",
        [
            "Active target sector (e.g., T20=60, BULL=50) & session score",
            "Live effective wind estimate, pan_trim & tilt_trim readout",
            "Lock Bar (Lock Ratio %), ToF Range (cm), FPS",
            "FFT alignment offset (px) & post-shot impact ring",
        ],
        "#b45309", tag="dart_hud.py / presenter.py",
    )

    # Arrows
    svg.arrow([(510, 185), (532, 185)], "#7c3aed", label="frame", label_at=(521, 170))
    svg.arrow([(775, 258), (775, 282), (288, 282), (288, 330)], "#7c3aed", label="board + FFT", label_at=(531, 276))
    svg.arrow([(850, 258), (850, 282), (768, 282), (768, 330)], "#7c3aed", label="dx / dz", label_at=(809, 276))
    svg.arrow([(1297, 258), (1297, 282), (1281, 282), (1281, 330)], "#2563eb", label="slant range", label_at=(1281, 276))
    svg.arrow([(988, 431), (1008, 431)], "#b45309", label="lock + trim", label_at=(998, 417))
    svg.arrow([(1281, 532), (1281, 556), (533, 556), (533, 604)], "#7c3aed", label="pan_trim, tilt & speed", label_at=(907, 552))
    svg.arrow([(1038, 687), (1018, 687)], "#b45309", label="sector / fire", label_at=(1028, 673))
    svg.arrow([(288, 532), (288, 854)], "#0f766e", label="track step", label_at=(288, 794))
    svg.arrow([(533, 770), (533, 796), (380, 796), (380, 854)], "#b45309", label="fire step", label_at=(457, 794))
    svg.arrow([(508, 953), (528, 953)], "#dc2626", label="PWM", label_at=(518, 938))
    svg.arrow([(460, 854), (460, 814), (1050, 814), (1050, 854)], "#0891b2", label="UART telemetry", label_at=(763, 804))
    svg.arrow([(768, 532), (768, 836), (1286, 836), (1286, 854)], "#b45309", label="score & 2D ILC", label_at=(1042, 834))

    svg.text(40, 1104, "Note: All numerical values are sourced from turret_dart/config.py (CONFIG); shares STM32 firmware turret_multimission.bin.", size=10.5, color=NOTE)
    svg.save(DART_ASSETS / "turret_dart_architecture.svg")


def dart_flowchart() -> None:
    DC = DART_CONFIG
    total_seq = DC.ballistics.spinup_time_s + DC.ballistics.settle_time_s + DC.ballistics.firing_pulse_s + DC.ballistics.recovery_time_s

    svg = SVG(1180, 1860)
    svg.text(40, 36, "Turret Dart Challenge - Algorithmic Flowchart", size=21, color=INK, weight="bold")
    svg.text(40, 58, "20-sector targeting, 15-D PPO centering, RK4 ballistics, FFT impact detection, and 2D online ILC loop", size=12, color=NOTE)

    center = 590
    width = 560
    left = center - width // 2

    def step(y, h, title, bullets, color):
        svg.card(left, y, width, h, title, None, bullets, color)

    svg.rect(370, 84, 440, 52, "#ECFDF5", "#15803D", rx=26, sw=1.6)
    svg.text(center, 116, "START: Load system, 20-sector map & models", size=13, color="#065F46", weight="bold", anchor="middle")

    step(166, 86, "1. Hardware initialization", [
        f"Initialize C270 camera, STM32 ({DC.hardware.baudrate} Baud, turret_multimission.bin), and TF-Luna",
        "Load DartDetector (person=0 banned), 15-D RLTracker, and Direct RK4 RLBallistics",
    ], "#0ea5e9")
    step(282, 74, "2. Frame capture & sector selection", [
        f"Grab {DC.camera.width}x{DC.camera.height} frame; operator selects target sector via [1-6] or [T]",
    ], "#0ea5e9")
    step(386, 84, "3. Hybrid CV + YOLO Board Detection", [
        f"Locate 38 cm dartboard via circle/color + YOLO classes {DC.board.target_classes}",
        f"Apply EMA filter (alpha = {DC.board.ema_alpha:.2f}) to suppress bounding-box jitter",
    ], "#7c3aed")

    svg.diamond(center, 550, 300, 104, ["4. Dartboard", "detected?"], "#F5F3FF", "#7c3aed")
    svg.arrow([(590, 252), (590, 282)], "#0ea5e9")
    svg.arrow([(590, 356), (590, 386)], "#0ea5e9")
    svg.arrow([(590, 470), (590, 498)], "#7c3aed")

    svg.card(54, 492, 310, 136, "NO: Search Standby", None, [
        "Call RLTracker.on_target_lost()",
        "Send zero step to STM32 (0.0, 0.0)",
        "Decrement lock counter (lock - 2)",
        "Search for dartboard on next frame",
    ], "#b45309")
    svg.arrow([(440, 550), (364, 550)], "#b45309", label="NO", label_at=(402, 536))
    svg.arrow([(209, 492), (209, 310), (310, 310)], "#b45309", dash="6 5", label="loop", label_at=(209, 400))

    step(630, 84, "5. 20-Sector polar offset -> pixel target", [
        "Convert selected sector (BULL, T20, D16, etc.) to r_norm & theta_rad",
        "Compute pixel target (aim_x, aim_y) and aiming error on board box",
    ], "#0f766e")
    step(744, 84, "6. 2-Axis LiDAR Gating + Slant Range", [
        f"Read {DC.board.lidar_range_min_m:.2f}-{DC.board.lidar_range_max_m:.2f} m when |err_pan| < 2.5 and |err_tilt| < 2.5 deg",
        "Decompose slant range into horizontal distance and height via sin/cos",
    ], "#0f766e")
    step(858, 86, "7. Stage 1: Sector centering (RLTracker)", [
        "15-D Symmetric PPO 15-64-64-2 NumPy MLP (dart_tracker_policy.npz)",
        "Generate d_pan/d_tilt via Optuna #95 wrapper",
    ], "#0f766e")
    svg.arrow([(590, 576), (590, 630)], "#7c3aed", label="YES", label_at=(620, 606))
    svg.arrow([(590, 714), (590, 744)], "#0f766e")
    svg.arrow([(590, 828), (590, 858)], "#0f766e")

    svg.diamond(center, 1026, 320, 104, ["8. Lock criteria", "satisfied?"], "#FFFBEB", "#b45309")
    svg.arrow([(590, 944), (590, 974)], "#0f766e")
    svg.arrow([(430, 1026), (355, 1026)], "#b45309", label="NO", label_at=(392, 1012))
    svg.card(44, 978, 310, 106, "Continue tracking", None, [
        "Decrement lock counter",
        "Send tracking step to STM32 (STATE_TRACKING)",
        "Converge toward target sector",
    ], "#64748b")
    svg.arrow([(199, 978), (199, 325), (310, 325)], "#64748b", dash="6 5", label="loop", label_at=(199, 740))

    step(1104, 84, f"9. Lock stability counter ({DC.board.lock_threshold_frames} Frames)", [
        f"Condition: |err_pan| < {DC.board.lock_tolerance_pan_deg:.2f} deg and |err_tilt| < {DC.board.lock_tolerance_tilt_deg:.2f} deg",
        f"STATE_LOCKED granted after {DC.board.lock_threshold_frames} consecutive frames",
    ], "#b45309")
    step(1218, 86, "10. Stage 2: Direct RK4 Ballistics + 2D ILC Trim", [
        f"1.25 g Direct RK4 Solver (<0.02 mm, 1 mm cache) + 5.7 cm parallax + {DC.rl.speed_min_mps:.0f}-{DC.rl.speed_max_mps:.0f} m/s",
        "Apply learned pan_trim and tilt_trim from prior shots to aim point",
    ], "#7c3aed")
    svg.diamond(center, 1386, 300, 104, ["11. [Y] / [F Webots]", "launch auth?"], "#FFFBEB", "#b45309")
    svg.arrow([(590, 1078), (590, 1104)], "#b45309", label="YES", label_at=(620, 1092))
    svg.arrow([(590, 1188), (590, 1218)], "#7c3aed")
    svg.arrow([(590, 1304), (590, 1334)], "#b45309")
    svg.arrow([(440, 1386), (360, 1386)], "#64748b", label="NO", label_at=(400, 1372))
    svg.card(48, 1338, 300, 96, "Hold in locked standby", None, [
        "Launch not triggered",
        "Sector lock & trim values retained",
    ], "#64748b")

    step(1468, 120, "12. Launch, FFT Impact Detection & 2D ILC Learning", [
        f"SPINUP_ELEVATE {BC_FMT(DC.ballistics.spinup_time_s)} (pre_frame) -> SETTLE {BC_FMT(DC.ballistics.settle_time_s)} -> FIRING {DC.ballistics.firing_pulse_s * 1000:.0f} ms",
        f"RECOVER {BC_FMT(DC.ballistics.recovery_time_s)} (total {total_seq:.2f} s): return to optical lock & capture post_frame",
        "Measure real impact offset (dx_m, dz_m) via cv2.phaseCorrelate FFT sub-pixel alignment",
        "update_from_impact(lr=0.65): update pan_trim, tilt_trim & wind -> hit on shot 2-3",
    ], "#dc2626")
    svg.arrow([(590, 1438), (590, 1468)], "#b45309", label="YES", label_at=(620, 1452))
    svg.arrow([(590, 1588), (590, 1628)], "#dc2626")

    svg.rect(330, 1628, 520, 64, "#F8FAFC", "#475569", rx=14, sw=1.4)
    svg.text(center, 1656, "Score & 2D ILC updated / Next shot: return to Step 2", size=13, color=INK, weight="bold", anchor="middle")
    svg.text(center, 1676, "[W/X/Z] crosswind test | [R] reset trim | [SPACE] / [E] E-STOP", size=11, color="#B91C1C", weight="bold", anchor="middle")
    svg.arrow([(330, 1660), (260, 1660), (260, 340), (310, 340)], "#64748b", dash="6 5", label="loop", label_at=(260, 1530))

    svg.text(40, 1818, f"Note: 38.0 cm board ({DC.board.nominal_distance_m:.2f} m Webots/test); 2D Online ILC rejects crosswind or parallax error within 2-3 shots.", size=10.5, color=NOTE)
    svg.save(DART_ASSETS / "turret_dart_flowchart.svg")


def BC_FMT(val: float) -> str:
    return f"{val:.2f} s"


if __name__ == "__main__":
    architecture()
    flowchart()
    hardware()
    basket_architecture()
    basket_flowchart()
    dart_architecture()
    dart_flowchart()
