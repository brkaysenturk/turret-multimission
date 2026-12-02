"""
================================================================================
MODUL: ORTAK HUD CIZIM ILKELLERI VE TABAN SINIFI (TURRET CORE HUD)
================================================================================
`TurretHUD`, `BasketHUD` ve `DartHUD` siniflari arasinda paylasilan OpenCV
yari saydam panel, kose kutusu, kilit dolum bari, ust mod banneri, alt lejand
ve EVENT LOG kutusu cizim ilkelerini tek merkezde toplar.
================================================================================
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import cv2
import numpy as np


def draw_translucent_box(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    alpha: float = 0.70,
    border_color: Optional[Tuple[int, int, int]] = None,
    border_thickness: int = 1,
) -> None:
    """Belirtilen dikdortgen bolgeyi siyaha harmanlayip (alpha = koyuluk) cerceveler."""
    h, w, _ = frame.shape
    px1, py1 = max(0, int(x1)), max(0, int(y1))
    px2, py2 = min(w, int(x2)), min(h, int(y2))
    roi = frame[py1:py2, px1:px2]
    if roi.size > 0:
        black_layer = np.zeros_like(roi)
        frame[py1:py2, px1:px2] = cv2.addWeighted(roi, 1.0 - alpha, black_layer, alpha, 0)
    if border_color is not None and border_thickness > 0:
        cv2.rectangle(frame, (px1, py1), (px2, py2), border_color, border_thickness)


def draw_corner_box(
    img: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: Tuple[int, int, int],
    *,
    length: int = 18,
    thickness: int = 2,
    label: Optional[str] = None,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
    label_scale: float = 0.55,
    label_thickness: int = 2,
    label_y: Optional[int] = None,
) -> None:
    """Hedef cercevesi icin 8 kose cizgisi ve istege bagli etiket cizer."""
    ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    cv2.line(img, (ix1, iy1), (ix1 + length, iy1), color, thickness)
    cv2.line(img, (ix1, iy1), (ix1, iy1 + length), color, thickness)
    cv2.line(img, (ix2, iy1), (ix2 - length, iy1), color, thickness)
    cv2.line(img, (ix2, iy1), (ix2, iy1 + length), color, thickness)
    cv2.line(img, (ix1, iy2), (ix1 + length, iy2), color, thickness)
    cv2.line(img, (ix1, iy2), (ix1, iy2 - length), color, thickness)
    cv2.line(img, (ix2, iy2), (ix2 - length, iy2), color, thickness)
    cv2.line(img, (ix2, iy2), (ix2, iy2 - length), color, thickness)

    if label:
        ly = (iy1 - 10) if label_y is None else label_y
        cv2.putText(img, label, (ix1, ly), font, label_scale, color, label_thickness, cv2.LINE_AA)


def draw_lock_bar(
    frame: np.ndarray,
    cx: int,
    cy: int,
    fill_ratio: float,
    fill_color: Tuple[int, int, int],
    *,
    bar_w: int = 110,
    bar_h: int = 10,
    y_offset: int = 38,
    border_color: Tuple[int, int, int] = (180, 180, 180),
    border_thickness: int = 2,
    pad: int = 2,
) -> None:
    """Nisangah altindaki kilit ilerleme cubugunu cizer."""
    bar_x = cx - (bar_w // 2)
    bar_y = cy + y_offset
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), border_color, border_thickness)
    clamped = min(1.0, max(0.0, float(fill_ratio)))
    fill_w = int((bar_w - 2 * pad) * clamped)
    if fill_w > 0:
        cv2.rectangle(
            frame,
            (bar_x + pad, bar_y + pad),
            (bar_x + pad + fill_w, bar_y + bar_h - pad),
            fill_color,
            -1,
        )


def draw_mode_banner_box(
    frame: np.ndarray,
    banner_text: str,
    banner_color: Tuple[int, int, int],
    banner_border: Tuple[int, int, int],
    *,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> None:
    """Ust orta kontrol modu yari saydam baslik panelini cizer."""
    h, w, _ = frame.shape
    center_x = w // 2
    (b_w, _), _ = cv2.getTextSize(banner_text, font, 0.56, 2)
    banner_x = max(10, center_x - (b_w // 2))

    pad_x, pad_y = 12, 5
    bx1, by1 = max(0, banner_x - pad_x), max(0, 26 - 16 - pad_y)
    bx2, by2 = min(w, banner_x + b_w + pad_x), min(h, 26 + pad_y)
    draw_translucent_box(
        frame, bx1, by1, bx2, by2, alpha=0.70, border_color=banner_border, border_thickness=1
    )
    cv2.putText(frame, banner_text, (banner_x, 26), font, 0.56, banner_color, 2, cv2.LINE_AA)


def draw_centered_footer(
    frame: np.ndarray,
    footer_text: str,
    footer_color: Tuple[int, int, int] = (160, 170, 180),
    *,
    scale: float = 0.42,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
    min_x: Optional[int] = None,
) -> None:
    """Ekran altinda ortalanmis operator tus lejandini cizer."""
    h, w, _ = frame.shape
    cx = w // 2
    (f_w, _), _ = cv2.getTextSize(footer_text, font, scale, 1)
    tx = cx - f_w // 2
    if min_x is not None:
        tx = max(min_x, tx)
    cv2.putText(frame, footer_text, (tx, h - 14), font, scale, footer_color, 1, cv2.LINE_AA)


def draw_event_log_panel(
    frame: np.ndarray,
    logs: Sequence[object],
    *,
    max_lines: int = 4,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> None:
    """Sol alt kosede yari saydam EVENT LOG panelini cizer."""
    if not logs:
        return
    display_logs = logs[-max_lines:]
    h, w, _ = frame.shape
    line_height = 18
    header_height = 20
    box_h = header_height + (len(display_logs) * line_height) + 8

    px1 = 15
    py2 = h - 30
    py1 = py2 - box_h

    max_txt_w = 220
    for item in display_logs:
        txt = str(item[0]) if isinstance(item, (list, tuple)) else str(item)
        (tw, _), _ = cv2.getTextSize(txt, font, 0.38, 1)
        if tw > max_txt_w:
            max_txt_w = tw

    px2 = min(w - 20, px1 + max_txt_w + 24)
    px1, py1 = max(0, px1), max(0, py1)
    px2, py2 = min(w, px2), min(h, py2)

    draw_translucent_box(
        frame, px1, py1, px2, py2, alpha=0.75, border_color=(75, 85, 95), border_thickness=1
    )
    cv2.putText(frame, "EVENT LOG", (px1 + 10, py1 + 14), font, 0.36, (0, 200, 255), 1, cv2.LINE_AA)
    cv2.line(frame, (px1 + 8, py1 + 18), (px2 - 8, py1 + 18), (55, 65, 75), 1)

    curr_y = py1 + 18 + line_height
    for item in display_logs:
        if isinstance(item, (list, tuple)):
            full_text = str(item[0])
            color = item[1] if len(item) > 1 else (200, 210, 220)
        else:
            color = (200, 210, 220)
            full_text = str(item)
        cv2.putText(frame, full_text, (px1 + 10, curr_y - 3), font, 0.38, color, 1, cv2.LINE_AA)
        curr_y += line_height


def format_lidar_signal(
    strength: int,
    has_range: bool,
    *,
    strong_thresh: int = 1000,
    mod_thresh: int = 100,
) -> str:
    """TF-Luna sinyal gucunu standart metne cevirir."""
    if strength > strong_thresh:
        return "SIGNAL: STRONG"
    if strength > mod_thresh:
        return "SIGNAL: MODERATE"
    if has_range or strength > 0:
        return "SIGNAL: WEAK"
    return "SIGNAL: --"


class BaseHUD:
    """Uc gorevin HUD siniflari icin ortak renk paleti ve olay gunlugu tabani."""

    def __init__(self, max_logs: int = 8):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.C_WHITE = (255, 255, 255)
        self.C_GRAY = (170, 175, 180)
        self.C_DARK_BORDER = (70, 80, 90)
        self.C_AMBER = (0, 191, 255)
        self.C_GREEN = (0, 255, 128)
        self.C_CYAN = (255, 215, 0)
        self.C_RED = (0, 60, 255)
        self._max_logs = max_logs
        self.event_logs: list[tuple[str, Tuple[int, int, int]]] = []

    def log_event(
        self,
        msg: str,
        color: Tuple[int, int, int] = (200, 210, 220),
        max_logs: Optional[int] = None,
    ) -> None:
        clean_msg = msg.strip().replace("\n", " ")
        self.event_logs.append((clean_msg, color))
        cap = self._max_logs if max_logs is None else max_logs
        if len(self.event_logs) > cap:
            self.event_logs.pop(0)


__all__ = [
    "BaseHUD",
    "draw_translucent_box",
    "draw_corner_box",
    "draw_lock_bar",
    "draw_mode_banner_box",
    "draw_centered_footer",
    "draw_event_log_panel",
    "format_lidar_signal",
]
