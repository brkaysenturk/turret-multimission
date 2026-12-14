"""
================================================================================
BASKET CHALLENGE: MODERN BAS-USTU GOSTERGESI (BASKET HUD) - KOMPAKT TASARIM
================================================================================
turret_fcs standartlarina tam uyumlu, 640x480 cozunurluk icin optimize edilmis,
zarif, minimalist ve kompakt gorsel yerlesim:
- Paneller kucultulmus ve ince cercevelerle ferahlatilmistir (190-200px genislik).
- Font olcekleri ve cizgi kalinliklari goruntuyu bogmayacak sekilde ayarlanmistir.
- Sol Ust: STATUS ve mesafe / ofset paneli
- Ust Orta: Minimalist [RL CONTROLLER] banneri
- Sag Ust: FPS gostergesi ve kompakt BASKET SCOREBOARD
- Merkez: Zarif minimalist vizor, ince dolum bari ve atis paneli
- Sol Alt: Kompakt EVENT LOG
- Alt Bar: Silik operator tus kontrolleri
================================================================================
"""

from typing import Optional, Tuple
import cv2
import numpy as np

from turret_core.hud import (
    BaseHUD,
    draw_centered_footer,
    draw_corner_box as _core_draw_corner_box,
    draw_event_log_panel,
    draw_lock_bar as _core_draw_lock_bar,
    draw_mode_banner_box,
)


class BasketHUD(BaseHUD):
    """turret_fcs ile tam dengeli, kompakt sivil robotik tasarim dilinde Basket HUD motoru."""

    def __init__(self):
        super().__init__(max_logs=8)

        # Basket Istatistikleri
        self.total_shots = 0
        self.total_baskets = 0
        self.last_shot_result = "STANDBY"
        self.last_shot_color = self.C_GRAY

    def record_shot(self, is_basket: bool):
        """Atis sonucunu istatistige kaydeder."""
        self.total_shots += 1
        if is_basket:
            self.total_baskets += 1
            self.last_shot_result = "BASKET! (+100)"
            self.last_shot_color = self.C_GREEN
        else:
            self.last_shot_result = "MISSED"
            self.last_shot_color = self.C_RED

    def draw_corner_box(
        self,
        img: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: Tuple[int, int, int],
        length: int = 12,
        thickness: int = 1,
        label: Optional[str] = None,
    ):
        """Hedef cercevesi (kompakt ve ince kose cizgileri)."""
        _core_draw_corner_box(
            img,
            x1,
            y1,
            x2,
            y2,
            color,
            length=length,
            thickness=thickness,
            label=label,
            font=self.font,
            label_scale=0.40,
            label_thickness=1,
            label_y=max(16, int(round(y1)) - 6),
        )

    def draw_reticle(self, frame: np.ndarray, cx: int, cy: int, color: Tuple[int, int, int]):
        """Merkez nisangah vizoru - Zarif, minimalist kucuk halka ve merkez nokta."""
        cv2.circle(frame, (cx, cy), 10, color, 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 1, color, -1, cv2.LINE_AA)

    def draw_lock_bar(self, frame: np.ndarray, cx: int, cy: int, lock_ratio: float, is_locked: bool):
        """Hizalanma dolum bari (zarif, ince ve kompakt)."""
        fill_color = self.C_GREEN if is_locked else self.C_AMBER
        _core_draw_lock_bar(
            frame,
            cx,
            cy,
            float(np.clip(lock_ratio, 0.0, 1.0)),
            fill_color,
            bar_w=70,
            bar_h=5,
            y_offset=18,
            border_color=(90, 100, 110),
            border_thickness=1,
            pad=1,
        )

    def draw_mode_banner(
        self,
        frame: np.ndarray,
        is_locked: bool = False,
        firing: bool = False,
        is_ready: bool = False,
    ):
        """Ust orta kontrol modu baslik banneri: [RL CONTROLLER]."""
        if is_locked or is_ready or firing:
            return
        draw_mode_banner_box(frame, "[RL CONTROLLER]", self.C_GREEN, (70, 80, 90), font=self.font)

    def draw_combat_panel(
        self,
        frame: np.ndarray,
        cx: int,
        cy: int,
        dist_m: float,
        speed_mps: float,
        tilt_offset_deg: float,
        firing: bool = False,
        eng_phase: str = "IDLE",
        is_ready: bool = False,
        is_armed: bool = False,
    ):
        """Hedefe kitlendikten sonra acilan sivil Atis Izni ve Balistik Parametreleri paneli (Kompakt)."""
        h, w, _ = frame.shape
        phase_up = str(eng_phase or "IDLE").upper()
        if phase_up == "IDLE" and is_ready:
            phase_up = "READY"
        elif phase_up == "IDLE" and is_armed:
            phase_up = "ARMED"
        elif phase_up == "IDLE" and firing:
            phase_up = "FIRING"

        panel_color = (
            self.C_CYAN
            if phase_up in ("PRE_AIM", "RECOVER")
            else (self.C_AMBER if (phase_up in ("ARMED", "FIRING") or firing) else self.C_GREEN)
        )

        dist_cm = int(round(dist_m * 100.0)) if dist_m > 0.05 else 0
        dist_str = f"{dist_cm} cm" if dist_cm > 0 else "-- cm"
        speed_str = f"{speed_mps:.1f} m/s"
        tilt_str = f"+{tilt_offset_deg:.1f} deg ELEVATION"

        if phase_up == "PRE_AIM":
            lines = [
                ("PRE-AIMING TO BALLISTIC ANGLE... (FLYWHEEL OFF)", 0.42, self.C_CYAN, 1),
                (f"DIST: {dist_str}   |   SPEED: {speed_str}", 0.38, self.C_WHITE, 1),
                (f"PITCH: {tilt_str}", 0.38, self.C_CYAN, 1),
                ("[N] CANCEL", 0.36, self.C_AMBER, 1),
            ]
        elif phase_up == "ARMED":
            lines = [
                ("ARMED - SPINNING UP", 0.46, self.C_AMBER, 1),
                (f"SPEED: {speed_str}   |   DIST: {dist_str}", 0.38, self.C_WHITE, 1),
                (f"PITCH: {tilt_str}", 0.38, self.C_CYAN, 1),
                ("[N] CANCEL", 0.36, self.C_AMBER, 1),
            ]
        elif phase_up == "FIRING":
            lines = [
                ("FIRING...", 0.46, self.C_AMBER, 1),
                (f"SPEED: {speed_str}   |   DIST: {dist_str}", 0.38, self.C_WHITE, 1),
                (f"PITCH: {tilt_str}", 0.38, self.C_CYAN, 1),
            ]
        elif phase_up == "RECOVER":
            lines = [
                ("RECOVERING... (FLYWHEEL OFF)", 0.44, self.C_CYAN, 1),
                (f"DIST: {dist_str}   |   SPEED: {speed_str}", 0.38, self.C_WHITE, 1),
            ]
        else:
            lines = [
                ("READY TO FIRE - [Y] FIRE / [N] CANCEL (FLYWHEEL OFF)", 0.41, self.C_GREEN, 1),
                (f"DIST: {dist_str}   |   SPEED: {speed_str}", 0.38, self.C_WHITE, 1),
                (f"PITCH: {tilt_str}", 0.38, self.C_CYAN, 1),
                ("[Y] FIRE   |   [N] CANCEL", 0.36, self.C_AMBER, 1),
            ]

        max_w = 0
        for text, scale, _, thick in lines:
            (tw, _), _ = cv2.getTextSize(text, self.font, scale, thick)
            if tw > max_w:
                max_w = tw

        padding_x = 16
        panel_w = max_w + 2 * padding_x
        line_step = 20
        panel_h = 16 + len(lines) * line_step

        px1 = cx - (panel_w // 2)
        py1 = cy + 65
        px2 = px1 + panel_w
        py2 = py1 + panel_h

        px1, py1 = max(0, px1), max(0, py1)
        px2, py2 = min(w, px2), min(h, py2)

        roi = frame[py1:py2, px1:px2]
        if roi.size > 0:
            black_layer = np.zeros_like(roi)
            frame[py1:py2, px1:px2] = cv2.addWeighted(roi, 0.35, black_layer, 0.65, 0)

        cv2.rectangle(frame, (px1, py1), (px2, py2), panel_color, 1)

        curr_y = py1 + 18
        for text, scale, color, thick in lines:
            (tw, _), _ = cv2.getTextSize(text, self.font, scale, thick)
            tx = cx - (tw // 2)
            cv2.putText(frame, text, (tx, curr_y), self.font, scale, color, thick, cv2.LINE_AA)
            curr_y += line_step

    def draw_telemetry(
        self,
        frame: np.ndarray,
        status_text: str,
        status_color: Tuple[int, int, int],
        dist_m: float,
        err_pan: float,
        err_tilt: float,
        target_detected: bool = False,
        lidar_valid: bool = False,
        lidar_strength: int = 0,
        is_estop: bool = False,
    ):
        """Sol ust durum ve telemetri paneli (Turret FCS ile uyumlu renk ve menzil mantigi)."""
        h, w, _ = frame.shape

        status_line = f"STATUS: {status_text}"
        if not target_detected:
            dist_str = "--"
        elif lidar_valid and dist_m > 0.05:
            dist_str = f"{dist_m:.2f} m"
        else:
            dist_str = "ACQUIRING"

        if lidar_strength > 1000:
            sig_str = "STRONG"
        elif lidar_strength > 100:
            sig_str = "MODERATE"
        elif lidar_strength > 0 or lidar_valid:
            sig_str = "WEAK"
        else:
            sig_str = "--"

        telemetry_line = f"RANGE: {dist_str}  |  SIGNAL: {sig_str}"
        if is_estop:
            angle_err_text = "ANGULAR ERR: [HALTED] deg"
            angle_color = self.C_RED
        elif not target_detected:
            angle_err_text = "ANGULAR ERR: [--.- , --.-] deg"
            angle_color = (200, 210, 220)
        else:
            angle_err_text = f"ANGULAR ERR: [{err_pan:+.1f} , {err_tilt:+.1f}] deg"
            angle_color = (0, 255, 0) if abs(err_pan) < 1.0 and abs(err_tilt) < 1.0 else (0, 191, 255)

        title_scale = 0.55
        sub_scale = 0.50
        thick = 2

        (w_status, _), _ = cv2.getTextSize(status_line, self.font, title_scale, thick)
        (w_telemetry, _), _ = cv2.getTextSize(telemetry_line, self.font, sub_scale, 1)
        (w_angle, _), _ = cv2.getTextSize(angle_err_text, self.font, sub_scale, 1)

        max_text_w = max(w_status, w_telemetry, w_angle)

        px1, py1 = 15, 46
        px2 = px1 + max_text_w + 24
        py2 = py1 + 86

        px2 = min(px2, w)
        py2 = min(py2, h)

        roi = frame[py1:py2, px1:px2]
        if roi.size > 0:
            black_layer = np.zeros_like(roi)
            frame[py1:py2, px1:px2] = cv2.addWeighted(roi, 0.35, black_layer, 0.65, 0)

        box_border_color = (0, 191, 255) if target_detected else (90, 90, 90)
        text_color = (255, 255, 255) if target_detected else (190, 190, 190)

        cv2.rectangle(frame, (px1, py1), (px2, py2), box_border_color, 2)

        cv2.putText(frame, status_line, (26, py1 + 24), self.font, title_scale, status_color, thick, cv2.LINE_AA)
        cv2.putText(frame, telemetry_line, (26, py1 + 50), self.font, sub_scale, text_color, 1, cv2.LINE_AA)
        cv2.putText(frame, angle_err_text, (26, py1 + 72), self.font, sub_scale, angle_color, 1, cv2.LINE_AA)

    def draw_event_log(
        self,
        frame: np.ndarray,
        max_lines: int = 4,
        is_locked: bool = False,
        firing: bool = False,
        is_ready: bool = False,
    ):
        """Sol alt kosede terminaldeki sistem ve operator mesajlarini gosteren EVENT LOG kutusu."""
        if is_locked or is_ready or firing or not self.event_logs:
            return
        draw_event_log_panel(frame, self.event_logs, max_lines=max_lines, font=self.font)

    def draw_footer(
        self,
        frame: np.ndarray,
        is_locked: bool = False,
        firing: bool = False,
        is_estop: bool = False,
        is_ready: bool = False,
    ):
        """Alt operator kontrol lejandi (Kompakt ve silik)."""
        if firing:
            return

        if is_estop:
            footer_text = "[SPACE] RESUME SYSTEM  |  [Q / ESC] QUIT"
            footer_color = self.C_RED
        elif is_locked or is_ready:
            footer_text = "[Y] Fire  |  [N] Cancel  |  [SPACE] Safety Stop  |  [Q] Quit"
            footer_color = (150, 160, 170)
        else:
            footer_text = "[Y] Fire  |  [SPACE] Safety Stop  |  [Q / ESC] Quit"
            footer_color = (160, 170, 180)

        draw_centered_footer(frame, footer_text, footer_color, scale=0.42, font=self.font)

    def render(
        self,
        frame: np.ndarray,
        cup_detected: bool = False,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        confidence: float = 0.0,
        distance_m: float = 0.0,
        err_pan_deg: float = 0.0,
        err_tilt_deg: float = 0.0,
        fps: float = 30.0,
        is_locked: bool = False,
        firing: bool = False,
        is_estop: bool = False,
        lock_ratio: float = 0.0,
        speed_mps: float = 10.0,
        tilt_offset_deg: float = 6.0,
        center_px: Optional[Tuple[int, int]] = None,
        lidar_valid: bool = False,
        lidar_strength: int = 0,
        eng_phase: str = "IDLE",
        is_ready: bool = False,
        is_armed: bool = False,
    ) -> np.ndarray:
        """Kare uzerine BasketPresenter uzerinden kompakt sivil robotik tasarim dilinde HUD cizer."""
        from turret_basket.basket_manager import BasketStatus
        from turret_basket.presenter import BasketPresenter

        status = BasketStatus(
            cup_detected=cup_detected,
            bbox=bbox,
            confidence=confidence,
            distance_m=distance_m,
            err_pan_deg=err_pan_deg,
            err_tilt_deg=err_tilt_deg,
            is_locked=is_locked,
            firing=firing,
            is_estop=is_estop,
            lock_ratio=lock_ratio,
            speed_mps=speed_mps,
            tilt_offset_deg=tilt_offset_deg,
            center_px=center_px,
            lidar_valid=lidar_valid,
            lidar_strength=lidar_strength,
            eng_phase=eng_phase,
            is_ready=is_ready,
            is_armed=is_armed,
        )
        return BasketPresenter(self).render(frame=frame, status=status, fps=fps)
