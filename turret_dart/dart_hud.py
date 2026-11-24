"""
================================================================================
DART CHALLENGE: MODERN BAS-USTU GOSTERGESI (DART HUD) - KOMPAKT TASARIM
================================================================================
turret_fcs ve turret_basket tasarim diline tam uyumlu kompakt sivil robotik HUD:
- Sol Ust: STATUS, menzil ve nisan hatasi
- Ust Orta: [RL CONTROLLER] banneri
- Sag Ust: FPS gostergesi ve DART SCOREBOARD (Toplam Puan & Bullseye Sayaci)
- Merkez: Bullseye vizoru, kilit dolum bari ve atis paneli
- Sol Alt: Kompakt EVENT LOG
- Alt Bar: Operator kontrol tuslari
================================================================================
"""

from typing import Optional, Tuple, Union
import cv2
import numpy as np


class DartHUD:
    """Dart Challenge sivil robotik bas-ustu gosterge motoru."""

    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        self.C_WHITE = (255, 255, 255)
        self.C_GRAY = (170, 175, 180)
        self.C_DARK_BORDER = (70, 80, 90)
        self.C_AMBER = (0, 191, 255)
        self.C_GREEN = (0, 255, 128)
        self.C_CYAN = (255, 215, 0)
        self.C_RED = (0, 60, 255)

        # Dartboard Skor Istatistikleri
        self.total_shots = 0
        self.total_bullseyes = 0
        self.total_score = 0
        self.last_shot_result = "STANDBY"
        self.last_shot_color = self.C_GRAY

        self.event_logs = []
        self.target_input_active = False
        self.target_input_buffer = ""

    def log_event(self, msg: str, color: Tuple[int, int, int] = (200, 210, 220)):
        """HUD olay gunlugune yeni bir olay ekler."""
        clean_msg = msg.strip().replace("\n", " ")
        self.event_logs.append((clean_msg, color))
        if len(self.event_logs) > 8:
            self.event_logs.pop(0)

    def record_shot(self, score: Union[int, bool], ring_name: str = "BULLSEYE"):
        """Atis sonucunu ve puanini skor tablosuna kaydeder."""
        self.total_shots += 1
        if isinstance(score, bool):
            pts = 50 if score else 0
            ring = "BULLSEYE" if score else "MISS"
        else:
            pts = int(score)
            ring = str(ring_name)

        self.total_score += pts
        if ring in ("BULLSEYE", "BULL"):
            self.total_bullseyes += 1
            self.last_shot_result = f"BULLSEYE! (+{pts})"
            self.last_shot_color = self.C_GREEN
        elif pts > 0:
            self.last_shot_result = f"{ring} (+{pts})"
            self.last_shot_color = self.C_GREEN if pts >= 40 else self.C_CYAN
        else:
            self.last_shot_result = "MISSED (0)"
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
        """Hedef cercevesi (ince kose cizgileri)."""
        x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness)
        cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness)
        cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness)
        cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness)
        cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness)
        cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness)
        cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness)
        cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness)

        if label:
            cv2.putText(img, label, (x1, max(16, y1 - 6)), self.font, 0.40, color, 1, cv2.LINE_AA)

    def draw_reticle(self, frame: np.ndarray, cx: int, cy: int, color: Tuple[int, int, int]):
        """Merkez bullseye nisangah vizoru."""
        cv2.circle(frame, (cx, cy), 10, color, 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 1, color, -1, cv2.LINE_AA)

    def draw_lock_bar(self, frame: np.ndarray, cx: int, cy: int, lock_ratio: float, is_locked: bool):
        """Hizalanma dolum bari."""
        bar_w, bar_h = 70, 5
        bar_x = cx - (bar_w // 2)
        bar_y = cy + 18

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 100, 110), 1)
        fill_w = int((bar_w - 2) * np.clip(lock_ratio, 0.0, 1.0))
        if fill_w > 0:
            fill_color = self.C_GREEN if is_locked else self.C_AMBER
            cv2.rectangle(frame, (bar_x + 1, bar_y + 1), (bar_x + 1 + fill_w, bar_y + bar_h - 1), fill_color, -1)

    def draw_mode_banner(self, frame: np.ndarray, is_locked: bool = False, firing: bool = False):
        """Ust orta kontrol modu baslik banneri: [RL CONTROLLER]."""
        if is_locked or firing:
            return

        h, w, _ = frame.shape
        cx = w // 2
        banner_text = "[RL CONTROLLER]"
        banner_color = self.C_GREEN
        banner_border = (70, 80, 90)

        (b_w, _), _ = cv2.getTextSize(banner_text, self.font, 0.56, 2)
        banner_x = max(10, cx - (b_w // 2))

        pad_x, pad_y = 12, 5
        bx1, by1 = max(0, banner_x - pad_x), max(0, 26 - 16 - pad_y)
        bx2, by2 = min(w, banner_x + b_w + pad_x), min(h, 26 + pad_y)
        roi_b = frame[by1:by2, bx1:bx2]
        if roi_b.size > 0:
            black_b = np.zeros_like(roi_b)
            frame[by1:by2, bx1:bx2] = cv2.addWeighted(roi_b, 0.30, black_b, 0.70, 0)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), banner_border, 1)

        cv2.putText(frame, banner_text, (banner_x, 26), self.font, 0.56, banner_color, 2, cv2.LINE_AA)

    def draw_scoreboard(self, frame: np.ndarray):
        """Sag ust kosede kompakt Dart Skor Tablosunu cizer."""
        h, w, _ = frame.shape
        lines = [
            (f"SCORE: {self.total_score} PTS", 0.46, self.C_CYAN, 1),
            (f"BULLSEYE: {self.total_bullseyes} / {self.total_shots}", 0.38, self.C_WHITE, 1),
            (f"LAST: {self.last_shot_result}", 0.36, self.last_shot_color, 1),
        ]
        max_w = 140
        for txt, scale, _, thick in lines:
            (tw, _), _ = cv2.getTextSize(txt, self.font, scale, thick)
            if tw > max_w:
                max_w = tw

        px2 = w - 15
        px1 = max(0, px2 - max_w - 20)
        py1 = 42
        py2 = min(h, py1 + 68)

        roi = frame[py1:py2, px1:px2]
        if roi.size > 0:
            black_layer = np.zeros_like(roi)
            frame[py1:py2, px1:px2] = cv2.addWeighted(roi, 0.35, black_layer, 0.65, 0)
        cv2.rectangle(frame, (px1, py1), (px2, py2), self.C_DARK_BORDER, 1)

        curr_y = py1 + 19
        for txt, scale, color, thick in lines:
            cv2.putText(frame, txt, (px1 + 10, curr_y), self.font, scale, color, thick, cv2.LINE_AA)
            curr_y += 20

    def draw_combat_panel(
        self,
        frame: np.ndarray,
        cx: int,
        cy: int,
        dist_m: float,
        speed_mps: float,
        tilt_offset_deg: float,
        firing: bool = False,
        target_label: str = "BULL",
        wind_mps: float = 0.0,
        pan_trim_deg: float = 0.0,
        show_wind: bool = False,
    ):
        """Hedefe kitlendikten sonra acilan merkez Atis Izni ve Balistik Parametreleri paneli."""
        h, w, _ = frame.shape
        panel_color = self.C_GREEN if not firing else self.C_AMBER

        dist_cm = int(round(dist_m * 100.0)) if dist_m > 0.05 else 0
        dist_str = f"{dist_cm} cm" if dist_cm > 0 else "-- cm"
        speed_str = f"{speed_mps:.1f} m/s"
        tilt_str = f"{tilt_offset_deg:+.1f} deg ELEVATION"

        if firing:
            lines = [
                (f"FIRING DART -> {target_label}...", 0.46, self.C_AMBER, 1),
                (f"SPEED: {speed_str}   |   DIST: {dist_str}", 0.38, self.C_WHITE, 1),
                (f"PITCH: {tilt_str}", 0.36, self.C_CYAN, 1),
            ]
        else:
            lines = [
                (f"TARGET [{target_label}] ALIGNED - READY TO THROW", 0.44, self.C_GREEN, 1),
                (f"DIST: {dist_str}   |   SPEED: {speed_str}", 0.38, self.C_WHITE, 1),
                (f"PITCH: {tilt_str}", 0.36, self.C_CYAN, 1),
            ]
            if show_wind:
                wind_str = f"WIND: {wind_mps:+.1f} m/s"
                if abs(pan_trim_deg) >= 0.1:
                    wind_str += f" (TRIM {pan_trim_deg:+.1f} deg)"
                lines.append((wind_str, 0.35, self.C_AMBER if abs(wind_mps) > 1e-3 else self.C_GRAY, 1))
            elif abs(pan_trim_deg) >= 0.1:
                lines.append((f"ILC PAN TRIM: {pan_trim_deg:+.1f} deg", 0.35, self.C_CYAN, 1))
            lines.append(("[Y] FIRE DART   |   [N] CANCEL", 0.36, self.C_AMBER, 1))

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
        target_label: str = "BULL",
        wind_mps: float = 0.0,
        pan_trim_deg: float = 0.0,
        tilt_trim_deg: float = 0.0,
        lidar_valid: bool = False,
        lidar_strength: int = 0,
        is_estop: bool = False,
        show_wind: bool = False,
    ):
        """Sol ust durum ve telemetri paneli (Turret FCS ile uyumlu menzil ve renk mantigi)."""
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

        challenge_line = (
            f"TGT: {target_label}  |  WIND: {wind_mps:+.1f} m/s"
            if show_wind
            else f"TARGET: {target_label}"
        )
        trim_line = f"2D TRIM: PAN {pan_trim_deg:+.1f} / TILT {tilt_trim_deg:+.1f} deg"

        title_scale = 0.55
        sub_scale = 0.46
        thick = 2

        (w_status, _), _ = cv2.getTextSize(status_line, self.font, title_scale, thick)
        (w_telemetry, _), _ = cv2.getTextSize(telemetry_line, self.font, sub_scale, 1)
        (w_angle, _), _ = cv2.getTextSize(angle_err_text, self.font, sub_scale, 1)
        (w_chal, _), _ = cv2.getTextSize(challenge_line, self.font, 0.43, 1)
        (w_trim, _), _ = cv2.getTextSize(trim_line, self.font, 0.40, 1)

        max_text_w = max(w_status, w_telemetry, w_angle, w_chal, w_trim)

        px1, py1 = 15, 46
        px2 = min(px1 + max_text_w + 24, w)
        py2 = min(py1 + 124, h)

        roi = frame[py1:py2, px1:px2]
        if roi.size > 0:
            black_layer = np.zeros_like(roi)
            frame[py1:py2, px1:px2] = cv2.addWeighted(roi, 0.35, black_layer, 0.65, 0)

        box_border_color = (0, 191, 255) if target_detected else (90, 90, 90)
        text_color = (255, 255, 255) if target_detected else (190, 190, 190)
        chal_color = self.C_AMBER if (show_wind and abs(wind_mps) > 1e-3) else self.C_CYAN

        cv2.rectangle(frame, (px1, py1), (px2, py2), box_border_color, 2)

        cv2.putText(frame, status_line, (26, py1 + 24), self.font, title_scale, status_color, thick, cv2.LINE_AA)
        cv2.putText(frame, telemetry_line, (26, py1 + 48), self.font, sub_scale, text_color, 1, cv2.LINE_AA)
        cv2.putText(frame, angle_err_text, (26, py1 + 70), self.font, sub_scale, angle_color, 1, cv2.LINE_AA)
        cv2.putText(frame, challenge_line, (26, py1 + 92), self.font, 0.43, chal_color, 1, cv2.LINE_AA)
        cv2.putText(frame, trim_line, (26, py1 + 112), self.font, 0.40, (180, 190, 200), 1, cv2.LINE_AA)

    def draw_event_log(self, frame: np.ndarray, max_lines: int = 4, is_locked: bool = False, firing: bool = False):
        """Sol alt kosede EVENT LOG kutusu."""
        if is_locked or firing or not self.event_logs:
            return

        display_logs = self.event_logs[-max_lines:]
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
            (tw, _), _ = cv2.getTextSize(txt, self.font, 0.38, 1)
            if tw > max_txt_w:
                max_txt_w = tw

        px2 = min(w - 20, px1 + max_txt_w + 24)
        px1, py1 = max(0, px1), max(0, py1)
        px2, py2 = min(w, px2), min(h, py2)

        roi = frame[py1:py2, px1:px2]
        if roi.size > 0:
            black_layer = np.zeros_like(roi)
            frame[py1:py2, px1:px2] = cv2.addWeighted(roi, 0.25, black_layer, 0.75, 0)

        cv2.rectangle(frame, (px1, py1), (px2, py2), (75, 85, 95), 1)
        cv2.putText(frame, "EVENT LOG", (px1 + 10, py1 + 14), self.font, 0.36, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (px1 + 8, py1 + 18), (px2 - 8, py1 + 18), (55, 65, 75), 1)

        curr_y = py1 + 18 + line_height
        for item in display_logs:
            if isinstance(item, (list, tuple)):
                full_text = str(item[0])
                color = item[1] if len(item) > 1 else (200, 210, 220)
            else:
                color = (200, 210, 220)
                full_text = str(item)
            cv2.putText(frame, full_text, (px1 + 10, curr_y - 3), self.font, 0.38, color, 1, cv2.LINE_AA)
            curr_y += line_height

    def draw_target_input_overlay(self, frame: np.ndarray):
        """Bloklamayan klavye hedef giris kutusunu cizer."""
        if not self.target_input_active:
            return

        h, w, _ = frame.shape
        cx, cy = w // 2, max(90, h // 2 - 40)
        prompt_line = f"TARGET INPUT: {self.target_input_buffer}_"
        hint_line = "[ENTER] APPLY   |   [ESC] CANCEL   |   [SPACE] E-STOP"

        (pw, _), _ = cv2.getTextSize(prompt_line, self.font, 0.56, 2)
        (hw, _), _ = cv2.getTextSize(hint_line, self.font, 0.36, 1)
        box_w = max(pw, hw, 320) + 32
        box_h = 64

        px1 = max(0, cx - box_w // 2)
        py1 = max(0, cy - box_h // 2)
        px2 = min(w, px1 + box_w)
        py2 = min(h, py1 + box_h)

        roi = frame[py1:py2, px1:px2]
        if roi.size > 0:
            black_layer = np.zeros_like(roi)
            frame[py1:py2, px1:px2] = cv2.addWeighted(roi, 0.20, black_layer, 0.80, 0)
        cv2.rectangle(frame, (px1, py1), (px2, py2), self.C_CYAN, 2)

        cv2.putText(frame, prompt_line, (cx - pw // 2, py1 + 28), self.font, 0.56, self.C_CYAN, 2, cv2.LINE_AA)
        cv2.putText(frame, hint_line, (cx - hw // 2, py1 + 50), self.font, 0.36, self.C_GRAY, 1, cv2.LINE_AA)

    def draw_footer(
        self,
        frame: np.ndarray,
        is_locked: bool = False,
        firing: bool = False,
        is_estop: bool = False,
        show_wind: bool = False,
    ):
        """Alt operator kontrol lejandi."""
        if firing:
            return

        h, w, _ = frame.shape
        cx = w // 2

        if is_estop:
            footer_text = "[SPACE] RESUME SYSTEM  |  [Q / ESC] QUIT"
            footer_color = self.C_RED
        elif is_locked:
            footer_text = (
                "[Y] Fire | [N] Cancel | [1-6/T] Target | [W/X/Z] Wind | [SPACE] Stop | [Q] Quit"
                if show_wind
                else "[Y] Fire | [N] Cancel | [1-6/T] Target | [SPACE] Stop | [Q] Quit"
            )
            footer_color = (150, 160, 170)
        else:
            footer_text = (
                "[1-6/T] Target | [W/X/Z] Wind | [Y] Fire | [SPACE] Stop | [Q / ESC] Quit"
                if show_wind
                else "[1-6/T] Target | [Y] Fire | [SPACE] Stop | [Q / ESC] Quit"
            )
            footer_color = (160, 170, 180)

        (f_w, _), _ = cv2.getTextSize(footer_text, self.font, 0.38, 1)
        cv2.putText(
            frame,
            footer_text,
            (max(8, cx - f_w // 2), h - 14),
            self.font,
            0.38,
            footer_color,
            1,
            cv2.LINE_AA,
        )

    def render(
        self,
        frame: np.ndarray,
        board_detected: bool = False,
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
        speed_mps: float = 8.5,
        tilt_offset_deg: float = 2.0,
        center_px: Optional[Tuple[int, int]] = None,
        target_label: str = "BULL",
        wind_mps: float = 0.0,
        pan_trim_deg: float = 0.0,
        tilt_trim_deg: float = 0.0,
        lidar_valid: bool = False,
        lidar_strength: int = 0,
        show_wind: bool = False,
    ) -> np.ndarray:
        """Kare uzerine DartPresenter uzerinden HUD cizer."""
        from turret_dart.dart_manager import DartStatus
        from turret_dart.presenter import DartPresenter

        status = DartStatus(
            board_detected=board_detected,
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
            last_score=0,
            total_score=self.total_score,
            last_ring=self.last_shot_result,
            target_label=target_label,
            wind_mps=wind_mps,
            pan_trim_deg=pan_trim_deg,
            tilt_trim_deg=tilt_trim_deg,
            lidar_valid=lidar_valid,
            lidar_strength=lidar_strength,
        )
        return DartPresenter(self).render(frame=frame, status=status, fps=fps, show_wind=show_wind)
