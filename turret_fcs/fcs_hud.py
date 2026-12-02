"""
================================================================================
MODUL: BAS-USTU GOSTERGESI VE GRAFIK ARAYUZ (HEADS-UP DISPLAY / TURRET HUD)
================================================================================
Bu modul, askeri standartlarda taktik atis kontrol arayuzunu (MIL-STD HUD)
kamera goruntusunun uzerine dinamik katman olarak bindiren gorsel render motorudur.

GOSTERGE VE TELEMETRI BILESENLERI:
1. Taktik Nisangah (Combat Reticle): Duruma gore renk degistiren (Arama/Takip: Sari,
   Kilit ve Atesleme: Kirmizi) merkez hedefleme vizoru.
2. Dinamik Kilit Bari (Lock Stability Progress Bar): Hedef kilit penceresinde
   kaldikca 0 - 100% dolan gorsel atis hazirlik cubugu.
3. Analitik Isabet Olasiligi Gostergesi (Hit Probability %): Hedef acisal hatasina
   ve mesafesine gore hesaplanan anlik vurus kalitesi.
4. Balistik Onleme Ibre ve Oku (Lead Indicator Vector): Hedefin gelecekteki
   konumunu gosteren tahmin vizoru ve hedef yon oku.
5. Canli Telemetri Paneli: FPS, TF-Luna LiDAR mesafesi, sinyal gucu, acisal sapma,
   kontrol modu (P CONTROLLER / RL CONTROLLER) ve akilli devriye durumu.
================================================================================
"""

import cv2
import numpy as np

from turret_core.hud import (
    BaseHUD,
    draw_centered_footer,
    draw_corner_box as _core_draw_corner_box,
    draw_event_log_panel,
    draw_lock_bar as _core_draw_lock_bar,
    draw_mode_banner_box,
    format_lidar_signal,
)

from .config import CONFIG

# Isabet olasiligi renk esikleri (yuzde) ve LiDAR sinyal gucu etiket esikleri (SSOT: CONFIG.hud)
HIT_HIGH_PCT = CONFIG.hud.hit_high_pct
HIT_MID_PCT = CONFIG.hud.hit_mid_pct
SIGNAL_STRONG = CONFIG.hud.signal_strong
SIGNAL_MODERATE = CONFIG.hud.signal_moderate

# Merkez muharebe paneli statik asama tablosu: fire_stage -> (panel_color, lines)
_COMBAT_STAGE_SPEC = {
    "SETTLE": (
        (0, 215, 255),
        [("FIRE AUTHORIZED", 0.65, (0, 191, 255), 2), ("SETTLING AIM", 0.62, (0, 215, 255), 2)],
    ),
    "FIRING": (
        (0, 0, 255),
        [("FIRE AUTHORIZED", 0.65, (0, 0, 255), 2), ("SOLENOID RELEASE [SHOT AWAY]", 0.62, (0, 0, 255), 2)],
    ),
    "RECOVER": (
        (0, 255, 128),
        [("FIRE COMPLETE", 0.65, (0, 255, 128), 2), ("RECOVERING BORESIGHT", 0.62, (0, 255, 128), 2)],
    ),
}


class TurretHUD(BaseHUD):
    """
    Hedef kutusu etiketi, merkez nisangah, kilit dolum cizgisi,
    iyonlama (lead) oku, isabet olasiligi, merkez atis paneli ve atis sonrasi
    geri bildirim metinlerini cizer.
    """
    def __init__(self):
        super().__init__(max_logs=CONFIG.hud.max_event_logs)

    def log_event(self, msg, color=(200, 210, 220)):
        """Taktiksel HUD olay gunlugune yeni bir olay ekler (saat damgasi olmadan)."""
        super().log_event(msg, color=color, max_logs=CONFIG.hud.max_event_logs)

    @staticmethod
    def is_target_centered(center_x, center_y, x1, y1, x2, y2):
        """Optik merkez / vizor hedef kutusunun icinde mi kontrolu."""
        return (x1 <= center_x <= x2) and (y1 <= center_y <= y2)

    @staticmethod
    def get_box_label():
        """Hedef etiketi sadece TARGET."""
        return "TARGET"

    def draw_corner_box(self, img, x1, y1, x2, y2, color, length=18, thickness=2, label=None):
        """Hedef cercevesi."""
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
            label_scale=0.55,
            label_thickness=2,
        )

    def draw_grid_and_reticle(self, frame, center_x, center_y, reticle_color=(0, 255, 0)):
        """Merkez nisangah (kompakt taktik vizor)."""
        r_inner = 22
        r_outer = 30
        cv2.circle(frame, (center_x, center_y), r_inner, reticle_color, 2, cv2.LINE_AA)

        # Nisangah cizgileri
        cv2.line(frame, (center_x - r_outer, center_y), (center_x - r_inner, center_y), reticle_color, 2, cv2.LINE_AA)
        cv2.line(frame, (center_x + r_inner, center_y), (center_x + r_outer, center_y), reticle_color, 2, cv2.LINE_AA)
        cv2.line(frame, (center_x, center_y - r_outer), (center_x, center_y - r_inner), reticle_color, 2, cv2.LINE_AA)
        cv2.line(frame, (center_x, center_y + r_inner), (center_x, center_y + r_outer), reticle_color, 2, cv2.LINE_AA)

        cv2.circle(frame, (center_x, center_y), 2, reticle_color, -1)

    def draw_lock_bar(self, frame, center_x, center_y, lock_counter, max_frames, is_locked):
        """Kilitlenme dolum bari."""
        fill_ratio = min(1.0, max(0.0, lock_counter / float(max(1, max_frames))))
        bar_fill_color = (0, 0, 255) if is_locked else (0, 191, 255)
        _core_draw_lock_bar(
            frame,
            center_x,
            center_y,
            fill_ratio,
            bar_fill_color,
            bar_w=110,
            bar_h=10,
            y_offset=38,
            border_color=(180, 180, 180),
            border_thickness=2,
            pad=2,
        )

    def draw_tracking_line(self, frame, center_x, center_y, bx, by, color):
        """Merkez nisangah ile hedef merkezi arasindaki yon cizgisi."""
        center_x, center_y, bx, by = int(round(center_x)), int(round(center_y)), int(round(bx)), int(round(by))
        cv2.line(frame, (center_x, center_y), (bx, by), color, 1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), 3, color, -1)

    def draw_lead_indicator(self, frame, bx, by, pred_px, pred_py):
        """Hedef merkezinden onleme (lead) noktasina dogru olan vektor."""
        bx, by, pred_px, pred_py = int(round(bx)), int(round(by)), int(round(pred_px)), int(round(pred_py))
        cv2.line(frame, (bx, by), (pred_px, pred_py), (255, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(frame, (pred_px, pred_py), 4, (255, 0, 0), -1)
        cv2.putText(frame, "LEAD", (pred_px + 7, pred_py - 4), self.font, 0.38, (255, 0, 0), 1, cv2.LINE_AA)

    def draw_lock_quality(self, frame, center_x, center_y, quality_val):
        """Isabet olasiligi gostergesi."""
        if quality_val <= 0.0:
            return
        p_hit_pct = int(quality_val * 100) if quality_val <= 1.0 else int(quality_val)
        if p_hit_pct >= HIT_HIGH_PCT:
            q_color = (0, 0, 255)      # Kirmizi (Yuksek isabet / Kilit)
        elif p_hit_pct >= HIT_MID_PCT:
            q_color = (0, 191, 255)    # Amber (Orta isabet / Takip)
        else:
            q_color = (180, 180, 180)  # Gri (Dusuk isabet)

        text = f"HIT PROBABILITY: %{p_hit_pct}"
        font_scale = 0.48
        (t_w, _), _ = cv2.getTextSize(text, self.font, font_scale, 1)
        text_x = center_x - (t_w // 2)
        text_y = center_y + 64

        cv2.putText(
            frame,
            text,
            (text_x, text_y),
            self.font,
            font_scale,
            q_color,
            1,
            cv2.LINE_AA
        )

    def draw_combat_panel(self, frame, center_x, center_y, dist_cm, firing=False, ballistic_result=None,
                          fire_stage=None, spinup_progress=None, spinup_duration_s=None):
        """Kilit aninda acilan merkez atis paneli."""
        h, w, _ = frame.shape
        amber_color = (0, 191, 255)
        red_color = (0, 0, 255)

        if firing:
            line_y_offsets = [30, 58]
            panel_h = 72
            if fire_stage == "SPINUP" and spinup_progress is not None:
                panel_color = (0, 215, 255)
                spinup_total_ms = int((spinup_duration_s or CONFIG.flywheel.spinup_time_s) * 1000)
                ms_rem = max(0, int((1.0 - spinup_progress) * spinup_total_ms))
                lines = [
                    ("FIRE AUTHORIZED", 0.65, amber_color, 2),
                    (f"SPINUP & SLEW: {ms_rem:3d} ms", 0.65, (0, 215, 255), 2),
                ]
                line_y_offsets = [28, 54]
                panel_h = 78
            elif fire_stage in _COMBAT_STAGE_SPEC:
                panel_color, lines = _COMBAT_STAGE_SPEC[fire_stage]
            elif ballistic_result and ballistic_result[0]:
                res_text, res_color = ballistic_result
                panel_color = res_color
                lines = [("ENGAGEMENT COMPLETE", 0.65, (0, 255, 0), 2), (res_text, 0.65, res_color, 2)]
            else:
                panel_color = red_color
                lines = [("FIRE AUTHORIZED", 0.65, red_color, 2), ("ENGAGING TARGET", 0.65, red_color, 2)]
        else:
            panel_color = amber_color
            range_str = f"{dist_cm} cm" if dist_cm > 0 else "CALCULATING"
            lines = [
                ("TARGET LOCKED", 0.65, amber_color, 2),
                (f"RANGE: {range_str}", 0.55, (255, 255, 255), 2),
                ("AUTHORIZE FIRE? [Y/N]", 0.55, amber_color, 2),
            ]
            line_y_offsets = [28, 56, 82]
            panel_h = 94

        # Metne gore kutu genisligi
        max_text_w = 0
        for text, scale, _, thickness in lines:
            (t_w, _), _ = cv2.getTextSize(text, self.font, scale, thickness)
            if t_w > max_text_w:
                max_text_w = t_w

        padding_x = 24
        panel_w = max_text_w + (2 * padding_x)

        # Kutunun konumu
        px1 = center_x - (panel_w // 2)
        py1 = center_y + 115
        px2 = px1 + panel_w
        py2 = py1 + panel_h

        px1, py1 = max(0, px1), max(0, py1)
        px2, py2 = min(w, px2), min(h, py2)

        # Yari saydam arka plan
        roi = frame[py1:py2, px1:px2]
        if roi.size > 0:
            black_layer = np.zeros_like(roi)
            frame[py1:py2, px1:px2] = cv2.addWeighted(roi, 0.40, black_layer, 0.60, 0)

        cv2.rectangle(frame, (px1, py1), (px2, py2), panel_color, 2)

        # Spinup sirasinda minik ilerleme cubugu
        if firing and fire_stage == "SPINUP" and spinup_progress is not None:
            bar_w = int((panel_w - 24) * float(np.clip(spinup_progress, 0.0, 1.0)))
            cv2.rectangle(frame, (px1 + 12, py2 - 9), (px1 + 12 + bar_w, py2 - 4), (0, 215, 255), -1)

        # Metinleri ortala ve yaz
        for (text, scale, color, thickness), y_offset in zip(lines, line_y_offsets, strict=False):
            (t_w, _), _ = cv2.getTextSize(text, self.font, scale, thickness)
            x_pos = center_x - (t_w // 2)
            cv2.putText(frame, text, (x_pos, py1 + y_offset), self.font, scale, color, thickness, cv2.LINE_AA)

    def draw_telemetry(self, frame, fps, status_text, status_color,
                       angle_err_text, angle_err_color, dist_cm, strength,
                       target_detected=False, target_centered=False,
                       is_locked=False, firing=False, center_x=None, center_y=None,
                       ballistic_result=None, fire_stage=None, spinup_progress=None,
                       spinup_duration_s=None):
        """Sol ust telemetri paneli."""
        h, w, _ = frame.shape
        if center_x is None or center_y is None:
            center_x, center_y = w // 2, h // 2

        # Kilit varsa veya atis devredeyse merkez muharebe panelini ac
        if is_locked or firing:
            self.draw_combat_panel(
                frame, center_x, center_y, dist_cm,
                firing=firing, ballistic_result=ballistic_result,
                fire_stage=fire_stage, spinup_progress=spinup_progress,
                spinup_duration_s=spinup_duration_s,
            )
        else:
            # Menzil yazisi
            if not target_detected:
                dist_str = "RANGE: --"
            elif not target_centered:
                dist_str = "RANGE: ACQUIRING"
            else:
                if dist_cm > 0:
                    dist_str = (
                        f"RANGE: {dist_cm:3d} cm"
                        if dist_cm <= CONFIG.hud.max_display_range_cm
                        else "OUT OF RANGE"
                    )
                else:
                    dist_str = "RANGE: ERROR"

            # Sinyal yazisi
            sig_str = format_lidar_signal(
                strength,
                dist_cm > 0,
                strong_thresh=SIGNAL_STRONG,
                mod_thresh=SIGNAL_MODERATE,
            )

            status_line = status_text
            telemetry_line = f"{dist_str}   |   {sig_str}"
            text_color = (255, 255, 255) if target_detected else (190, 190, 190)

            # Hedef varken sari, devriyede ayni devriye yesili (0, 255, 0), bostayken gri cerceve
            is_patrol = status_line.startswith("PATROL")
            if is_patrol:
                box_border_color = (0, 255, 0)
                text_color = (0, 255, 0)
                angle_color = (0, 255, 0)
                telemetry_line = f"AIRSPACE SCAN: FIGURE-8 ({CONFIG.patrol.scan_period_sec:.1f}s)"
            elif target_detected:
                box_border_color = (0, 191, 255)
                angle_color = angle_err_color if angle_err_color is not None else (200, 210, 220)
            else:
                box_border_color = (90, 90, 90)
                angle_color = (200, 210, 220)

            title_scale = 0.52 if is_patrol else 0.55
            sub_scale = 0.48 if is_patrol else 0.50
            thick = 2

            # Metne gore panel genisligi (tum nihai satirlar belirlendikten sonra olculur)
            (w_status, _), _ = cv2.getTextSize(status_line, self.font, title_scale, thick)
            (w_telemetry, _), _ = cv2.getTextSize(telemetry_line, self.font, sub_scale, 1)
            (w_angle, _), _ = cv2.getTextSize(angle_err_text, self.font, sub_scale, 1)

            max_text_w = max(w_status, w_telemetry, w_angle)

            px1, py1 = 15, 46
            px2 = min(26 + max_text_w + 16, w - 10)
            py2 = min(py1 + 86, h)

            # Yari saydam arka plan
            roi = frame[py1:py2, px1:px2]
            if roi.size > 0:
                black_layer = np.zeros_like(roi)
                frame[py1:py2, px1:px2] = cv2.addWeighted(roi, 0.35, black_layer, 0.65, 0)

            cv2.rectangle(frame, (px1, py1), (px2, py2), box_border_color, 2)

            cv2.putText(frame, status_line, (26, py1 + 24), self.font, title_scale, status_color, thick, cv2.LINE_AA)
            cv2.putText(frame, telemetry_line, (26, py1 + 50), self.font, sub_scale, text_color, 1, cv2.LINE_AA)
            cv2.putText(frame, angle_err_text, (26, py1 + 72), self.font, sub_scale, angle_color, 1, cv2.LINE_AA)

        # Sag ust FPS parametresi (Takip ve devriyede aktif; kilit ve atis aninda gizlenir)
        if not (is_locked or firing):
            fps_text = f"FPS: {fps}"
            (fps_w, _), _ = cv2.getTextSize(fps_text, self.font, 0.50, 2)
            fps_color = (0, 255, 0) if fps >= CONFIG.hud.min_healthy_fps else (0, 165, 255)
            cv2.putText(frame, fps_text, (w - fps_w - 18, 26), self.font, 0.50, fps_color, 2, cv2.LINE_AA)

    def draw_mode_banner(
        self,
        frame,
        control_mode,
        patrol_enabled=False,
        is_locked=False,
        firing=False,
        vff_active=False,
    ):
        """
        Ust orta kontrol modu ve devriye durumu baslik banneri.
        Atis izni (is_locked=True) ve atis protokolunde (firing=True) otomatik olarak gizlenir.
        """
        if is_locked or firing:
            return

        if control_mode == "RL":
            mode_label = "RL CONTROLLER"
            mode_color = (0, 255, 128)
        else:
            mode_label = "P CONTROLLER (VFF ACTIVE)" if vff_active else "P CONTROLLER"
            mode_color = (0, 255, 255)

        if patrol_enabled:
            banner_text = f"[{mode_label}]  |  [PATROL: FIGURE-8]"
            banner_color = (0, 255, 0)
            banner_border = (0, 255, 0)
        else:
            banner_text = f"[{mode_label}]  |  [PATROL: OFF]"
            banner_color = mode_color
            banner_border = (90, 100, 110)

        draw_mode_banner_box(frame, banner_text, banner_color, banner_border, font=self.font)

    def draw_footer(self, frame, is_locked=False, firing=False, show_vff_toggle=False):
        """
        Alt operator kontrol lejandi.
        Atis protokolunde gizlenir; atis izni aninda kilit onay tuslarini gosterir.
        """
        if firing:
            return

        if is_locked:
            footer_text = "[Y] Authorize Fire  |  [N] Abort Lock  |  [SPACE] E-Stop"
        elif show_vff_toggle:
            footer_text = "[M] Mode (P/RL)  |  [F] Kalman FF (P)  |  [P] Patrol  |  [SPACE] E-Stop  |  [Y] Fire  |  [Q] Quit"
        else:
            footer_text = "[M] Mode (P/RL)  |  [P] Patrol  |  [SPACE] E-Stop  |  [Y] Fire  |  [Q] Quit"

        draw_centered_footer(frame, footer_text, (160, 170, 180), scale=0.42, font=self.font)

    def draw_event_log(self, frame, event_logs=None, max_lines=CONFIG.hud.default_event_lines, is_locked=False, firing=False):
        """
        Sol alt kosede terminaldeki sistem ve operator mesajlarini gosteren
        yari saydam taktiksel askeri olay gunlugu (Console Event Log).
        Atis izni (is_locked=True) ve atis protokolunde (firing=True) otomatik olarak gizlenir.
        """
        if is_locked or firing:
            return

        logs_to_draw = event_logs if event_logs is not None else self.event_logs
        draw_event_log_panel(frame, logs_to_draw, max_lines=max_lines, font=self.font)
