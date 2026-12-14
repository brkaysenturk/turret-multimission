"""
================================================================================
MODUL: BAS-USTU GOSTERGE SUNUCUSU (DART HUD PRESENTER)
================================================================================
Turret Dart ve Atis kontrol durumunu OpenCV gorsel katmanina (`DartHUD`)
aktaran yuksek seviyeli sunum motorudur (Presenter).
================================================================================
"""

import cv2
import numpy as np

from turret_dart.dart_manager import DartStatus
from turret_dart.config import CONFIG


class DartPresenter:
    """Dart HUD katmanlarini sivil robotik hiyerarsisine gore kare uzerine cizen sunucu."""

    def __init__(self, hud):
        self.hud = hud

    def render(
        self,
        frame: np.ndarray,
        status: DartStatus,
        fps: float = 30.0,
        show_wind: bool = False,
        moving_mode: bool = False,
    ) -> np.ndarray:
        """Kare uzerine dengeli sivil robotik tasarim dilinde HUD cizer."""
        out = frame.copy()
        h, w = out.shape[:2]
        cx, cy = w // 2, h // 2

        eng_phase = getattr(status, "eng_phase", "IDLE")
        is_ready = bool(getattr(status, "is_ready", False))
        is_armed = bool(getattr(status, "is_armed", False))

        if status.is_estop:
            status_text = "EMERGENCY STOP"
            status_color = self.hud.C_RED
        elif eng_phase == "FIRING":
            status_text = "FIRING DART"
            status_color = self.hud.C_AMBER
        elif eng_phase == "RECOVER":
            status_text = "RECOVERING"
            status_color = self.hud.C_CYAN
        elif eng_phase == "ARMED" or is_armed:
            status_text = "ARMED"
            status_color = self.hud.C_AMBER
        elif eng_phase == "READY" or is_ready:
            status_text = "READY (FLYWHEEL OFF)"
            status_color = self.hud.C_GREEN
        elif eng_phase == "PRE_AIM":
            status_text = "PRE-AIMING"
            status_color = self.hud.C_CYAN
        elif status.firing:
            status_text = "FIRING DART"
            status_color = self.hud.C_AMBER
        elif status.is_locked:
            status_text = f"{status.target_label} LOCKED"
            status_color = self.hud.C_GREEN
        elif status.board_detected:
            status_text = f"ALIGNING {status.target_label}"
            status_color = self.hud.C_AMBER
        else:
            status_text = "SEARCHING"
            status_color = (0, 255, 0)

        # Dart tahtasi cercevesi ve secilen hedef dilim nisangahi
        if status.board_detected and status.bbox and not status.is_estop:
            x1, y1, x2, y2 = status.bbox
            if getattr(status, "center_px", None) and status.center_px[0] > 0:
                bx, by = status.center_px
            else:
                bx = (x1 + x2) // 2
                by = int(round(y1 + (y2 - y1) * CONFIG.board.aim_center_ratio))

            box_color = self.hud.C_GREEN if (status.is_locked or is_ready) else self.hud.C_AMBER
            self.hud.draw_corner_box(
                out,
                x1,
                y1,
                x2,
                y2,
                box_color,
                length=18,
                thickness=2,
                label=f"DARTBOARD [{status.target_label}]",
            )

            # Secilen hedef dilim isaretcisi (cyan arti)
            cv2.line(out, (bx - 7, by), (bx + 7, by), self.hud.C_CYAN, 1, cv2.LINE_AA)
            cv2.line(out, (bx, by - 7), (bx, by + 7), self.hud.C_CYAN, 1, cv2.LINE_AA)
            if not status.is_locked and not is_ready and not status.firing:
                cv2.line(out, (cx, cy), (bx, by), (90, 100, 110), 1, cv2.LINE_AA)
                cv2.circle(out, (bx, by), 4, box_color, -1)

        # Merkez nisangah ve kilit dolum bari
        reticle_color = (
            self.hud.C_RED
            if status.is_estop
            else (self.hud.C_GREEN if (status.is_locked or is_ready) else (self.hud.C_AMBER if status.board_detected else (0, 255, 0)))
        )
        self.hud.draw_reticle(out, cx, cy, reticle_color)
        if status.board_detected and not status.is_estop:
            self.hud.draw_lock_bar(out, cx, cy, status.lock_ratio, status.is_locked or is_ready)

        show_combat = (status.is_locked or is_ready or status.firing) and not status.is_estop

        # Kilitli/on-konumlu/atis aninda dis panelleri gizle
        if not (status.is_locked or is_ready or status.firing):
            self.hud.draw_mode_banner(out, is_locked=status.is_locked, firing=status.firing, is_ready=is_ready)

            self.hud.draw_telemetry(
                out,
                status_text=status_text,
                status_color=status_color,
                dist_m=status.distance_m,
                err_pan=status.err_pan_deg,
                err_tilt=status.err_tilt_deg,
                target_detected=status.board_detected and not status.is_estop,
                target_label=status.target_label,
                wind_mps=status.wind_mps,
                pan_trim_deg=status.pan_trim_deg,
                tilt_trim_deg=status.tilt_trim_deg,
                lidar_valid=getattr(status, "lidar_valid", False),
                lidar_strength=getattr(status, "lidar_strength", 0),
                is_estop=status.is_estop,
                show_wind=show_wind,
            )

            fps_text = f"FPS: {int(round(fps))}"
            (fps_w, _), _ = cv2.getTextSize(fps_text, self.hud.font, 0.50, 2)
            fps_color = (0, 255, 0) if fps >= 25.0 else (0, 165, 255)
            cv2.putText(out, fps_text, (w - fps_w - 18, 26), self.hud.font, 0.50, fps_color, 2, cv2.LINE_AA)

            self.hud.draw_scoreboard(out)
            self.hud.draw_event_log(
                out,
                max_lines=4,
                is_locked=status.is_locked,
                firing=status.firing,
                is_ready=is_ready,
            )

        if show_combat:
            self.hud.draw_combat_panel(
                out,
                cx=cx,
                cy=cy,
                dist_m=status.distance_m,
                speed_mps=status.speed_mps,
                tilt_offset_deg=status.tilt_offset_deg,
                firing=status.firing,
                target_label=status.target_label,
                wind_mps=status.wind_mps,
                pan_trim_deg=status.pan_trim_deg,
                show_wind=show_wind,
                eng_phase=eng_phase,
                is_ready=is_ready,
                is_armed=is_armed,
                moving_mode=moving_mode,
            )

        if getattr(self.hud, "target_input_active", False):
            self.hud.draw_target_input_overlay(out)

        self.hud.draw_footer(
            out,
            is_locked=status.is_locked,
            firing=status.firing,
            is_estop=status.is_estop,
            show_wind=show_wind,
            is_ready=is_ready,
        )
        return out
