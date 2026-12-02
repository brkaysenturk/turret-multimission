#!/usr/bin/env python3
"""
================================================================================
MODUL: TEK SEFERLIK DONANIM OPTIK VE DINAMIK KALIBRASYON ARACI
================================================================================
Fiziksel taret (STM32 + Logitech C270 + TF-Luna) uzerinde tek kosumda ve tek CSV
dosyasinda asagidaki gercek donanim parametrelerini olcer ve raporlar:

  1. Statik Optik Backlash ve Servo Deadband (Pan ve Tilt ayri ayri)
  2. Uctan Uca Optik Tasima Gecikmesi (system_latency_s / ego_delay_frames)
  3. Gercek Servo Zaman Sabiti (tau_pan, tau_tilt_up, tau_tilt_down) ve
     Asimetrik Maksimum Hiz (deg/s)
  4. Statik Ortamda Optik Takip Gurultusu (px), Gercek FPS/dt ve TF-Luna Ofseti

Kullanim:
  Canli kalibrasyon:
    python analysis/turret_fcs/system/python/hardware_optical_calibration.py --wall-dist 2.00

  Mevcut CSV'yi yeniden analiz etme:
    python analysis/turret_fcs/system/python/hardware_optical_calibration.py --analyze <csv_yolu>
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from scipy.optimize import curve_fit

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_fcs.camera_thread import CameraThread
from turret_fcs.config import CONFIG
from turret_fcs.fcs_comm import FCSCommunicator
from turret_fcs.protocol import STATE_ESTOP, STATE_TRACKING
from turret_fcs.rl.sysid_profile import DEFAULT_SYSID_PROFILE_PATH, save_sysid_profile

DEFAULT_LOG_DIR = PROJECT_ROOT / "logs" / "turret_fcs" / "calibration"

CSV_COLUMNS = [
    "t_mono_s",
    "frame_id",
    "phase",
    "sub_id",
    "axis",
    "direction",
    "target_pan_deg",
    "target_tilt_deg",
    "cmd_d_pan_deg",
    "cmd_d_tilt_deg",
    "cmd_t_mono_s",
    "servo_pan_deg",
    "servo_tilt_deg",
    "cx_px",
    "cy_px",
    "match_score",
    "luna_dist_cm",
    "luna_strength",
    "frame_w",
    "frame_h",
    "wall_dist_m",
]


@dataclass(frozen=True)
class TrackResult:
    """Tek karelik sablon takip sonucu."""

    cx: float
    cy: float
    score: float
    found: bool


class TemplateMarkTracker:
    """
    Duvar uzerindeki siyah elektrik bandi '+' veya kare isaretini
    kaymasiz (zero-drift) ve alt-piksel hassasiyetle takip eden sablon izleyici.
    """

    def __init__(self, search_radius_px: int = 140, min_score: float = 0.55) -> None:
        self.search_radius_px = int(search_radius_px)
        self.min_score = float(min_score)
        self.template: Optional[np.ndarray] = None
        self.tmpl_w: int = 0
        self.tmpl_h: int = 0
        self.last_cx: float = 0.0
        self.last_cy: float = 0.0

    @property
    def is_initialized(self) -> bool:
        return self.template is not None

    def reset(self) -> None:
        self.template = None
        self.tmpl_w = 0
        self.tmpl_h = 0

    def initialize(self, gray_frame: np.ndarray, roi_xywh: tuple[int, int, int, int]) -> None:
        """Verilen (x, y, w, h) ROI kutusundan referans sablonu cikartir."""
        if gray_frame.ndim != 2:
            raise ValueError("gray_frame tek kanalli gri goruntu olmalidir.")
        fh, fw = gray_frame.shape
        x, y, w, h = (int(v) for v in roi_xywh)
        x = max(0, min(fw - 16, x))
        y = max(0, min(fh - 16, y))
        w = max(16, min(fw - x, w))
        h = max(16, min(fh - y, h))

        self.template = gray_frame[y : y + h, x : x + w].copy()
        self.tmpl_w = w
        self.tmpl_h = h
        self.last_cx = x + (w - 1) * 0.5
        self.last_cy = y + (h - 1) * 0.5

    @staticmethod
    def _subpixel_peak_1d(v_prev: float, v_curr: float, v_next: float) -> float:
        denom = v_prev - 2.0 * v_curr + v_next
        if abs(denom) < 1e-9:
            return 0.0
        delta = 0.5 * (v_prev - v_next) / denom
        return max(-0.5, min(0.5, float(delta)))

    def _match_in_region(
        self,
        gray_frame: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
    ) -> tuple[float, float, float]:
        region = gray_frame[y0:y1, x0:x1]
        res = cv2.matchTemplate(region, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        mx, my = int(max_loc[0]), int(max_loc[1])
        rh, rw = res.shape

        dx_sub = 0.0
        dy_sub = 0.0
        if 1 <= mx <= rw - 2:
            dx_sub = self._subpixel_peak_1d(
                float(res[my, mx - 1]),
                float(res[my, mx]),
                float(res[my, mx + 1]),
            )
        if 1 <= my <= rh - 2:
            dy_sub = self._subpixel_peak_1d(
                float(res[my - 1, mx]),
                float(res[my, mx]),
                float(res[my + 1, mx]),
            )

        cx = float(x0 + mx) + dx_sub + (self.tmpl_w - 1) * 0.5
        cy = float(y0 + my) + dy_sub + (self.tmpl_h - 1) * 0.5
        return cx, cy, float(max_val)

    def update(self, gray_frame: np.ndarray) -> TrackResult:
        """Gri kare uzerinde sablonun yeni alt-piksel merkezini bulur."""
        if self.template is None:
            raise RuntimeError("Tracker henuz ilklendirilmedi.")
        fh, fw = gray_frame.shape

        half_w = self.tmpl_w * 0.5
        half_h = self.tmpl_h * 0.5
        wx0 = max(0, int(math.floor(self.last_cx - half_w - self.search_radius_px)))
        wy0 = max(0, int(math.floor(self.last_cy - half_h - self.search_radius_px)))
        wx1 = min(fw, int(math.ceil(self.last_cx + half_w + self.search_radius_px)))
        wy1 = min(fh, int(math.ceil(self.last_cy + half_h + self.search_radius_px)))

        if (wx1 - wx0) >= self.tmpl_w and (wy1 - wy0) >= self.tmpl_h:
            cx, cy, score = self._match_in_region(gray_frame, wx0, wy0, wx1, wy1)
        else:
            cx, cy, score = self._match_in_region(gray_frame, 0, 0, fw, fh)

        if score < 0.70 and (wx0 > 0 or wy0 > 0 or wx1 < fw or wy1 < fh):
            full_cx, full_cy, full_score = self._match_in_region(gray_frame, 0, 0, fw, fh)
            if full_score > score:
                cx, cy, score = full_cx, full_cy, full_score

        found = bool(score >= self.min_score)
        if found:
            self.last_cx = cx
            self.last_cy = cy
        return TrackResult(cx=cx, cy=cy, score=score, found=found)


def compute_monotonic_step(
    current_deg: Optional[float],
    target_deg: float,
    direction: int,
    max_step_deg: float = 0.50,
    tol_deg: float = 0.06,
) -> float:
    """
    Backlash olcumunde yonu asla terslemeden hedef aciya dogru tek yonlu adim uretir.
    direction: +1 (artarak hedefe yaklas), -1 (azalarak hedefe yaklas).
    """
    if direction not in (-1, 1):
        raise ValueError("direction +1 veya -1 olmalidir.")
    if current_deg is None:
        return 0.0
    diff = float(target_deg) - float(current_deg)
    if direction > 0:
        if diff <= tol_deg:
            return 0.0
        return float(min(max_step_deg, diff))
    if diff >= -tol_deg:
        return 0.0
    return float(max(-max_step_deg, diff))


def compute_safe_approach_amplitudes(
    roi_cx: float,
    roi_cy: float,
    frame_w: int,
    frame_h: int,
    fx: float,
    fy: float,
    requested_pan_deg: float = 10.0,
    requested_tilt_deg: float = 10.0,
    margin_px: float = 45.0,
) -> tuple[float, float]:
    """
    Secilen hedefin tepe sapmada kadrajdan cikmamasi icin guvenli Pan/Tilt
    yaklasim genliklerini hesaplar.
    """
    avail_x = min(max(0.0, roi_cx - margin_px), max(0.0, (frame_w - 1.0 - margin_px) - roi_cx))
    avail_y = min(max(0.0, roi_cy - margin_px), max(0.0, (frame_h - 1.0 - margin_px) - roi_cy))

    max_pan_deg = math.degrees(math.atan(avail_x / max(1.0, fx)))
    max_tilt_deg = math.degrees(math.atan(avail_y / max(1.0, fy)))

    safe_pan = max(0.5, min(float(requested_pan_deg), max_pan_deg))
    safe_tilt = max(0.5, min(float(requested_tilt_deg), max_tilt_deg))
    return round(safe_pan, 2), round(safe_tilt, 2)


def generate_sysid_excitation_deltas(
    amp_deg: float,
    fps: float = 30.0,
    duration_s: float = 14.0,
    max_step_deg: float = 1.35,
    seed: int = 2026,
) -> list[float]:
    """
    Sistem tanilama (SYSID_EXCITE) icin belirlenimci (deterministic) coklu uyartim
    delta dizisi uretir:
      1. Coklu sinus (multi-sine / Schroeder fazi)
      2. Coklu genlik basamaklari ve yon degistirmeler
      3. PRBS mikro-terslemeler ve 0.0 dereceye yumusak donus
    Her adim [-max_step_deg, +max_step_deg] icinde ve toplam aci [-0.85*amp_deg, +0.85*amp_deg]
    icinde tutulur.
    """
    rate_hz = max(5.0, float(fps))
    dt = 1.0 / rate_hz
    total_steps = max(30, int(round(max(2.0, float(duration_s)) * rate_hz)))
    safe_lim = max(0.4, 0.85 * abs(float(amp_deg)))
    step_cap = max(0.10, float(max_step_deg))

    n_sine = max(10, int(round(total_steps * (5.5 / 14.0))))
    n_steps = max(10, int(round(total_steps * (5.0 / 14.0))))
    n_ramp = max(6, int(round(total_steps * (1.0 / 14.0))))
    n_prbs = max(6, total_steps - n_sine - n_steps - n_ramp)

    targets: list[float] = []

    # Segment 1: Schroeder-benzeri coklu sinus (0.25, 0.65, 1.35, 2.40 Hz)
    freqs = (0.25, 0.65, 1.35, 2.40)
    phases = (0.0, 0.85, 2.10, 3.65)
    weights = (0.42, 0.28, 0.18, 0.12)
    sine_amp = 0.70 * safe_lim
    for k in range(n_sine):
        t_k = k * dt
        val = sum(w * math.sin(2.0 * math.pi * f * t_k + ph) for f, ph, w in zip(freqs, phases, weights, strict=True))
        # Baslangic ve bitisi yumusat
        env = min(1.0, (k + 1) / max(4.0, 0.25 * rate_hz), (n_sine - k) / max(4.0, 0.25 * rate_hz))
        targets.append(float(max(-safe_lim, min(safe_lim, sine_amp * env * val))))

    # Segment 2: Coklu genlik basamaklari ve yon degistirmeler
    raw_levels = (0.5, -1.0, 2.0, -2.5, 1.2, -2.2, 3.0, -3.0, 1.5, -1.5, 0.8, -0.8, 0.0)
    lvl_scale = min(1.0, safe_lim / 3.0)
    hold_frames = max(3, int(round(0.35 * rate_hz)))
    seg2_vals: list[float] = []
    for lvl in raw_levels:
        clipped_lvl = float(max(-safe_lim, min(safe_lim, lvl * lvl_scale)))
        seg2_vals.extend([clipped_lvl] * hold_frames)
    if len(seg2_vals) >= n_steps:
        targets.extend(seg2_vals[:n_steps])
    else:
        targets.extend(seg2_vals)
        targets.extend([0.0] * (n_steps - len(seg2_vals)))

    # Segment 3: Band-sinirli PRBS / mikro-terslemeler
    rng = np.random.default_rng(int(seed))
    prbs_hold = max(2, int(round(0.14 * rate_hz)))
    prbs_amp = min(0.65 * safe_lim, 1.8)
    curr_prbs = 0.0
    for k in range(n_prbs):
        if k % prbs_hold == 0:
            curr_prbs = float(rng.choice([-1.0, -0.45, 0.45, 1.0]) * prbs_amp)
        targets.append(float(max(-safe_lim, min(safe_lim, curr_prbs))))

    # Delta uretimi ve gercek birikimli aciyi takip ederek 0.0 dereceye temiz donus
    deltas: list[float] = []
    pos_curr = 0.0
    for tgt in targets:
        raw_d = float(tgt) - pos_curr
        d = max(-step_cap, min(step_cap, raw_d))
        # Toplam aciyi her zaman [-safe_lim, +safe_lim] icinde tut
        if pos_curr + d > safe_lim:
            d = max(-step_cap, safe_lim - pos_curr)
        elif pos_curr + d < -safe_lim:
            d = min(step_cap, -safe_lim - pos_curr)
        d_q = round(d, 4)
        pos_curr += d_q
        deltas.append(d_q)

    # Son rampada kalan artigi tam 0.0'a indir
    for idx in range(n_ramp):
        rem_steps = n_ramp - idx
        if rem_steps == 1:
            d = max(-step_cap, min(step_cap, -pos_curr))
        else:
            d = max(-step_cap, min(step_cap, -pos_curr / rem_steps))
        d_q = round(d, 4)
        pos_curr += d_q
        deltas.append(d_q)

    while abs(pos_curr) > 1e-4:
        d = max(-step_cap, min(step_cap, -pos_curr))
        d_q = round(d, 4)
        if abs(d_q) < 1e-4:
            break
        pos_curr += d_q
        deltas.append(d_q)

    return deltas


class CalibrationRunner:
    """Canli donanim uzerinde 7 fazli kalibrasyon dizisini kosar ve CSV yazar."""

    def __init__(
        self,
        cam: CameraThread,
        comm: FCSCommunicator,
        wall_dist_m: float,
        pan_amp_deg: float,
        tilt_amp_deg: float,
        csv_path: Path,
        headless: bool = False,
        run_excitation: bool = True,
    ) -> None:
        self.cam = cam
        self.comm = comm
        self.wall_dist_m = float(wall_dist_m)
        self.req_pan_amp = float(pan_amp_deg)
        self.req_tilt_amp = float(tilt_amp_deg)
        self.csv_path = Path(csv_path)
        self.headless = bool(headless)
        self.run_excitation = bool(run_excitation)

        self.tracker = TemplateMarkTracker()
        self.aborted = False
        self.estop_triggered = False

        self.last_cmd_mono_s: float = time.monotonic()
        self.last_step_cmd_t_s: float = 0.0
        self.target_pan_deg: float = 0.0
        self.target_tilt_deg: float = 0.0

        # Fare ile ROI secim durumu
        self._dragging = False
        self._drag_start: Optional[tuple[int, int]] = None
        self._drag_curr: Optional[tuple[int, int]] = None
        self._pending_roi: Optional[tuple[int, int, int, int]] = None

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._dragging = True
            self._drag_start = (x, y)
            self._drag_curr = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self._dragging:
            self._drag_curr = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self._dragging:
            self._dragging = False
            self._drag_curr = (x, y)
            if self._drag_start is not None:
                x0 = min(self._drag_start[0], x)
                y0 = min(self._drag_start[1], y)
                w = abs(x - self._drag_start[0])
                h = abs(y - self._drag_start[1])
                if w >= 16 and h >= 16:
                    self._pending_roi = (x0, y0, w, h)

    def _send_delta(self, d_pan: float, d_tilt: float, state: int = STATE_TRACKING) -> float:
        """STM32'ye ham delta gonderir ve komutun gonderildigi monotonic zamani dondurur."""
        t_cmd = time.monotonic()
        self.comm.send(float(d_pan), float(d_tilt), int(state), speed_pwm=0)
        self.last_cmd_mono_s = t_cmd
        return t_cmd

    def _wait_frame(self) -> Optional[tuple[np.ndarray, int, float]]:
        ok, frame, fid = self.cam.read(timeout=0.5, wait_for_new=True, return_id=True)
        if not ok or frame is None:
            return None
        with self.cam.lock:
            frame_ts = float(self.cam.last_frame_time)
        return frame, int(fid), frame_ts

    def _poll_abort_key(self) -> None:
        if self.headless:
            return
        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # SPACE -> E-STOP
            self.estop_triggered = True
            self.aborted = True
        elif key in (ord("q"), ord("Q"), 27):  # Q / ESC
            self.aborted = True

    def _draw_overlay(
        self,
        vis: np.ndarray,
        title: str,
        subtitle: str,
        track: Optional[TrackResult],
        pan_fb: Optional[float],
        tilt_fb: Optional[float],
        dist_cm: int,
        strength: int,
        alignment_mode: bool = False,
    ) -> None:
        if self.headless:
            return
        h, w = vis.shape[:2]
        cx_img, cy_img = w // 2, h // 2

        # Merkez artisi
        cv2.line(vis, (cx_img - 24, cy_img), (cx_img + 24, cy_img), (200, 200, 200), 1)
        cv2.line(vis, (cx_img, cy_img - 24), (cx_img, cy_img + 24), (200, 200, 200), 1)

        if alignment_mode:
            cv2.rectangle(vis, (cx_img - 120, cy_img - 55), (cx_img + 120, cy_img + 55), (0, 220, 0), 1)

        if self._dragging and self._drag_start and self._drag_curr:
            cv2.rectangle(vis, self._drag_start, self._drag_curr, (0, 255, 255), 2)

        if track is not None:
            color = (0, 255, 0) if track.found else (0, 0, 255)
            hw = max(8, self.tracker.tmpl_w // 2)
            hh = max(8, self.tracker.tmpl_h // 2)
            px, py = int(round(track.cx)), int(round(track.cy))
            cv2.rectangle(vis, (px - hw, py - hh), (px + hw, py + hh), color, 2)
            cv2.drawMarker(vis, (px, py), color, cv2.MARKER_CROSS, 14, 1)
            cv2.putText(
                vis,
                f"Mark ({track.cx:.2f}, {track.cy:.2f}) score={track.score:.2f}",
                (16, h - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                color,
                2,
            )

        pan_s = f"{pan_fb:+.1f}" if pan_fb is not None else "N/A"
        tilt_s = f"{tilt_fb:+.1f}" if tilt_fb is not None else "N/A"
        stm_s = "BAGLI" if self.comm.is_connected else "YOK"

        cv2.rectangle(vis, (0, 0), (w, 86), (18, 18, 18), -1)
        cv2.putText(vis, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
        cv2.putText(vis, subtitle, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 235, 235), 1)
        cv2.putText(
            vis,
            f"STM32:{stm_s} | Pan:{pan_s} deg | Tilt:{tilt_s} deg | LiDAR:{dist_cm} cm (str={strength})",
            (14, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (160, 240, 160),
            1,
        )
        cv2.imshow("Donanim Kalibrasyonu", vis)

    def run_alignment_ui(self) -> tuple[float, float]:
        """Tareti (0, 0) merkezinde tutarak kullanicinin hedef isaretini ortalamasini bekler."""
        win_name = "Donanim Kalibrasyonu"
        if not self.headless:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(win_name, self._on_mouse)

        while True:
            item = self._wait_frame()
            if item is None:
                continue
            frame, _fid, _ts = item
            fh, fw = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Tareti nazikce mekanik merkeze (0, 0) cek ve heartbeat'i besle
            pan_fb, tilt_fb = self.comm.get_servo_angles()
            dp = 0.0 if pan_fb is None else max(-0.5, min(0.5, -pan_fb)) if abs(pan_fb) > 0.15 else 0.0
            dt = 0.0 if tilt_fb is None else max(-0.5, min(0.5, -tilt_fb)) if abs(tilt_fb) > 0.15 else 0.0
            self._send_delta(dp, dt, STATE_TRACKING)

            if self._pending_roi is not None:
                self.tracker.initialize(gray, self._pending_roi)
                self._pending_roi = None

            track = self.tracker.update(gray) if self.tracker.is_initialized else None
            dist_cm, strength = self.comm.get_luna_data()

            if self.headless:
                roi = (fw // 2 - 35, fh // 2 - 35, 70, 70)
                self.tracker.initialize(gray, roi)
                break

            subtitle = (
                "1) Isareti yesil kutuya ortala  2) Fareyle sec (veya C=merkez)  "
                "3) ENTER=Baslat  R=Sifirla  Q=Cik"
            )
            vis = frame.copy()
            self._draw_overlay(
                vis,
                "HAZIRLIK: Taret (90, 90) Merkezde - Hedef Secimi",
                subtitle,
                track,
                pan_fb,
                tilt_fb,
                dist_cm,
                strength,
                alignment_mode=True,
            )

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("c"), ord("C")):
                self.tracker.initialize(gray, (fw // 2 - 35, fh // 2 - 35, 70, 70))
            elif key in (ord("r"), ord("R")):
                self.tracker.reset()
            elif key in (13, 10):  # ENTER
                if self.tracker.is_initialized:
                    break
                # Kullanici ROI cizmeden Enter'a bastiysa merkez kutuyu al
                self.tracker.initialize(gray, (fw // 2 - 35, fh // 2 - 35, 70, 70))
                break
            elif key in (ord("q"), ord("Q"), 27):
                self.aborted = True
                break
            elif key == 32:
                self.estop_triggered = True
                self.aborted = True
                break

        fx = CONFIG.optics.compute_fx(fw)
        fy = CONFIG.optics.compute_fy(fh)
        return compute_safe_approach_amplitudes(
            self.tracker.last_cx,
            self.tracker.last_cy,
            fw,
            fh,
            fx,
            fy,
            self.req_pan_amp,
            self.req_tilt_amp,
        )

    def _step_and_log(
        self,
        writer: Any,
        phase: str,
        sub_id: str,
        axis: str,
        direction: int,
        d_pan: float,
        d_tilt: float,
        cmd_t_override: Optional[float] = None,
    ) -> tuple[Optional[float], Optional[float], Optional[TrackResult]]:
        t_cmd = self._send_delta(d_pan, d_tilt, STATE_TRACKING)
        if cmd_t_override is not None:
            t_cmd_record = cmd_t_override
        else:
            t_cmd_record = t_cmd

        item = self._wait_frame()
        if item is None:
            return None, None, None
        frame, fid, frame_ts = item
        fh, fw = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        track = self.tracker.update(gray)
        pan_fb, tilt_fb = self.comm.get_servo_angles()
        dist_cm, strength = self.comm.get_luna_data()

        writer.writerow(
            [
                f"{frame_ts:.6f}",
                fid,
                phase,
                sub_id,
                axis,
                direction,
                f"{self.target_pan_deg:.3f}",
                f"{self.target_tilt_deg:.3f}",
                f"{d_pan:.3f}",
                f"{d_tilt:.3f}",
                f"{t_cmd_record:.6f}",
                "" if pan_fb is None else f"{pan_fb:.2f}",
                "" if tilt_fb is None else f"{tilt_fb:.2f}",
                f"{track.cx:.4f}",
                f"{track.cy:.4f}",
                f"{track.score:.4f}",
                int(dist_cm),
                int(strength),
                fw,
                fh,
                f"{self.wall_dist_m:.3f}",
            ]
        )

        vis = frame.copy()
        self._draw_overlay(
            vis,
            f"OLCUM: {phase} [{sub_id}]",
            "SPACE=Acil Durdur (E-Stop) | Q=Iptal ve Merkeze Don",
            track,
            pan_fb,
            tilt_fb,
            dist_cm,
            strength,
        )
        self._poll_abort_key()
        return pan_fb, tilt_fb, track

    def _hold(
        self,
        writer: Any,
        duration_s: float,
        phase: str,
        sub_id: str,
        axis: str,
        direction: int,
        cmd_t_override: Optional[float] = None,
    ) -> None:
        t_end = time.monotonic() + duration_s
        while not self.aborted and time.monotonic() < t_end:
            self._step_and_log(writer, phase, sub_id, axis, direction, 0.0, 0.0, cmd_t_override)

    def _move_to_angle_monotonic(
        self,
        writer: Any,
        phase: str,
        sub_id: str,
        axis: str,
        goal_pan_deg: float,
        goal_tilt_deg: float,
        max_step_deg: float = 0.50,
        timeout_s: float = 4.0,
    ) -> None:
        """Geri besleme kullanarak tek yonde (overshoot olmadan) hedef aciya gider."""
        pan_fb, tilt_fb = self.comm.get_servo_angles()
        if pan_fb is None or tilt_fb is None:
            # Donanim geri bildirimi yoksa acik cevrim yumusak yaklasim
            steps = max(1, int(math.ceil(max(abs(goal_pan_deg - self.target_pan_deg), abs(goal_tilt_deg - self.target_tilt_deg)) / max_step_deg)))
            dp = (goal_pan_deg - self.target_pan_deg) / steps
            dt = (goal_tilt_deg - self.target_tilt_deg) / steps
            dir_val = 1 if (dp + dt) >= 0 else -1
            for _ in range(steps):
                if self.aborted:
                    return
                self.target_pan_deg += dp
                self.target_tilt_deg += dt
                self._step_and_log(writer, phase, sub_id, axis, dir_val, dp, dt)
            return

        dir_pan = 1 if goal_pan_deg >= pan_fb else -1
        dir_tilt = 1 if goal_tilt_deg >= tilt_fb else -1
        dir_val = dir_pan if axis == "pan" else dir_tilt
        self.target_pan_deg = goal_pan_deg
        self.target_tilt_deg = goal_tilt_deg

        t_end = time.monotonic() + timeout_s
        while not self.aborted and time.monotonic() < t_end:
            dp = compute_monotonic_step(pan_fb, goal_pan_deg, dir_pan, max_step_deg=max_step_deg)
            dt = compute_monotonic_step(tilt_fb, goal_tilt_deg, dir_tilt, max_step_deg=max_step_deg)
            if abs(dp) < 1e-4 and abs(dt) < 1e-4:
                break
            pan_fb, tilt_fb, _ = self._step_and_log(writer, phase, sub_id, axis, dir_val, dp, dt)

    def _run_axis_backlash_and_deadband(
        self,
        writer: Any,
        axis: str,
        amp_deg: float,
        cycles: int = 2,
    ) -> None:
        prefix = axis.upper()
        for c_idx in range(1, cycles + 1):
            if self.aborted:
                return
            sub_id = f"{axis}_c{c_idx}"
            # Negatif taraftan yaklas -> 0.0
            g_pan = -amp_deg if axis == "pan" else 0.0
            g_tilt = -amp_deg if axis == "tilt" else 0.0
            self._move_to_angle_monotonic(writer, f"{prefix}_NEG_GOTO", sub_id, axis, g_pan, g_tilt, max_step_deg=0.70)
            self._hold(writer, 0.35, f"{prefix}_NEG_PREHOLD", sub_id, axis, -1)
            self._move_to_angle_monotonic(writer, f"{prefix}_NEG_APPROACH", sub_id, axis, 0.0, 0.0, max_step_deg=0.45)
            self._hold(writer, 0.45, f"{prefix}_NEG_SETTLE", sub_id, axis, 1)
            self._hold(writer, 0.60, f"{prefix}_NEG_HOLD", sub_id, axis, 1)

            # Pozitif taraftan yaklas -> 0.0
            g_pan = amp_deg if axis == "pan" else 0.0
            g_tilt = amp_deg if axis == "tilt" else 0.0
            self._move_to_angle_monotonic(writer, f"{prefix}_POS_GOTO", sub_id, axis, g_pan, g_tilt, max_step_deg=0.70)
            self._hold(writer, 0.35, f"{prefix}_POS_PREHOLD", sub_id, axis, 1)
            self._move_to_angle_monotonic(writer, f"{prefix}_POS_APPROACH", sub_id, axis, 0.0, 0.0, max_step_deg=0.45)
            self._hold(writer, 0.45, f"{prefix}_POS_SETTLE", sub_id, axis, -1)
            self._hold(writer, 0.60, f"{prefix}_POS_HOLD", sub_id, axis, -1)

        # Ters yonlu kirilma esigi (reversal breakaway): son yaklasim -1 yondeydi, simdi +0.2 adimlarla git
        cum_deg = 0.0
        for step_idx in range(1, 19):
            if self.aborted:
                return
            cum_deg += 0.2
            self.target_pan_deg = cum_deg if axis == "pan" else 0.0
            self.target_tilt_deg = cum_deg if axis == "tilt" else 0.0
            dp = 0.2 if axis == "pan" else 0.0
            dt = 0.2 if axis == "tilt" else 0.0
            self._step_and_log(writer, f"{prefix}_REV_DEADBAND", f"step_{step_idx:02d}", axis, 1, dp, dt)
            self._hold(writer, 0.32, f"{prefix}_REV_DEADBAND", f"step_{step_idx:02d}", axis, 1)

        # Ayni yonlu saf servo deadband: -5.0 -> 0.0 (+ yonde on yukle) sonra +0.1 adimlar
        g_pan = -min(5.0, amp_deg) if axis == "pan" else 0.0
        g_tilt = -min(5.0, amp_deg) if axis == "tilt" else 0.0
        self._move_to_angle_monotonic(writer, f"{prefix}_SAMEDIR_GOTO", f"{axis}_sd", axis, g_pan, g_tilt, max_step_deg=0.70)
        self._move_to_angle_monotonic(writer, f"{prefix}_SAMEDIR_APPROACH", f"{axis}_sd", axis, 0.0, 0.0, max_step_deg=0.45)
        self._hold(writer, 0.50, f"{prefix}_SAMEDIR_HOLD", f"{axis}_sd", axis, 1)

        cum_deg = 0.0
        for step_idx in range(1, 13):
            if self.aborted:
                return
            cum_deg += 0.1
            self.target_pan_deg = cum_deg if axis == "pan" else 0.0
            self.target_tilt_deg = cum_deg if axis == "tilt" else 0.0
            dp = 0.1 if axis == "pan" else 0.0
            dt = 0.1 if axis == "tilt" else 0.0
            self._step_and_log(writer, f"{prefix}_SAMEDIR_DEADBAND", f"step_{step_idx:02d}", axis, 1, dp, dt)
            self._hold(writer, 0.28, f"{prefix}_SAMEDIR_DEADBAND", f"step_{step_idx:02d}", axis, 1)

        self._move_to_angle_monotonic(writer, f"{prefix}_RESET_HOME", f"{axis}_home", axis, 0.0, 0.0, max_step_deg=0.60)

    def _run_step_latency_and_tau(
        self,
        writer: Any,
        axis: str,
        repeats: int = 3,
        step_deg: float = 1.5,
    ) -> None:
        for direction in (1, -1):
            dir_label = "pos" if direction > 0 else "neg"
            for rep in range(1, repeats + 1):
                if self.aborted:
                    return
                sub_id = f"{axis}_{dir_label}_{rep}"
                start_ang = -step_deg * direction
                preload_ang = start_ang - 2.0 * direction

                g_pan_pre = preload_ang if axis == "pan" else 0.0
                g_tilt_pre = preload_ang if axis == "tilt" else 0.0
                self._move_to_angle_monotonic(writer, "STEP_PRELOAD_GOTO", sub_id, axis, g_pan_pre, g_tilt_pre, max_step_deg=0.70)

                g_pan_st = start_ang if axis == "pan" else 0.0
                g_tilt_st = start_ang if axis == "tilt" else 0.0
                self._move_to_angle_monotonic(writer, "STEP_PRELOAD_ALIGN", sub_id, axis, g_pan_st, g_tilt_st, max_step_deg=0.45)
                self._hold(writer, 0.50, "STEP_PRE_HOLD", sub_id, axis, direction)

                # STM32 60 deg/s hiz sinirini kirpmamasi icin >= 32 ms bekle
                elapsed_since_cmd = time.monotonic() - self.last_cmd_mono_s
                if elapsed_since_cmd < 0.032:
                    time.sleep(0.032 - elapsed_since_cmd)

                self.target_pan_deg = 0.0 if axis == "pan" else self.target_pan_deg
                self.target_tilt_deg = 0.0 if axis == "tilt" else self.target_tilt_deg
                dp = step_deg * direction if axis == "pan" else 0.0
                dt = step_deg * direction if axis == "tilt" else 0.0

                t_pulse = time.monotonic()
                self.last_step_cmd_t_s = t_pulse
                self._step_and_log(writer, "STEP_PULSE", sub_id, axis, direction, dp, dt, cmd_t_override=t_pulse)
                self._hold(writer, 0.60, "STEP_POST_HOLD", sub_id, axis, direction, cmd_t_override=t_pulse)

        self._move_to_angle_monotonic(writer, "STEP_RETURN_HOME", axis, axis, 0.0, 0.0, max_step_deg=0.60)

    def _run_slew_speed(
        self,
        writer: Any,
        axis: str,
        amp_deg: float,
        repeats: int = 2,
    ) -> None:
        slew_span = min(amp_deg, 8.0)
        for direction in (1, -1):
            dir_label = "pos" if direction > 0 else "neg"
            for rep in range(1, repeats + 1):
                if self.aborted:
                    return
                sub_id = f"{axis}_{dir_label}_{rep}"
                start_ang = -slew_span * direction
                preload_ang = start_ang - 1.5 * direction

                g_pan_pre = preload_ang if axis == "pan" else 0.0
                g_tilt_pre = preload_ang if axis == "tilt" else 0.0
                self._move_to_angle_monotonic(writer, "SLEW_PRELOAD_GOTO", sub_id, axis, g_pan_pre, g_tilt_pre, max_step_deg=0.70)

                g_pan_st = start_ang if axis == "pan" else 0.0
                g_tilt_st = start_ang if axis == "tilt" else 0.0
                self._move_to_angle_monotonic(writer, "SLEW_PRELOAD_ALIGN", sub_id, axis, g_pan_st, g_tilt_st, max_step_deg=0.45)
                self._hold(writer, 0.35, "SLEW_PRE_HOLD", sub_id, axis, direction)

                # Tam 1.5 deg paketlerle hedef tarafa 60 deg/s hizla sur
                total_travel = 2.0 * slew_span
                n_packets = max(4, int(round(total_travel / 1.5)))
                for _ in range(n_packets):
                    if self.aborted:
                        break
                    dp = 1.5 * direction if axis == "pan" else 0.0
                    dt = 1.5 * direction if axis == "tilt" else 0.0
                    self.target_pan_deg += dp
                    self.target_tilt_deg += dt
                    self._step_and_log(writer, "SLEW_RAMP", sub_id, axis, direction, dp, dt)

                self._hold(writer, 0.35, "SLEW_POST_HOLD", sub_id, axis, direction)

        self._move_to_angle_monotonic(writer, "SLEW_RETURN_HOME", axis, axis, 0.0, 0.0, max_step_deg=0.60)

    def _run_sysid_excitation(
        self,
        writer: Any,
        axis: str,
        amp_deg: float,
        duration_s: float = 14.0,
    ) -> None:
        sub_id = f"{axis}_excite"
        self._move_to_angle_monotonic(writer, "SYSID_CENTER_HOME", sub_id, axis, 0.0, 0.0, max_step_deg=0.60)
        self.target_pan_deg = 0.0
        self.target_tilt_deg = 0.0
        self._hold(writer, 0.50, "SYSID_PRE_HOLD", sub_id, axis, 0)

        deltas = generate_sysid_excitation_deltas(
            amp_deg=amp_deg,
            fps=float(CONFIG.optics.default_fps),
            duration_s=duration_s,
            max_step_deg=min(1.35, float(CONFIG.control.max_output_deg)),
            seed=2026 if axis == "pan" else 2027,
        )
        for d_val in deltas:
            if self.aborted:
                return
            dp = float(d_val) if axis == "pan" else 0.0
            dt = float(d_val) if axis == "tilt" else 0.0
            self.target_pan_deg += dp
            self.target_tilt_deg += dt
            dir_val = 1 if d_val > 0.0 else (-1 if d_val < 0.0 else 0)
            self._step_and_log(writer, "SYSID_EXCITE", sub_id, axis, dir_val, dp, dt)

        self._hold(writer, 0.50, "SYSID_POST_HOLD", sub_id, axis, 0)
        self._move_to_angle_monotonic(writer, "SYSID_RETURN_HOME", sub_id, axis, 0.0, 0.0, max_step_deg=0.60)

    def run(self) -> Path:
        """Hazirlik UI'ini acar, onaydan sonra tum kalibrasyon fazlarini kaydeder."""
        safe_pan_amp, safe_tilt_amp = self.run_alignment_ui()
        if self.aborted:
            self._safe_finish()
            return self.csv_path

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(CSV_COLUMNS)

            # 1. Statik taban olcumu (5.0 s)
            self._hold(writer, 5.0, "STATIC_BASELINE", "static", "both", 0)
            # 2-3. Pan Backlash ve Deadband
            if not self.aborted:
                self._run_axis_backlash_and_deadband(writer, "pan", safe_pan_amp, cycles=2)
            # 4-5. Tilt Backlash ve Deadband
            if not self.aborted:
                self._run_axis_backlash_and_deadband(writer, "tilt", safe_tilt_amp, cycles=2)
            # 6. Uctan uca gecikme ve tau basamak testleri
            if not self.aborted:
                self._run_step_latency_and_tau(writer, "pan", repeats=3, step_deg=1.5)
            if not self.aborted:
                self._run_step_latency_and_tau(writer, "tilt", repeats=3, step_deg=1.5)
            # 7. Maksimum asimetrik slew hizi
            if not self.aborted:
                self._run_slew_speed(writer, "pan", safe_pan_amp, repeats=2)
            if not self.aborted:
                self._run_slew_speed(writer, "tilt", safe_tilt_amp, repeats=2)
            # 8. Dinamik cok-adimli SysID uyartim fazlari (Pan + Tilt)
            if not self.aborted and self.run_excitation:
                self._run_sysid_excitation(writer, "pan", safe_pan_amp, duration_s=14.0)
            if not self.aborted and self.run_excitation:
                self._run_sysid_excitation(writer, "tilt", safe_tilt_amp, duration_s=14.0)

            if not self.aborted:
                self._move_to_angle_monotonic(writer, "RETURN_HOME", "final", "both", 0.0, 0.0, max_step_deg=0.60)

        self._safe_finish()
        return self.csv_path

    def _safe_finish(self) -> None:
        if self.estop_triggered:
            self._send_delta(0.0, 0.0, STATE_ESTOP)
        else:
            for _ in range(15):
                p, t = self.comm.get_servo_angles()
                if p is None or t is None or (abs(p) <= 0.2 and abs(t) <= 0.2):
                    break
                dp = max(-0.6, min(0.6, -p))
                dt = max(-0.6, min(0.6, -t))
                self._send_delta(dp, dt, STATE_TRACKING)
                time.sleep(0.03)
        if not self.headless:
            cv2.destroyAllWindows()


# ==============================================================================
# CEVRIMDISI CSV ANALIZ MOTORU
# ==============================================================================


def _fopdt_step(t: np.ndarray, amp: float, theta: float, tau: float) -> np.ndarray:
    out = np.zeros_like(t, dtype=np.float64)
    mask = t >= theta
    out[mask] = amp * (1.0 - np.exp(-(t[mask] - theta) / max(tau, 1e-4)))
    return out


def _interp_crossing_time(t_arr: np.ndarray, y_arr: np.ndarray, threshold: float) -> Optional[float]:
    for idx in range(len(y_arr)):
        if y_arr[idx] >= threshold:
            if idx == 0:
                return float(t_arr[0])
            y0, y1 = float(y_arr[idx - 1]), float(y_arr[idx])
            t0, t1 = float(t_arr[idx - 1]), float(t_arr[idx])
            if abs(y1 - y0) <= 1e-9:
                return t1
            frac = max(0.0, min(1.0, (threshold - y0) / (y1 - y0)))
            return t0 + frac * (t1 - t0)
    return None


def _load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with Path(csv_path).open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _analyze_deadband_phase(
    rows: list[dict[str, str]],
    phase_name: str,
    baseline_pos: Optional[float],
    col_key: str,
    thresh_px: float,
) -> Optional[float]:
    if baseline_pos is None:
        return None
    step_groups: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if r["phase"] != phase_name:
            continue
        ang = float(r["target_pan_deg"] if col_key == "cx_px" else r["target_tilt_deg"])
        step_groups.setdefault(r["sub_id"], []).append((abs(ang), float(r[col_key])))

    ordered = sorted(step_groups.items(), key=lambda kv: kv[1][0][0])
    for _sub_id, samples in ordered:
        ang_abs = samples[0][0]
        vals = [v for _, v in samples]
        settled = vals[len(vals) // 2 :] if len(vals) >= 4 else vals
        if abs(float(np.median(settled)) - baseline_pos) >= thresh_px:
            return round(ang_abs, 3)
    return None


def analyze_calibration_csv(csv_path: Path, wall_dist_m: Optional[float] = None) -> dict[str, Any]:
    """Kalibrasyon CSV dosyasini okuyup tum fiziksel metrikleri hesaplar."""
    rows = _load_csv_rows(csv_path)
    if not rows:
        raise ValueError(f"CSV bos: {csv_path}")

    frame_w = int(float(rows[0]["frame_w"]))
    frame_h = int(float(rows[0]["frame_h"]))
    csv_wall_dist = float(rows[0]["wall_dist_m"])
    ref_wall_m = float(wall_dist_m) if wall_dist_m is not None else csv_wall_dist

    fx = CONFIG.optics.compute_fx(frame_w)
    fy = CONFIG.optics.compute_fy(frame_h)

    # 1. Statik taban (FPS, optik takip gurultusu, TF-Luna ofseti)
    static_rows = [r for r in rows if r["phase"] == "STATIC_BASELINE"]
    static_summary: dict[str, Any] = {}
    noise_x_px = 0.35
    noise_y_px = 0.35
    if static_rows:
        t_st = np.array([float(r["t_mono_s"]) for r in static_rows], dtype=np.float64)
        dts = np.diff(t_st)
        dts = dts[dts > 1e-4]
        cx_st = np.array([float(r["cx_px"]) for r in static_rows], dtype=np.float64)
        cy_st = np.array([float(r["cy_px"]) for r in static_rows], dtype=np.float64)
        noise_x_px = float(np.std(cx_st))
        noise_y_px = float(np.std(cy_st))

        luna_cm = np.array([float(r["luna_dist_cm"]) for r in static_rows if float(r["luna_dist_cm"]) > 0], dtype=np.float64)
        luna_str = np.array([float(r["luna_strength"]) for r in static_rows if float(r["luna_dist_cm"]) > 0], dtype=np.float64)

        mean_dt = float(np.mean(dts)) if len(dts) > 0 else 0.0333
        luna_mean_m = float(np.mean(luna_cm) / 100.0) if len(luna_cm) > 0 else None
        static_summary = {
            "n_frames": len(static_rows),
            "fps_mean": round(1.0 / mean_dt, 2) if mean_dt > 0 else None,
            "dt_mean_ms": round(mean_dt * 1000.0, 2),
            "dt_std_ms": round(float(np.std(dts)) * 1000.0, 2) if len(dts) > 0 else None,
            "tracker_noise_x_px": round(noise_x_px, 4),
            "tracker_noise_y_px": round(noise_y_px, 4),
            "wall_dist_m": round(ref_wall_m, 3),
            "luna_dist_mean_m": round(luna_mean_m, 4) if luna_mean_m is not None else None,
            "luna_offset_cm": round((luna_mean_m - ref_wall_m) * 100.0, 2) if luna_mean_m is not None else None,
            "luna_strength_mean": round(float(np.mean(luna_str)), 1) if len(luna_str) > 0 else None,
        }

    # 2. Pan ve Tilt statik optik backlash
    def compute_backlash(axis: str, focal: float, col: str) -> dict[str, Any]:
        prefix = axis.upper()
        neg_holds: dict[str, list[float]] = {}
        pos_holds: dict[str, list[float]] = {}
        for r in rows:
            if r["phase"] == f"{prefix}_NEG_HOLD":
                neg_holds.setdefault(r["sub_id"], []).append(float(r[col]))
            elif r["phase"] == f"{prefix}_POS_HOLD":
                pos_holds.setdefault(r["sub_id"], []).append(float(r[col]))

        cycles = []
        last_pos_med: Optional[float] = None
        for sub_id in sorted(set(neg_holds) & set(pos_holds)):
            p_neg = float(np.median(neg_holds[sub_id]))
            p_pos = float(np.median(pos_holds[sub_id]))
            last_pos_med = p_pos
            d_px = p_pos - p_neg
            bl_deg = abs(math.degrees(math.atan(d_px / focal)))
            cycles.append(
                {
                    "cycle": sub_id,
                    "neg_px": round(p_neg, 3),
                    "pos_px": round(p_pos, 3),
                    "diff_px": round(abs(d_px), 3),
                    "backlash_deg": round(bl_deg, 4),
                }
            )
        if not cycles and pos_holds:
            last_key = sorted(pos_holds)[-1]
            last_pos_med = float(np.median(pos_holds[last_key]))

        mean_bl = float(np.mean([c["backlash_deg"] for c in cycles])) if cycles else None
        return {
            "cycles": cycles,
            "mean_backlash_deg": round(mean_bl, 4) if mean_bl is not None else None,
            "last_pos_baseline_px": last_pos_med,
        }

    pan_bl = compute_backlash("pan", fx, "cx_px")
    tilt_bl = compute_backlash("tilt", fy, "cy_px")

    # 3. Deadband (ters yon breakaway ve ayni yon servo deadband)
    def get_hold_median(phase_name: str, col: str) -> Optional[float]:
        vals = [float(r[col]) for r in rows if r["phase"] == phase_name]
        return float(np.median(vals)) if vals else None

    pan_thresh_px = max(2.0, 4.0 * noise_x_px)
    tilt_thresh_px = max(2.0, 4.0 * noise_y_px)

    pan_rev_db = _analyze_deadband_phase(
        rows, "PAN_REV_DEADBAND", pan_bl["last_pos_baseline_px"], "cx_px", pan_thresh_px
    )
    pan_sd_db = _analyze_deadband_phase(
        rows, "PAN_SAMEDIR_DEADBAND", get_hold_median("PAN_SAMEDIR_HOLD", "cx_px"), "cx_px", pan_thresh_px
    )
    tilt_rev_db = _analyze_deadband_phase(
        rows, "TILT_REV_DEADBAND", tilt_bl["last_pos_baseline_px"], "cy_px", tilt_thresh_px
    )
    tilt_sd_db = _analyze_deadband_phase(
        rows, "TILT_SAMEDIR_DEADBAND", get_hold_median("TILT_SAMEDIR_HOLD", "cy_px"), "cy_px", tilt_thresh_px
    )

    # 4. Basamak gecikmesi ve FOPDT tau
    step_trials: dict[str, dict[str, list[dict[str, str]]]] = {}
    for r in rows:
        if r["phase"] in ("STEP_PRE_HOLD", "STEP_PULSE", "STEP_POST_HOLD"):
            bucket = step_trials.setdefault(r["sub_id"], {"pre": [], "post": []})
            if r["phase"] == "STEP_PRE_HOLD":
                bucket["pre"].append(r)
            else:
                bucket["post"].append(r)

    step_results: list[dict[str, Any]] = []
    for sub_id, grp in sorted(step_trials.items()):
        pre = grp["pre"]
        post = grp["post"]
        if len(pre) < 3 or len(post) < 5:
            continue
        axis = post[0]["axis"]
        direction = int(float(post[0]["direction"]))
        col = "cx_px" if axis == "pan" else "cy_px"
        focal = fx if axis == "pan" else fy

        p0 = float(np.median([float(r[col]) for r in pre]))
        t_cmd = float(post[0]["cmd_t_mono_s"])
        post_sorted = sorted(post, key=lambda r: float(r["t_mono_s"]))
        t_rel = np.array([float(r["t_mono_s"]) - t_cmd for r in post_sorted], dtype=np.float64)
        pos_arr = np.array([float(r[col]) for r in post_sorted], dtype=np.float64)

        tail_n = max(3, len(pos_arr) // 3)
        final_delta_px = float(np.median(pos_arr[-tail_n:]) - p0)
        if abs(final_delta_px) < 8.0:
            continue

        sign_opt = 1.0 if final_delta_px >= 0.0 else -1.0
        disp_px = sign_opt * (pos_arr - p0)
        amp_px = float(np.median(disp_px[-tail_n:]))
        amp_deg = abs(math.degrees(math.atan(amp_px / focal)))

        # Ilk >= 5 px kaymanin goruldugu kare zamani (saf tasima gecikmesi)
        idx_5px = np.where(disp_px >= 5.0)[0]
        latency_5px_ms = float(t_rel[idx_5px[0]] * 1000.0) if len(idx_5px) > 0 else None

        t_10 = _interp_crossing_time(t_rel, disp_px, 0.10 * amp_px)
        t_63 = _interp_crossing_time(t_rel, disp_px, 0.63212 * amp_px)
        tau_63_ms = None
        if t_10 is not None and t_63 is not None and t_63 > t_10:
            tau_63_ms = float((t_63 - t_10) / 0.8946 * 1000.0)

        tau_fit_ms = tau_63_ms
        theta_fit_ms = (t_10 * 1000.0) if t_10 is not None else latency_5px_ms
        try:
            p0_theta = float(t_10) if t_10 is not None else 0.08
            p0_tau = (tau_63_ms / 1000.0) if tau_63_ms is not None else 0.03
            popt, _ = curve_fit(
                _fopdt_step,
                t_rel,
                disp_px,
                p0=[amp_px, max(0.01, p0_theta), max(0.005, min(0.20, p0_tau))],
                bounds=([0.7 * amp_px, 0.0, 0.003], [1.3 * amp_px, 0.35, 0.30]),
                maxfev=3000,
            )
            theta_fit_ms = float(popt[1] * 1000.0)
            tau_fit_ms = float(popt[2] * 1000.0)
        except Exception:
            pass

        # Goruntu koordinatinda hedef asagi iniyorsa (sign_opt > 0 -> cy artti),
        # kamera/namlu YUKARI donmustur ("barrel_up").
        barrel_motion = None
        if axis == "tilt":
            barrel_motion = "barrel_up" if sign_opt > 0 else "barrel_down"

        step_results.append(
            {
                "sub_id": sub_id,
                "axis": axis,
                "direction": direction,
                "barrel_motion": barrel_motion,
                "step_amp_deg": round(amp_deg, 3),
                "latency_5px_ms": round(latency_5px_ms, 2) if latency_5px_ms is not None else None,
                "theta_fopdt_ms": round(theta_fit_ms, 2) if theta_fit_ms is not None else None,
                "tau_63_ms": round(tau_63_ms, 2) if tau_63_ms is not None else None,
                "tau_fopdt_ms": round(tau_fit_ms, 2) if tau_fit_ms is not None else None,
            }
        )

    # 5. Maksimum slew hizi
    slew_groups: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        if r["phase"] == "SLEW_RAMP":
            slew_groups.setdefault(r["sub_id"], []).append(r)

    slew_results: list[dict[str, Any]] = []
    for sub_id, grp in sorted(slew_groups.items()):
        if len(grp) < 4:
            continue
        grp_sorted = sorted(grp, key=lambda r: float(r["t_mono_s"]))
        axis = grp_sorted[0]["axis"]
        direction = int(float(grp_sorted[0]["direction"]))
        col = "cx_px" if axis == "pan" else "cy_px"
        focal = fx if axis == "pan" else fy

        t_arr = np.array([float(r["t_mono_s"]) for r in grp_sorted], dtype=np.float64)
        t_arr = t_arr - t_arr[0]
        pos_arr = np.array([float(r[col]) for r in grp_sorted], dtype=np.float64)
        ang_arr = np.degrees(np.arctan((pos_arr - pos_arr[0]) / focal))

        total_span = float(ang_arr[-1] - ang_arr[0])
        if abs(total_span) < 3.0:
            continue
        sign_opt = 1.0 if total_span >= 0.0 else -1.0
        signed_ang = sign_opt * ang_arr
        amp_tot = float(np.max(signed_ang))
        mask = (signed_ang >= 0.20 * amp_tot) & (signed_ang <= 0.80 * amp_tot)
        if np.sum(mask) < 3:
            mask = np.ones_like(signed_ang, dtype=bool)
        slope_dps = float(np.polyfit(t_arr[mask], signed_ang[mask], 1)[0])

        barrel_motion = None
        if axis == "tilt":
            barrel_motion = "barrel_up" if sign_opt > 0 else "barrel_down"

        slew_results.append(
            {
                "sub_id": sub_id,
                "axis": axis,
                "direction": direction,
                "barrel_motion": barrel_motion,
                "speed_dps": round(abs(slope_dps), 2),
                "total_deg": round(abs(total_span), 2),
            }
        )

    def _agg(values: list[Optional[float]]) -> Optional[float]:
        valid = [v for v in values if v is not None]
        return round(float(np.median(valid)), 2) if valid else None

    pan_steps = [s for s in step_results if s["axis"] == "pan"]
    tilt_up_steps = [s for s in step_results if s["axis"] == "tilt" and s["barrel_motion"] == "barrel_up"]
    tilt_down_steps = [s for s in step_results if s["axis"] == "tilt" and s["barrel_motion"] == "barrel_down"]

    all_lat_5px = [s["latency_5px_ms"] for s in step_results]
    all_theta = [s["theta_fopdt_ms"] for s in step_results]
    fps_ref = static_summary.get("fps_mean") or float(CONFIG.optics.default_fps)
    lat_ms = _agg(all_theta) or _agg(all_lat_5px)
    ego_delay_frames = round((lat_ms / 1000.0) * fps_ref, 2) if lat_ms is not None else None

    pan_pos_slew = [s["speed_dps"] for s in slew_results if s["axis"] == "pan" and s["direction"] > 0]
    pan_neg_slew = [s["speed_dps"] for s in slew_results if s["axis"] == "pan" and s["direction"] < 0]
    tilt_up_slew = [s["speed_dps"] for s in slew_results if s["axis"] == "tilt" and s["barrel_motion"] == "barrel_up"]
    tilt_down_slew = [s["speed_dps"] for s in slew_results if s["axis"] == "tilt" and s["barrel_motion"] == "barrel_down"]

    return {
        "csv_file": str(csv_path),
        "frame_size": [frame_w, frame_h],
        "fx_px": round(fx, 2),
        "fy_px": round(fy, 2),
        "static_baseline": static_summary,
        "backlash": {
            "pan": pan_bl,
            "tilt": tilt_bl,
        },
        "deadband": {
            "pan_reverse_breakaway_deg": pan_rev_db,
            "pan_same_dir_deadband_deg": pan_sd_db,
            "tilt_reverse_breakaway_deg": tilt_rev_db,
            "tilt_same_dir_deadband_deg": tilt_sd_db,
        },
        "latency_and_tau": {
            "latency_5px_median_ms": _agg(all_lat_5px),
            "theta_fopdt_median_ms": _agg(all_theta),
            "estimated_ego_delay_frames": ego_delay_frames,
            "tau_pan_ms": _agg([s["tau_fopdt_ms"] for s in pan_steps]),
            "tau_tilt_barrel_up_ms": _agg([s["tau_fopdt_ms"] for s in tilt_up_steps]),
            "tau_tilt_barrel_down_ms": _agg([s["tau_fopdt_ms"] for s in tilt_down_steps]),
            "trials": step_results,
        },
        "slew_speed_dps": {
            "pan_pos_dps": _agg(pan_pos_slew),
            "pan_neg_dps": _agg(pan_neg_slew),
            "tilt_barrel_up_dps": _agg(tilt_up_slew),
            "tilt_barrel_down_dps": _agg(tilt_down_slew),
            "trials": slew_results,
        },
    }


def format_report_text(report: dict[str, Any]) -> str:
    """Raporu duz metin (LaTeX'siz) olarak ozetler."""
    st = report["static_baseline"]
    bl_p = report["backlash"]["pan"]["mean_backlash_deg"]
    bl_t = report["backlash"]["tilt"]["mean_backlash_deg"]
    db = report["deadband"]
    lt = report["latency_and_tau"]
    sl = report["slew_speed_dps"]

    lines = [
        "=" * 74,
        "  DONANIM OPTIK VE DINAMIK KALIBRASYON RAPORU",
        "=" * 74,
        f"CSV       : {report['csv_file']}",
        f"Cozunurluk: {report['frame_size'][0]}x{report['frame_size'][1]} (fx={report['fx_px']}, fy={report['fy_px']} px)",
        "",
        "[1] STATIK ORTAM, FPS VE TF-LUNA",
        f"  - Gercek FPS          : {st.get('fps_mean')} FPS (dt={st.get('dt_mean_ms')} +/- {st.get('dt_std_ms')} ms)",
        f"  - Optik Takip Gurultu : X={st.get('tracker_noise_x_px')} px | Y={st.get('tracker_noise_y_px')} px",
        f"  - TF-Luna ({st.get('wall_dist_m')} m)    : {st.get('luna_dist_mean_m')} m | Ofset: {st.get('luna_offset_cm')} cm | Guc: {st.get('luna_strength_mean')}",
        "",
        "[2] STATIK OPTIK BACKLASH VE SERVO DEADBAND",
        f"  - Pan Backlash        : {bl_p} derece  (CONFIG mevcut: {CONFIG.actuator.backlash_deg} derece)",
        f"  - Tilt Backlash       : {bl_t} derece",
        f"  - Pan Ters Kirilma    : {db['pan_reverse_breakaway_deg']} derece | Ayni Yon Deadband: {db['pan_same_dir_deadband_deg']} derece",
        f"  - Tilt Ters Kirilma   : {db['tilt_reverse_breakaway_deg']} derece | Ayni Yon Deadband: {db['tilt_same_dir_deadband_deg']} derece",
        "",
        "[3] UCTAN UCA OPTIK GECIKME VE SERVO TAU",
        f"  - Ilk >=5 px Gecikme  : {lt['latency_5px_median_ms']} ms",
        f"  - FOPDT Olu Zaman     : {lt['theta_fopdt_median_ms']} ms (CONFIG: {CONFIG.ballistics.system_latency_s * 1000.0:.1f} ms)",
        f"  - Tahmini Kare Gecikme: {lt['estimated_ego_delay_frames']} kare (CONFIG: {CONFIG.control.ego_delay_frames} kare)",
        f"  - tau Pan             : {lt['tau_pan_ms']} ms (CONFIG: {CONFIG.mount.servo_tau * 1000.0:.1f} ms)",
        f"  - tau Tilt Yukari     : {lt['tau_tilt_barrel_up_ms']} ms",
        f"  - tau Tilt Asagi      : {lt['tau_tilt_barrel_down_ms']} ms",
        "",
        "[4] ASIMETRIK MAKSIMUM SLEW HIZI (derece/saniye)",
        f"  - Pan (+ / -)         : {sl['pan_pos_dps']} / {sl['pan_neg_dps']} derece/s",
        f"  - Tilt Yukari / Asagi : {sl['tilt_barrel_up_dps']} / {sl['tilt_barrel_down_dps']} derece/s",
        "=" * 74,
    ]
    return "\n".join(lines)


def _run_post_calibration_sysid(
    csv_path: Path,
    report: dict[str, Any],
    *,
    is_live_run: bool,
    promote_flag: bool,
    no_promote_flag: bool,
    sysid_out: str | None,
) -> None:
    """Kalibrasyon CSV'sinden otomatik Real SysID profili ve dogrulama grafigi uretir."""
    from analysis.turret_fcs.system.python.fit_turret_env_sysid import (
        fit_sysid_from_calibration_csv,
        format_sysid_summary,
        plot_sysid_validation,
    )

    profile, fit_details = fit_sysid_from_calibration_csv(csv_path, report=report)
    local_profile_path = csv_path.with_name(f"{csv_path.stem}_sysid_profile.json")
    save_sysid_profile(profile, local_profile_path)

    plot_path = csv_path.with_name(f"{csv_path.stem}_sysid_validation.png")
    saved_plot = plot_sysid_validation(profile, fit_details, plot_path)

    print(format_sysid_summary(profile))
    print(f"[OK] SysID Profili  : {local_profile_path}")
    if saved_plot is not None:
        print(f"[OK] SysID Grafigi  : {saved_plot}")

    if sysid_out:
        explicit_path = save_sysid_profile(profile, Path(sysid_out))
        print(f"[OK] Ozel SysID Ciktisi: {explicit_path}")
    elif (is_live_run and not no_promote_flag) or (not is_live_run and promote_flag):
        promoted = save_sysid_profile(profile, DEFAULT_SYSID_PROFILE_PATH)
        print(f"[OK] TurretEnv Aktif SysID Profili Guncellendi: {promoted}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tek seferlik donanim optik kalibrasyon ve analiz araci.")
    parser.add_argument("--analyze", type=str, default=None, help="Var olan kalibrasyon CSV dosyasini analiz et.")
    parser.add_argument("--port", type=str, default=None, help="STM32 seri port adi (orn. COM5). Bos birakilirsa otomatik secilir.")
    parser.add_argument("--cam-index", type=int, default=None, help="Kamera indeksi. Bos birakilirsa Logitech C270 otomatik secilir.")
    parser.add_argument("--width", type=int, default=CONFIG.optics.default_width, help="Kamera genisligi (varsayilan: 1280).")
    parser.add_argument("--height", type=int, default=CONFIG.optics.default_height, help="Kamera yuksekligi (varsayilan: 720).")
    parser.add_argument("--fps", type=int, default=CONFIG.optics.default_fps, help="Kamera FPS (varsayilan: 30).")
    parser.add_argument("--wall-dist", type=float, default=2.00, help="Kamera ile duvar isareti arasi gercek mesafe (m).")
    parser.add_argument("--pan-amp", type=float, default=10.0, help="Pan backlash yaklasim genligi (derece).")
    parser.add_argument("--tilt-amp", type=float, default=10.0, help="Tilt backlash yaklasim genligi (derece).")
    parser.add_argument("--output-csv", type=str, default=None, help="Ozel CSV cikti yolu.")
    parser.add_argument("--headless", action="store_true", help="OpenCV penceresi acmadan kos (otomatik/test amacli).")
    parser.add_argument("--no-excite", action="store_true", help="Faz 8 (SYSID_EXCITE) dinamik uyartimini atla.")
    parser.add_argument("--no-sysid-fit", action="store_true", help="Otomatik cok-adimli SysID fit ve grafik uretimini atla.")
    parser.add_argument(
        "--promote-profile",
        action="store_true",
        help="--analyze modunda elde edilen profili turret_fcs/rl/sysid_profile.json olarak kaydet.",
    )
    parser.add_argument(
        "--no-promote-profile",
        action="store_true",
        help="Canli kosum sonunda turret_fcs/rl/sysid_profile.json dosyasini guncelleme.",
    )
    parser.add_argument("--sysid-out", type=str, default=None, help="SysID profili icin ozel JSON cikti yolu.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.analyze:
        csv_path = Path(args.analyze)
        report = analyze_calibration_csv(csv_path, wall_dist_m=args.wall_dist if args.wall_dist != 2.00 else None)
        report_path = csv_path.with_name(f"{csv_path.stem}_report.json")
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(format_report_text(report))
        print(f"\n[OK] JSON rapor kaydedildi: {report_path}")
        if not args.no_sysid_fit:
            _run_post_calibration_sysid(
                csv_path,
                report,
                is_live_run=False,
                promote_flag=bool(args.promote_profile),
                no_promote_flag=bool(args.no_promote_profile),
                sysid_out=args.sysid_out,
            )
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = Path(args.output_csv) if args.output_csv else (DEFAULT_LOG_DIR / f"hw_calib_{stamp}.csv")

    cam = CameraThread(src=args.cam_index, width=args.width, height=args.height, fps=args.fps)
    if not cam.isOpened():
        print("[HATA] Kamera acilamadi! C270 baglantisini kontrol edin.")
        cam.release()
        return 1

    comm = FCSCommunicator(port=args.port)
    print(f"[INFO] Kamera: {cam.cam_name} | STM32 bagli: {comm.is_connected} ({comm.port})")

    try:
        runner = CalibrationRunner(
            cam=cam,
            comm=comm,
            wall_dist_m=args.wall_dist,
            pan_amp_deg=args.pan_amp,
            tilt_amp_deg=args.tilt_amp,
            csv_path=csv_path,
            headless=args.headless,
            run_excitation=not bool(args.no_excite),
        )
        out_csv = runner.run()
    finally:
        comm.close()
        cam.release()

    if out_csv.exists():
        report = analyze_calibration_csv(out_csv, wall_dist_m=args.wall_dist)
        report_path = out_csv.with_name(f"{out_csv.stem}_report.json")
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(format_report_text(report))
        print(f"\n[OK] CSV: {out_csv}\n[OK] JSON: {report_path}")
        if not args.no_sysid_fit:
            _run_post_calibration_sysid(
                out_csv,
                report,
                is_live_run=True,
                promote_flag=bool(args.promote_profile),
                no_promote_flag=bool(args.no_promote_profile),
                sysid_out=args.sysid_out,
            )
        return 0

    print("[BILGI] Kalibrasyon baslatilmadan cikildi; CSV olusturulmadi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
