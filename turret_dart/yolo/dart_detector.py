"""
================================================================================
DART CHALLENGE: DART TAHTASI, BULLSEYE VE VURUS TESPIT MODULU (DART DETECTOR)
================================================================================
Hem YOLOv8 hem de esmerkezli OpenCV halka/bullseye algilamasini birlestirerek
dart tahtasini ve tam merkezdeki bullseye noktasini yuksek hassasiyetle tespit
eder. Ayrica atis oncesi / sonrasi kare farki (frame differencing) ile
tahtaya saplanan dartin konumunu ve halka puanini (50/25/20/10/5) okur.
================================================================================
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from turret_dart.config import CONFIG
from turret_fcs.weights import ensure_weight_file


def compute_dartboard_score(radial_err_m: float) -> Tuple[int, str]:
    """Merkezden (bullseye) radyal uzakliga (metre) gore dart tahtasi puanini dondurur."""
    r = float(abs(radial_err_m))
    b = CONFIG.board
    if r <= b.bullseye_radius_m:
        return 50, "BULLSEYE"
    if r <= b.outer_bull_radius_m:
        return 25, "OUTER_BULL"
    if r <= b.triple_ring_radius_m:
        return 20, "TRIPLE_RING"
    if r <= b.double_ring_radius_m:
        return 10, "DOUBLE_RING"
    if r <= b.board_radius_m:
        return 5, "SINGLE_BOARD"
    return 0, "MISS"


@dataclass
class DartDetection:
    """Tek bir dart tahtasi tespit sonucu."""
    detected: bool = False
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x1, y1, x2, y2)
    center_px: Tuple[int, int] = (0, 0)             # Bullseye (cx, cy)
    confidence: float = 0.0
    err_x_norm: float = 0.0     # [-1.0, 1.0] Ekran yatay merkez sapmasi
    err_y_norm: float = 0.0     # [-1.0, 1.0] Ekran dikey merkez sapmasi
    err_pan_deg: float = 0.0    # Acisal yatay nisan hatasi (derece)
    err_tilt_deg: float = 0.0   # Acisal dikey nisan hatasi (derece)
    board_radius_px: float = 0.0
    class_name: str = "dartboard"
    is_coasting: bool = False


@dataclass
class ImpactScore:
    """Atis sonrasi dart vurus ve puan sonucu."""
    hit_detected: bool = False
    score: int = 0
    ring_name: str = "MISS"
    radial_err_m: float = 999.0
    dx_m: float = 0.0
    dy_m: float = 0.0
    impact_px: Optional[Tuple[int, int]] = None


class DartDetector:
    """YOLOv8 + Esmerkezli Bullseye CV ve kare farki tabanli dart tahtasi algilayicisi."""

    def __init__(self, model_path: Optional[str] = ""):
        if model_path == "":
            path = CONFIG.board.yolo_model_path
        else:
            path = model_path

        if path is not None and YOLO is not None:
            try:
                resolved_path = ensure_weight_file(path, required=False)
                self.model = YOLO(str(resolved_path), verbose=False)
            except Exception:
                self.model = None
        else:
            self.model = None

        self.target_classes = CONFIG.board.target_classes
        self.conf_thresh = CONFIG.board.confidence_threshold
        self.alpha = CONFIG.board.ema_alpha

        # EMA Kutu ve Merkez Filtresi (Titreme onleyici)
        self.smooth_box = None
        self.smooth_center = None
        self.lost_frames = 0
        self.MAX_LOST_FRAMES = 8

        params_file = Path(__file__).resolve().parent.parent / "rl" / "models" / "dart_tracker_params.json"
        self.aim_center_ratio = CONFIG.board.aim_center_ratio
        if params_file.exists():
            try:
                with open(params_file, "r", encoding="utf-8") as f:
                    p = json.load(f)
                    if "aim_center_ratio" in p:
                        val = float(p.get("aim_center_ratio", CONFIG.board.aim_center_ratio))
                        self.aim_center_ratio = val if (0.35 <= val <= 0.65) else CONFIG.board.aim_center_ratio
            except Exception:
                pass

    def reset(self):
        """Filtre bellegini sifirlar."""
        self.smooth_box = None
        self.smooth_center = None
        self.lost_frames = 0

    def _detect_concentric_board_cv(
        self,
        frame: np.ndarray,
        roi: Optional[Tuple[float, float, float, float]] = None,
    ) -> Optional[Tuple[Tuple[float, float, float, float], Tuple[float, float], float]]:
        """
        HSV uzayinda kirmizi bullseye merkezini ve cevrelendigi esmerkezli halka/siyah
        tahta sinirini dogrular. Odadaki rastgele kirmizi nesneleri elemek icin
        esmerkezli koyu tahta diski veya coklu halka kontrast yapisi zorunludur.
        """
        if frame is None or frame.ndim != 3:
            return None

        full_h, full_w = frame.shape[:2]
        ox, oy = 0, 0
        sub = frame
        if roi is not None:
            rx1 = max(0, int(math.floor(roi[0] - 0.10 * max(1.0, roi[2] - roi[0]))))
            ry1 = max(0, int(math.floor(roi[1] - 0.10 * max(1.0, roi[3] - roi[1]))))
            rx2 = min(full_w, int(math.ceil(roi[2] + 0.10 * max(1.0, roi[2] - roi[0]))))
            ry2 = min(full_h, int(math.ceil(roi[3] + 0.10 * max(1.0, roi[3] - roi[1]))))
            if (rx2 - rx1) >= 16 and (ry2 - ry1) >= 16:
                sub = frame[ry1:ry2, rx1:rx2]
                ox, oy = rx1, ry1

        h, w = sub.shape[:2]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)

        # Kirmizi bullseye maskesi (iki uctaki red tonlari)
        mask1 = cv2.inRange(hsv, np.array([0, 85, 55]), np.array([12, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([168, 85, 55]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(mask1, mask2)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(red_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # En belirgin dolu dairesel bullseye adayini sec
        best_bull = None
        best_score = 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 16.0:
                continue
            perim = cv2.arcLength(cnt, True)
            if perim <= 1e-5:
                continue
            circularity = (4.0 * math.pi * area) / (perim * perim)
            hull = cv2.convexHull(cnt)
            hull_area = max(1e-5, cv2.contourArea(hull))
            solidity = area / hull_area
            if circularity < 0.55 or solidity < 0.70:
                continue

            (bx, by), br = cv2.minEnclosingCircle(cnt)
            if br < 2.5 or br > min(w, h) * 0.15:
                continue

            # Dolu bullseye ile bos (hollow) kirmizi dis halkayi ayir
            icx, icy = int(round(bx)), int(round(by))
            ir = max(2, int(round(br * 0.75)))
            pr1, pr2 = max(0, icy - ir), min(h, icy + ir + 1)
            pc1, pc2 = max(0, icx - ir), min(w, icx + ir + 1)
            patch = red_mask[pr1:pr2, pc1:pc2]
            if patch.size == 0 or (np.count_nonzero(patch) / float(patch.size)) < 0.50:
                continue

            score = circularity * solidity * min(1.0, area / 80.0)
            if score > best_score:
                best_score = score
                best_bull = (float(bx), float(by), float(br))

        if best_bull is None:
            return None

        bull_cx, bull_cy, r_bull = best_bull

        # Tahta dis sinirini bul: koyu/siyah tahta diski icinde bullseye merkezi var mi?
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        dark_mask = cv2.inRange(gray, 0, 75)
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        board_cnts, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_board_r = None
        for bcnt in board_cnts:
            b_area = cv2.contourArea(bcnt)
            if b_area < math.pi * (r_bull * 3.0) ** 2:
                continue
            if cv2.pointPolygonTest(bcnt, (bull_cx, bull_cy), False) < 0:
                continue
            b_perim = cv2.arcLength(bcnt, True)
            if b_perim <= 1e-5:
                continue
            b_circ = (4.0 * math.pi * b_area) / (b_perim * b_perim)
            if b_circ < 0.40:
                continue
            (dcx, dcy), dr = cv2.minEnclosingCircle(bcnt)
            if math.hypot(dcx - bull_cx, dcy - bull_cy) <= dr * 0.35:
                if best_board_r is None or dr > best_board_r:
                    best_board_r = float(dr)

        # Esmerkezli halka dogrulamasi (rastgele kirmizi nesne hirsizligini engeller)
        ring_mask = np.zeros((h, w), dtype=np.uint8)
        outer_ring_r = int(round(min(max(r_bull * 5.0, (best_board_r or r_bull * 6.0) * 0.8), min(h, w) * 0.48)))
        inner_ring_r = max(1, int(round(r_bull * 1.3)))
        if outer_ring_r > inner_ring_r + 2:
            cv2.circle(ring_mask, (int(round(bull_cx)), int(round(bull_cy))), outer_ring_r, 255, -1)
            cv2.circle(ring_mask, (int(round(bull_cx)), int(round(bull_cy))), inner_ring_r, 0, -1)
            ring_vals = gray[ring_mask > 0]
        else:
            ring_vals = np.array([], dtype=np.uint8)

        if best_board_r is not None:
            if ring_vals.size < 20 or float(np.std(ring_vals)) < 15.0:
                return None
        else:
            if ring_vals.size < 30:
                return None
            contrast_span = float(np.percentile(ring_vals, 90) - np.percentile(ring_vals, 10))
            if float(np.std(ring_vals)) < 22.0 or contrast_span < 60.0:
                return None
            scale = CONFIG.board.board_radius_m / max(1e-4, CONFIG.board.bullseye_radius_m)
            best_board_r = float(np.clip(r_bull * scale, r_bull * 4.0, min(full_w, full_h) * 0.48))

        full_cx = bull_cx + ox
        full_cy = bull_cy + oy
        x1 = max(0.0, full_cx - best_board_r)
        y1 = max(0.0, full_cy - best_board_r)
        x2 = min(float(full_w - 1), full_cx + best_board_r)
        y2 = min(float(full_h - 1), full_cy + best_board_r)
        conf = float(np.clip(0.75 + 0.20 * min(1.0, best_score), 0.70, 0.96))
        return (x1, y1, x2, y2), (full_cx, full_cy), conf

    def detect(self, frame: np.ndarray, tilt_deg: Optional[float] = None) -> DartDetection:
        """Kare uzerinde dart tahtasini ve bullseye merkezini tespit eder."""
        if frame is None or frame.size == 0:
            return DartDetection()

        h, w = frame.shape[:2]
        cx_screen, cy_screen = w / 2.0, h / 2.0

        # 1. YOLOv8 Algilama (varsa)
        yolo_box = None
        yolo_conf = 0.0
        if self.model is not None:
            results = self.model.predict(
                source=frame,
                conf=self.conf_thresh,
                classes=self.target_classes,
                verbose=False,
                imgsz=CONFIG.camera.width,
            )
            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    conf = float(boxes.conf[i].cpu().item())
                    if conf > yolo_conf:
                        yolo_conf = conf
                        yolo_box = boxes.xyxy[i].cpu().numpy().tolist()

        # 2. Esmerkezli Bullseye CV Algilama (YOLO varsa ROI dene, basarisizsa tam kare yedegi)
        cv_res = self._detect_concentric_board_cv(frame, roi=yolo_box)
        if cv_res is None and yolo_box is not None:
            cv_res = self._detect_concentric_board_cv(frame, roi=None)

        best_box = None
        best_conf = 0.0
        exact_center = None

        if cv_res is not None:
            cv_box, bull_pt, cv_conf = cv_res
            best_box = list(cv_box)
            best_conf = cv_conf
            exact_center = bull_pt
            if yolo_box is not None:
                yx1, yy1, yx2, yy2 = yolo_box
                if yx1 <= bull_pt[0] <= yx2 and yy1 <= bull_pt[1] <= yy2:
                    best_conf = max(cv_conf, yolo_conf)
        elif yolo_box is not None:
            best_box = yolo_box
            best_conf = yolo_conf

        is_coasting = False
        if best_box is not None:
            self.lost_frames = 0
            curr_box = np.array(best_box, dtype=np.float32)
            if self.smooth_box is None:
                self.smooth_box = curr_box
            else:
                self.smooth_box = self.alpha * curr_box + (1.0 - self.alpha) * self.smooth_box

            x1, y1, x2, y2 = self.smooth_box.tolist()
            conf = best_conf
            detected = True
        else:
            self.lost_frames += 1
            if self.smooth_box is not None and self.lost_frames <= self.MAX_LOST_FRAMES:
                x1, y1, x2, y2 = self.smooth_box.tolist()
                conf = self.conf_thresh
                detected = True
                is_coasting = True
            else:
                self.smooth_box = None
                self.smooth_center = None
                return DartDetection(detected=False)

        board_w = max(1.0, x2 - x1)
        board_h = max(1.0, y2 - y1)
        board_radius_px = 0.25 * (board_w + board_h)

        if exact_center is not None:
            curr_c = np.array(exact_center, dtype=np.float32)
            if self.smooth_center is None:
                self.smooth_center = curr_c
            else:
                self.smooth_center = self.alpha * curr_c + (1.0 - self.alpha) * self.smooth_center
            aim_x, aim_y = float(self.smooth_center[0]), float(self.smooth_center[1])
        else:
            self.smooth_center = None
            aim_x = x1 + (board_w * 0.5)
            aim_y = y1 + (board_h * self.aim_center_ratio)

        err_x_norm = (aim_x - cx_screen) / cx_screen
        err_y_norm = (aim_y - cy_screen) / cy_screen

        fx = CONFIG.camera.compute_fx(w)
        fy = CONFIG.camera.compute_fy(h)
        err_pan_deg = math.degrees(math.atan((aim_x - cx_screen) / fx))
        err_tilt_deg = math.degrees(math.atan(-(aim_y - cy_screen) / fy))

        return DartDetection(
            detected=detected,
            bbox=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
            center_px=(int(round(aim_x)), int(round(aim_y))),
            confidence=float(conf),
            err_x_norm=float(err_x_norm),
            err_y_norm=float(err_y_norm),
            err_pan_deg=float(err_pan_deg),
            err_tilt_deg=float(err_tilt_deg),
            board_radius_px=float(board_radius_px),
            class_name="dartboard",
            is_coasting=is_coasting,
        )

    @staticmethod
    def _estimate_post_frame_shift(
        pre_frame: np.ndarray,
        post_frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        pre_center_px: Tuple[float, float],
        post_center_px: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        """
        Atis sonrasi servo geri donus kaymasini (MG996R backlash / pan trim)
        tahta merkezi + alt-piksel faz korelasyonu (phaseCorrelate) ile kestirir.
        Donus: (shift_x, shift_y) -> post_frame icindeki tahta konumu - pre_frame konumu.
        """
        h, w = pre_frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1_c = max(0, int(x1))
        y1_c = max(0, int(y1))
        x2_c = min(w, int(x2))
        y2_c = min(h, int(y2))
        roi_w = x2_c - x1_c
        roi_h = y2_c - y1_c
        if roi_w < 16 or roi_h < 16:
            return 0.0, 0.0

        # 1. Kaba kayma kestirimi (varsa yeni karedeki bullseye/tahta merkezinden)
        coarse_dx, coarse_dy = 0.0, 0.0
        if post_center_px is not None:
            cdx = float(post_center_px[0]) - float(pre_center_px[0])
            cdy = float(post_center_px[1]) - float(pre_center_px[1])
            max_coarse = max(60.0, 0.75 * max(roi_w, roi_h))
            if math.hypot(cdx, cdy) <= max_coarse:
                coarse_dx, coarse_dy = cdx, cdy

        # 2. Kaba hizalanmis post_frame uzerinde FFT faz korelasyonu ile alt-piksel ince ayar
        #    (Dart tam bullseye uzerini kapatsa bile tum tahta dokusundan dogru kaymayi bulur)
        if abs(coarse_dx) > 1e-3 or abs(coarse_dy) > 1e-3:
            M_coarse = np.array([[1.0, 0.0, -coarse_dx], [0.0, 1.0, -coarse_dy]], dtype=np.float32)
            post_coarse = cv2.warpAffine(
                post_frame, M_coarse, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        else:
            post_coarse = post_frame

        pre_sub = pre_frame[y1_c:y2_c, x1_c:x2_c]
        post_sub = post_coarse[y1_c:y2_c, x1_c:x2_c]
        pre_gray = (
            cv2.cvtColor(pre_sub, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if pre_sub.ndim == 3
            else pre_sub.astype(np.float32)
        )
        post_gray = (
            cv2.cvtColor(post_sub, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if post_sub.ndim == 3
            else post_sub.astype(np.float32)
        )

        # Pozlama kaymasini ve DC bilesenini cikararak faz korelasyonu zirvesini keskinlestir
        med_delta = float(np.median(post_gray - pre_gray))
        post_gray = post_gray - med_delta
        pre_zm = pre_gray - float(np.mean(pre_gray))
        post_zm = post_gray - float(np.mean(post_gray))

        hann = cv2.createHanningWindow((roi_w, roi_h), cv2.CV_32F)
        try:
            (ref_dx, ref_dy), response = cv2.phaseCorrelate(pre_zm * hann, post_zm * hann)
        except Exception:
            return coarse_dx, coarse_dy

        # OpenCV phaseCorrelate(src1, src2) src2'nin src1'e gore kaymasini dondurur
        max_refine = max(35.0, 0.35 * max(roi_w, roi_h))
        if response >= 0.20 and math.hypot(ref_dx, ref_dy) <= max_refine:
            return float(coarse_dx + ref_dx), float(coarse_dy + ref_dy)
        return float(coarse_dx), float(coarse_dy)

    @staticmethod
    def _dart_color_mask(bgr_roi: np.ndarray) -> np.ndarray:
        """
        Tahtada bulunmayan parlak sunger dart renklerini (mavi/camgobegi veya neon
        turuncu/sari) maskeleyerek dusuk kontrastta bile dart tespitini guclendirir.
        """
        hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, np.array([88, 75, 45]), np.array([138, 255, 255]))
        orange_mask = cv2.inRange(hsv, np.array([13, 115, 90]), np.array([34, 255, 255]))
        return cv2.bitwise_or(blue_mask, orange_mask)

    def detect_impact(
        self,
        pre_frame: np.ndarray,
        post_frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        bullseye_px: Optional[Tuple[int, int]] = None,
        post_bullseye_px: Optional[Tuple[int, int]] = None,
    ) -> ImpactScore:
        """
        Atis oncesi ve sonrasi kareyi tahta merkezinden alt-piksel hizalayip
        kare farki + dart renk guclendirmesi ile vurulan noktayi ve puani hesaplar.
        """
        if pre_frame is None or post_frame is None or pre_frame.shape != post_frame.shape:
            return ImpactScore()

        h, w = pre_frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1_c = max(0, int(x1))
        y1_c = max(0, int(y1))
        x2_c = min(w, int(x2))
        y2_c = min(h, int(y2))
        if x2_c <= x1_c + 4 or y2_c <= y1_c + 4:
            return ImpactScore()

        if bullseye_px is not None:
            bx, by = float(bullseye_px[0]), float(bullseye_px[1])
        else:
            bx = 0.5 * (x1 + x2)
            by = y1 + (y2 - y1) * self.aim_center_ratio

        # 1. Servo geri donus kaymasini telafi et (post_frame -> pre_frame hizalama)
        if post_bullseye_px is None and post_frame.ndim == 3:
            cv_post = self._detect_concentric_board_cv(post_frame)
            if cv_post is not None:
                post_bullseye_px = (int(round(cv_post[1][0])), int(round(cv_post[1][1])))

        shift_x, shift_y = self._estimate_post_frame_shift(
            pre_frame=pre_frame,
            post_frame=post_frame,
            bbox=bbox,
            pre_center_px=(bx, by),
            post_center_px=post_bullseye_px,
        )
        if abs(shift_x) > 0.15 or abs(shift_y) > 0.15:
            M_align = np.array([[1.0, 0.0, -shift_x], [0.0, 1.0, -shift_y]], dtype=np.float32)
            post_aligned = cv2.warpAffine(
                post_frame, M_align, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        else:
            post_aligned = post_frame

        pre_roi = pre_frame[y1_c:y2_c, x1_c:x2_c]
        post_roi = post_aligned[y1_c:y2_c, x1_c:x2_c]

        # 2. Dairesel tahta maskesi (kose arka plan kaymalarini ele)
        roi_h, roi_w = pre_roi.shape[:2]
        board_radius_px = max(10.0, 0.25 * ((x2 - x1) + (y2 - y1)))
        board_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.circle(
            board_mask,
            (int(round(bx - x1_c)), int(round(by - y1_c))),
            int(round(board_radius_px * 1.04)),
            255,
            -1,
        )

        # 3. Kamera otomatik pozlama (auto-exposure) kaymasini normalize et
        if pre_roi.ndim == 3 and np.any(board_mask > 0):
            pre_f = pre_roi.astype(np.float32)
            post_f = post_roi.astype(np.float32)
            for ch in range(3):
                med_delta = float(np.median(post_f[:, :, ch][board_mask > 0] - pre_f[:, :, ch][board_mask > 0]))
                if abs(med_delta) > 1.0:
                    post_f[:, :, ch] = np.clip(post_f[:, :, ch] - med_delta, 0.0, 255.0)
            post_norm = post_f.astype(np.uint8)
        else:
            post_norm = post_roi

        diff_bgr = cv2.absdiff(pre_roi, post_norm)
        diff = np.max(diff_bgr, axis=2) if diff_bgr.ndim == 3 else diff_bgr

        # 4. Yeni ortaya cikan parlak mavi/turuncu dart piksellerine yumusak destek
        if pre_roi.ndim == 3:
            new_dart_color = cv2.bitwise_and(
                self._dart_color_mask(post_norm),
                cv2.bitwise_not(self._dart_color_mask(pre_roi)),
            )
            diff = cv2.add(diff, (new_dart_color > 0).astype(np.uint8) * 28)

        diff = cv2.bitwise_and(diff, diff, mask=board_mask)
        diff = cv2.GaussianBlur(diff, (3, 3), 0)
        _, thresh = cv2.threshold(diff, 38, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return ImpactScore(hit_detected=False, score=0, ring_name="MISS")

        # En yuksek (alan * ortalama fark) skoruna sahip aday yeni saplanan darttir
        best_cnt = None
        best_strength = 0.0
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < 8.0:
                continue
            c_mask = np.zeros_like(thresh)
            cv2.drawContours(c_mask, [cnt], -1, 255, -1)
            mean_val = float(cv2.mean(diff, mask=c_mask)[0])
            strength = area * mean_val
            if strength > best_strength:
                best_strength = strength
                best_cnt = cnt

        if best_cnt is None:
            return ImpactScore(hit_detected=False, score=0, ring_name="MISS")

        M = cv2.moments(best_cnt)
        if M["m00"] > 1e-5:
            imp_x = x1_c + (M["m10"] / M["m00"])
            imp_y = y1_c + (M["m01"] / M["m00"])
        else:
            rx, ry, rw, rh = cv2.boundingRect(best_cnt)
            imp_x = x1_c + rx + rw * 0.5
            imp_y = y1_c + ry + rh * 0.5

        m_per_px = CONFIG.board.board_radius_m / board_radius_px

        dx_m = float((imp_x - bx) * m_per_px)
        dy_m = float((by - imp_y) * m_per_px)  # Yukari +Z/Y yonu
        radial_err_m = float(math.hypot(dx_m, dy_m))
        score, ring_name = compute_dartboard_score(radial_err_m)

        return ImpactScore(
            hit_detected=True,
            score=score,
            ring_name=ring_name,
            radial_err_m=radial_err_m,
            dx_m=dx_m,
            dy_m=dy_m,
            impact_px=(int(round(imp_x)), int(round(imp_y))),
        )
