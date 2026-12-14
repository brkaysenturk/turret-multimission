"""
================================================================================
MODUL: DART TAHTASI 20-DILIM HEDEF GEOMETRISI VE PUANLAMA (SSOT)
================================================================================
38.0 cm (r = 19.0 cm) dart tahtasinin tum 20 dilim ve halka geometrisini tek
kaynakta toplar:
- Klavyeden secilen hedef puan/dilimi (BULL, T20, D16, T19, S18 vb.) tahta
  merkezine gore (dx_m, dz_m) metre ofsetine cevirir.
- YOLO kutusu (x1, y1, x2, y2) uzerinden hedef dilimin piksel koordinatini
  mesafeden bagimsiz ve perspektif uyumlu hesaplar.
- 2B vurus koordinatindan (dx_m, dz_m) gercek dart dilimi ve puanini okur.
================================================================================
"""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

from turret_dart.config import CONFIG


# Standart saat yonunde dart tahtasi dilim siralamasi (20 tam tepede = 90 deg)
DARTBOARD_NUMBERS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]

# turret_dart/config.py (SSOT) ve dartboard_38cm_a2_print.pdf ile birebir 1:1 olculer (metre)
R_BOARD_M = CONFIG.board.board_radius_m
R_DOUBLE_OUT_M = CONFIG.board.double_ring_radius_m
R_DOUBLE_IN_M = R_DOUBLE_OUT_M - 0.012
R_TRIPLE_OUT_M = CONFIG.board.triple_ring_radius_m
R_TRIPLE_IN_M = R_TRIPLE_OUT_M - 0.012
R_OUTER_BULL_M = CONFIG.board.outer_bull_radius_m
R_INNER_BULL_M = CONFIG.board.bullseye_radius_m

# Halka orta yaricaplari (nisan merkezleri)
R_DOUBLE_MID_M = 0.5 * (R_DOUBLE_IN_M + R_DOUBLE_OUT_M)   # 13.4 cm
R_TRIPLE_MID_M = 0.5 * (R_TRIPLE_IN_M + R_TRIPLE_OUT_M)   # 8.4 cm
R_SINGLE_MID_M = 0.5 * (R_TRIPLE_OUT_M + R_DOUBLE_IN_M)   # 10.9 cm


@dataclass(frozen=True)
class DartTargetSpec:
    """Secili dart tahtasi hedef noktasi."""
    label: str
    dx_m: float
    dz_m: float
    expected_points: int


def _sector_angle_deg(sector_num: int) -> float:
    idx = DARTBOARD_NUMBERS.index(sector_num)
    return 90.0 - idx * 18.0


def parse_target_spec(spec: str) -> Optional[DartTargetSpec]:
    """
    Metin veya puan girisini hedef koordinatina cevirir.
    Ornekler: 'BULL', '50', 'OBULL', '25', 'T20', '60', 'D16', '32', 'S18', '18'.
    """
    raw = str(spec).strip().upper().replace(" ", "")
    if not raw:
        return None
    if raw in ("BULL", "BULLSEYE", "DBULL", "50", "B"):
        return DartTargetSpec("BULL", 0.0, 0.0, 50)
    if raw in ("OBULL", "OUTERBULL", "SBULL", "25"):
        return DartTargetSpec("OBULL", 0.0, 0.0235, 25)

    # Dilim oneki: T20, D16, S19
    if raw[0] in ("T", "D", "S") and raw[1:].isdigit():
        num = int(raw[1:])
        if 1 <= num <= 20:
            ang = math.radians(_sector_angle_deg(num))
            if raw[0] == "T":
                r, pts = R_TRIPLE_MID_M, 3 * num
            elif raw[0] == "D":
                r, pts = R_DOUBLE_MID_M, 2 * num
            else:
                r, pts = R_SINGLE_MID_M, num
            return DartTargetSpec(f"{raw[0]}{num}", r * math.cos(ang), r * math.sin(ang), pts)

    # Saf sayisal puan girisi (orn. 60 -> T20, 57 -> T19, 40 -> D20, 32 -> D16, 18 -> S18)
    if raw.isdigit():
        pts = int(raw)
        if 1 <= pts <= 20:
            return parse_target_spec(f"S{pts}")
        if pts % 3 == 0 and 1 <= (pts // 3) <= 20:
            return parse_target_spec(f"T{pts // 3}")
        if pts % 2 == 0 and 1 <= (pts // 2) <= 20:
            return parse_target_spec(f"D{pts // 2}")
    return None


PRESET_TARGETS: Dict[int, DartTargetSpec] = {
    1: parse_target_spec("BULL"),
    2: parse_target_spec("T20"),
    3: parse_target_spec("D20"),
    4: parse_target_spec("T19"),
    5: parse_target_spec("T18"),
    6: parse_target_spec("D16"),
}


def target_spec_radius_m(spec: Optional[DartTargetSpec]) -> float:
    """Secili dart hedef diliminin fiziksel kabul yaricapini (metre) dondurur."""
    if spec is None or not getattr(spec, "label", None):
        return float(R_INNER_BULL_M)
    lbl = str(spec.label).strip().upper()
    if lbl in ("BULL", "BULLSEYE", "DBULL"):
        return float(R_INNER_BULL_M)
    if lbl in ("OBULL", "OUTERBULL", "SBULL"):
        return float(R_OUTER_BULL_M)
    if lbl.startswith("T"):
        return 0.022
    if lbl.startswith("D"):
        return 0.024
    if lbl.startswith("S"):
        return 0.035
    return float(R_INNER_BULL_M)


def target_offset_to_pixel(
    bbox: Tuple[int, int, int, int],
    board_center_px: Tuple[int, int],
    dx_m: float,
    dz_m: float,
    board_radius_m: float = R_BOARD_M,
) -> Tuple[int, int]:
    """
    Tahta kutusunun piksel boyutunu gercek 19.0 cm yaricapla oranlayarak
    secili dilimin (dx_m, dz_m) goruntu uzerindeki piksel merkezini doner.
    Goruntu Y ekseni asagi artar => +dz_m yukari (-Y) yonde kaydirir.
    """
    x1, y1, x2, y2 = bbox
    rx_px = max(10.0, 0.5 * float(x2 - x1))
    ry_px = max(10.0, 0.5 * float(y2 - y1))
    aim_x = float(board_center_px[0]) + (float(dx_m) / board_radius_m) * rx_px
    aim_y = float(board_center_px[1]) - (float(dz_m) / board_radius_m) * ry_px
    return int(round(aim_x)), int(round(aim_y))


def score_board_impact_2d(dx_m: float, dz_m: float) -> Tuple[int, str]:
    """2B tahta koordinatindan (dx_m: +sag, dz_m: +yukari) gercek 20-dilim puanini hesaplar."""
    r = math.hypot(float(dx_m), float(dz_m))
    if r <= R_INNER_BULL_M:
        return 50, "BULLSEYE"
    if r <= R_OUTER_BULL_M:
        return 25, "OBULL"
    if r > R_DOUBLE_OUT_M:
        if r <= R_BOARD_M:
            return 0, "OUTER_RIM"
        return 0, "MISS"

    # Aci: +Z (tepe = 20) 0 derece olacak sekilde saat yonunde [0, 360)
    cw_deg = (math.degrees(math.atan2(float(dx_m), float(dz_m))) + 360.0) % 360.0
    sector_idx = int(((cw_deg + 9.0) % 360.0) // 18.0)
    num = DARTBOARD_NUMBERS[sector_idx]

    if R_TRIPLE_IN_M <= r <= R_TRIPLE_OUT_M:
        return 3 * num, f"T{num}"
    if R_DOUBLE_IN_M <= r <= R_DOUBLE_OUT_M:
        return 2 * num, f"D{num}"
    return num, f"S{num}"
