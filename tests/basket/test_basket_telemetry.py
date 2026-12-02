"""BasketTelemetryLogger CSV ve taktiksel olay (event) kayit testleri."""
import csv
import math

from turret_basket.basket_manager import BasketStatus
from turret_basket.telemetry import BasketTelemetryLogger


def test_basket_telemetry_logger_writes_csv_and_events(tmp_path):
    """BasketTelemetryLogger varsayilan tarihli dizin ve CSV/event yazimini dogrular."""
    default_dir = BasketTelemetryLogger.default_log_dir("2026-11-28")
    assert default_dir.parts[-3:] == ("logs", "turret_basket", "2026-11-28")

    logger = BasketTelemetryLogger(output_dir=tmp_path)
    status = BasketStatus(
        cup_detected=True,
        bbox=(280, 200, 360, 280),
        confidence=0.91,
        distance_m=1.65,
        err_pan_deg=0.15,
        err_tilt_deg=-0.05,
        is_locked=True,
        firing=False,
        is_estop=False,
        lock_ratio=1.0,
        speed_mps=5.2,
        tilt_offset_deg=22.4,
        center_px=(320, 240),
        lidar_valid=True,
        lidar_strength=1200,
    )
    logger.log_frame(status=status, dt=0.033, fps=30.0)
    logger.log_event("SHOT", "BASKET_ATTEMPT")
    logger.close()

    with open(logger.csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["cup_detected"] == "1"
    assert rows[0]["is_locked"] == "1"
    assert math.isclose(float(rows[0]["distance_m"]), 1.65, abs_tol=1e-4)

    with open(logger.events_path, newline="", encoding="utf-8") as efh:
        evt_rows = list(csv.DictReader(efh))
    assert len(evt_rows) == 1
    assert evt_rows[0]["category"] == "SHOT"
