"""Dart Kategori 6: DartTelemetryLogger CSV ve Olay Kayit Testleri."""
import csv

from turret_dart.dart_manager import DartStatus
from turret_dart.telemetry import DartTelemetryLogger


def test_dart_telemetry_logger_writes_csv_and_events(tmp_path):
    """DartTelemetryLogger varsayilan tarihli dizin ve CSV/event yazimini dogrular."""
    default_dir = DartTelemetryLogger.default_log_dir("2026-11-28")
    assert default_dir.parts[-3:] == ("logs", "turret_dart", "2026-11-28")

    logger = DartTelemetryLogger(output_dir=tmp_path)
    status = DartStatus(
        board_detected=True,
        bbox=(200, 140, 440, 380),
        confidence=0.95,
        distance_m=1.80,
        err_pan_deg=0.10,
        err_tilt_deg=0.08,
        is_locked=True,
        firing=False,
        is_estop=False,
        lock_ratio=1.0,
        speed_mps=10.0,
        tilt_offset_deg=1.45,
        center_px=(320, 260),
        last_score=60,
        total_score=110,
        last_ring="T20",
        target_label="T20",
        wind_mps=-0.5,
        pan_trim_deg=0.32,
        tilt_trim_deg=-0.12,
        lidar_valid=True,
        lidar_strength=1450,
    )
    logger.log_frame(status=status, dt=0.033, fps=30.0)
    logger.log_event("SCORE", "T20:+60")
    logger.close()

    with open(logger.csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["target_label"] == "T20"
    assert rows[0]["last_score"] == "60"
    assert rows[0]["total_score"] == "110"
    assert rows[0]["last_ring"] == "T20"

    with open(logger.events_path, newline="", encoding="utf-8") as efh:
        evt_rows = list(csv.DictReader(efh))
    assert len(evt_rows) == 1
    assert evt_rows[0]["category"] == "SCORE"
