"""
================================================================================
MODUL: TURRET DART TELEMETRI KAYIT MOTORU (DART TELEMETRY)
================================================================================
Gercek donanim calismasi sirasinda 20-dilim hedefleme, ruzgar/yukseklik trimleri,
atis puanlari ve kilit durumunu tamponlu CSV ve olay gunlugu olarak
<repo_root>/logs/turret_dart/YYYY-MM-DD/ dizinine kaydeder.
================================================================================
"""

from dataclasses import dataclass, fields
import csv
from datetime import datetime
from pathlib import Path
import time


@dataclass
class DartTelemetryRow:
    """Turret Dart telemetri satiri veri yapisi."""

    frame_id: int = 0
    time_sec: float = 0.0
    dt: float = 0.0
    fps: float = 0.0
    board_detected: int = 0
    confidence: float = 0.0
    distance_m: float = 0.0
    err_pan_deg: float = 0.0
    err_tilt_deg: float = 0.0
    is_locked: int = 0
    lock_ratio: float = 0.0
    firing: int = 0
    is_estop: int = 0
    speed_mps: float = 0.0
    tilt_offset_deg: float = 0.0
    target_label: str = "BULL"
    wind_mps: float = 0.0
    pan_trim_deg: float = 0.0
    tilt_trim_deg: float = 0.0
    last_score: int = 0
    total_score: int = 0
    last_ring: str = "-"
    lidar_valid: int = 0
    lidar_strength: int = 0

    def to_list(self):
        return [getattr(self, f.name) for f in fields(self)]


class DartTelemetryLogger:
    """Tamponlu CSV + olay gunlugu kaydedici (logs/turret_dart/YYYY-MM-DD/)."""

    @staticmethod
    def default_log_dir(date_str=None) -> Path:
        base_dir = Path(__file__).resolve().parents[1]
        folder = date_str or datetime.now().strftime("%Y-%m-%d")
        return base_dir / "logs" / "turret_dart" / folder

    def __init__(self, output_dir=None, filename_prefix="dart_telemetry"):
        if output_dir is None:
            output_dir = self.default_log_dir()

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = self.output_dir / f"{filename_prefix}_{self.session_id}.csv"
        self.events_path = self.output_dir / f"{filename_prefix}_{self.session_id}_events.csv"

        self.start_time = None
        self.buffer = []
        self.buffer_flush_size = 30
        self.total_records = 0
        self.frame_id_counter = 0
        self.last_frame_id = 0
        self.is_active = True

        self.headers = [f.name for f in fields(DartTelemetryRow)]
        self.csv_file = open(self.csv_path, mode="w", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(self.headers)
        self.csv_file.flush()

        self.events_file = open(self.events_path, mode="w", newline="", encoding="utf-8")
        self.events_writer = csv.writer(self.events_file)
        self.events_writer.writerow(["time_sec", "frame_id", "category", "message"])
        self.events_file.flush()

    def log_frame(self, status, dt: float, fps: float, frame_id=None) -> None:
        if not self.is_active:
            return
        now = time.monotonic()
        if self.start_time is None:
            self.start_time = now
        self.frame_id_counter += 1
        fid = int(frame_id) if frame_id is not None else self.frame_id_counter
        self.last_frame_id = fid

        row = DartTelemetryRow(
            frame_id=fid,
            time_sec=round(now - self.start_time, 4),
            dt=round(float(dt), 4),
            fps=round(float(fps), 2),
            board_detected=1 if status.board_detected else 0,
            confidence=round(float(status.confidence), 4),
            distance_m=round(float(status.distance_m), 4),
            err_pan_deg=round(float(status.err_pan_deg), 3),
            err_tilt_deg=round(float(status.err_tilt_deg), 3),
            is_locked=1 if status.is_locked else 0,
            lock_ratio=round(float(status.lock_ratio), 3),
            firing=1 if status.firing else 0,
            is_estop=1 if status.is_estop else 0,
            speed_mps=round(float(status.speed_mps), 3),
            tilt_offset_deg=round(float(status.tilt_offset_deg), 3),
            target_label=str(status.target_label),
            wind_mps=round(float(status.wind_mps), 3),
            pan_trim_deg=round(float(status.pan_trim_deg), 3),
            tilt_trim_deg=round(float(status.tilt_trim_deg), 3),
            last_score=int(status.last_score),
            total_score=int(status.total_score),
            last_ring=str(status.last_ring),
            lidar_valid=1 if status.lidar_valid else 0,
            lidar_strength=int(status.lidar_strength),
        )
        self.buffer.append(row.to_list())
        self.total_records += 1
        if len(self.buffer) >= self.buffer_flush_size:
            self._flush()

    def log_event(self, category: str, message: str) -> None:
        if not self.is_active:
            return
        now = time.monotonic()
        t_sec = round(now - self.start_time, 4) if self.start_time is not None else 0.0
        self.events_writer.writerow([t_sec, self.last_frame_id, category, message])
        self.events_file.flush()

    def _flush(self) -> None:
        if self.buffer and self.csv_file and not self.csv_file.closed:
            self.csv_writer.writerows(self.buffer)
            self.csv_file.flush()
            self.buffer.clear()

    def close(self) -> None:
        if not self.is_active:
            return
        self.is_active = False
        try:
            self._flush()
        finally:
            if self.csv_file and not self.csv_file.closed:
                self.csv_file.close()
            if self.events_file and not self.events_file.closed:
                self.events_file.close()
