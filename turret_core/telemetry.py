"""
================================================================================
MODUL: ORTAK TAMPONLU TELEMETRI KAYIT TABANI (TURRET CORE TELEMETRY)
================================================================================
Uc gorev icin guvenli `resolve_log_root()` (editable olmayan wheel kurulumunda
asla `site-packages/logs/` icine yazmaz) ve tamponlu CSV + `_events.csv`
yazici taban sinifini saglar.
================================================================================
"""

from __future__ import annotations

import csv
from dataclasses import fields
from datetime import datetime
from pathlib import Path
import time
from typing import Any, Optional

from turret_core.paths import resolve_runtime_root


def resolve_log_root(mission_subdir: str, date_str: Optional[str] = None) -> Path:
    """Goreve ozel varsayilan log dizinini dondurur: <runtime_root>/logs/<mission>/YYYY-MM-DD."""
    base_dir = resolve_runtime_root(Path(__file__).resolve())
    folder = date_str or datetime.now().strftime("%Y-%m-%d")
    return base_dir / "logs" / mission_subdir / folder


class BufferedTelemetryBase:
    """Tamponlu CSV + olay gunlugu kaydedici taban sinifi."""

    _MISSION_SUBDIR = "turret"
    _ROW_CLASS: type[Any] = object
    _DEFAULT_PREFIX = "telemetry"

    @classmethod
    def default_log_dir(cls, date_str: Optional[str] = None) -> Path:
        return resolve_log_root(cls._MISSION_SUBDIR, date_str=date_str)

    def __init__(self, output_dir=None, filename_prefix: Optional[str] = None):
        if output_dir is None:
            output_dir = self.default_log_dir()

        prefix = self._DEFAULT_PREFIX if filename_prefix is None else filename_prefix
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = self.output_dir / f"{prefix}_{self.session_id}.csv"
        self.events_path = self.output_dir / f"{prefix}_{self.session_id}_events.csv"

        self.start_time: Optional[float] = None
        self.buffer: list[list[Any]] = []
        self.buffer_flush_size = 30
        self.total_records = 0
        self.frame_id_counter = 0
        self.last_frame_id = 0
        self.is_active = True

        self.headers = [f.name for f in fields(self._ROW_CLASS)]
        self.csv_file = open(self.csv_path, mode="w", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(self.headers)
        self.csv_file.flush()

        self.events_file = open(self.events_path, mode="w", newline="", encoding="utf-8")
        self.events_writer = csv.writer(self.events_file)
        self.events_writer.writerow(["time_sec", "frame_id", "category", "message"])
        self.events_file.flush()

    def _build_row(self, fid: int, time_sec: float, status: Any, dt: float, fps: float) -> Any:
        raise NotImplementedError

    def log_frame(self, status: Any, dt: float, fps: float, frame_id=None) -> None:
        if not self.is_active:
            return
        now = time.monotonic()
        if self.start_time is None:
            self.start_time = now
        self.frame_id_counter += 1
        fid = int(frame_id) if frame_id is not None else self.frame_id_counter
        self.last_frame_id = fid

        row = self._build_row(fid, round(now - self.start_time, 4), status, dt, fps)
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

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


__all__ = ["resolve_log_root", "BufferedTelemetryBase"]
