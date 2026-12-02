#!/usr/bin/env python3
"""
================================================================================
KALIBRASYON TESTI: PWM <-> GERCEK DART HIZI ICIN SABIT (0, 0) ATIS TEZGAHI
================================================================================
Mevcut birlesik STM32 firmware'i (`stm32/`) ile dogrudan calisir; karti tekrar
flaslamaya veya kamera acmaya gerek yoktur.

Ozellikler:
  - Tareti STM32 telemetrisini okuyarak mekanik (0.0, 0.0) noktasina sabitler.
  - 50 Hz arka plan paket dongusu ile 300 ms STM32 heartbeat watchdog'unu besler.
  - Klavyeden 50..255 araliginda PWM girisi alir (STM32 alt siniri: 50).
  - `Y`: Secilen PWM'de volani spin-up yapar (~1.0 s) ve tek 80 ms solenoid
         darbesiyle dart atar, ardindan volanlari kapatir.
  - `N`: Aktif atisi / spin-up'i aninda iptal eder ve volanlari durdurur.
  - `SPACE`: Mandalli E-Stop (motorlari aninda keser ve merkeze kilitler).
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import select
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - Windows fallback
    termios = None
    tty = None


class _NonBlockingKeyReader:
    """Windows (`msvcrt`) ve POSIX (`termios`+`select`) icin bloklamayan tek-tus okuyucusu."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._old_attrs = None

    def __enter__(self) -> "_NonBlockingKeyReader":
        if msvcrt is None and termios is not None and tty is not None and sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
            self._old_attrs = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is not None and self._old_attrs is not None and termios is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            self._fd = None
            self._old_attrs = None

    def poll_key(self) -> Optional[str]:
        if msvcrt is not None:
            if not msvcrt.kbhit():
                return None
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                if msvcrt.kbhit():
                    _ = msvcrt.getwch()
                return None
            return ch
        if self._fd is not None:
            ready, _, _ = select.select([sys.stdin], [], [], 0.0)
            if ready:
                return sys.stdin.read(1)
        return None

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_fcs.fcs_comm import FCSCommunicator
from turret_fcs.protocol import (
    STATE_ESTOP,
    STATE_FIRING,
    STATE_LOCKED,
    STATE_TRACKING,
)


MIN_FIRE_PWM = 50       # stm32/Core/Inc/flywheel_solenoid.h -> FLYWHEEL_MIN_FIRE_DUTY
MAX_FIRE_PWM = 255
DEFAULT_PWM = 150
DEFAULT_SPINUP_S = 1.0
DEFAULT_FIRE_S = 0.16   # STM32 100 Hz dongude en az bir FIRING paketi yakalamak icin
DEFAULT_COOLDOWN_S = 0.30

CENTER_DEADBAND_DEG = 0.15
CENTER_MAX_STEP_DEG = 0.8   # 50 Hz'de 40 deg/s (STM32 45 deg/s sinirinin altinda)
CENTER_READY_TOL_DEG = 0.6


class PWMFireBench:
    """Kamerasiz (0, 0) PWM kalibrasyon atis durum makinesi."""

    def __init__(
        self,
        initial_pwm: int = DEFAULT_PWM,
        spinup_s: float = DEFAULT_SPINUP_S,
        fire_s: float = DEFAULT_FIRE_S,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        require_centered: bool = True,
    ) -> None:
        self.spinup_s = float(spinup_s)
        self.fire_s = float(fire_s)
        self.cooldown_s = float(cooldown_s)
        self.require_centered = bool(require_centered)

        self.target_pwm = DEFAULT_PWM
        self.active_pwm = DEFAULT_PWM
        self.phase = "IDLE"
        self.phase_start_s = 0.0
        self.is_estop = False
        self.shot_count = 0
        self.last_pan_deg: Optional[float] = None
        self.last_tilt_deg: Optional[float] = None

        ok, msg = self.set_pwm(initial_pwm)
        if not ok:
            raise ValueError(msg)

    def set_pwm(self, pwm: int) -> tuple[bool, str]:
        if self.phase != "IDLE":
            return False, f"Atis sekansi ({self.phase}) sirasinda PWM degistirilemez."
        try:
            val = int(pwm)
        except (TypeError, ValueError):
            return False, "Gecersiz PWM degeri (tam sayi girin)."

        if val < MIN_FIRE_PWM or val > MAX_FIRE_PWM:
            return (
                False,
                f"PWM {MIN_FIRE_PWM}..{MAX_FIRE_PWM} araliginda olmalidir "
                f"(STM32 FLYWHEEL_MIN_FIRE_DUTY={MIN_FIRE_PWM}; 0 ise 217 varsayilanina duser).",
            )
        self.target_pwm = val
        duty_pct = (val / 255.0) * 100.0
        return True, f"Hedef PWM ayarlandi: {val}/255 (%{duty_pct:.1f})"

    def adjust_pwm(self, delta: int) -> tuple[bool, str]:
        clamped = max(MIN_FIRE_PWM, min(MAX_FIRE_PWM, self.target_pwm + int(delta)))
        return self.set_pwm(clamped)

    @staticmethod
    def is_centered(pan_deg: Optional[float], tilt_deg: Optional[float]) -> bool:
        if pan_deg is None or tilt_deg is None:
            return True
        return abs(pan_deg) <= CENTER_READY_TOL_DEG and abs(tilt_deg) <= CENTER_READY_TOL_DEG

    @staticmethod
    def compute_center_step(
        pan_deg: Optional[float],
        tilt_deg: Optional[float],
    ) -> tuple[float, float]:
        """STM32 ham delta komutunu (terslemesiz) (0.0, 0.0) noktasina surer."""
        if pan_deg is None or abs(pan_deg) <= CENTER_DEADBAND_DEG:
            d_pan = 0.0
        else:
            d_pan = max(-CENTER_MAX_STEP_DEG, min(CENTER_MAX_STEP_DEG, -float(pan_deg)))

        if tilt_deg is None or abs(tilt_deg) <= CENTER_DEADBAND_DEG:
            d_tilt = 0.0
        else:
            d_tilt = max(-CENTER_MAX_STEP_DEG, min(CENTER_MAX_STEP_DEG, -float(tilt_deg)))
        return d_pan, d_tilt

    def trigger_fire(self, now: float) -> tuple[bool, str]:
        if self.is_estop or self.phase == "ESTOP":
            return False, "E-STOP aktif! Once SPACE ile E-STOP'u kaldirin."
        if self.phase != "IDLE":
            return False, f"Zaten aktif fazda ({self.phase}); bitmesini bekleyin veya N ile iptal edin."
        if (
            self.require_centered
            and self.last_pan_deg is not None
            and not self.is_centered(self.last_pan_deg, self.last_tilt_deg)
        ):
            return (
                False,
                f"Taret henuz (0, 0) noktasinda degil "
                f"(pan={self.last_pan_deg:+.2f} deg, tilt={self.last_tilt_deg:+.2f} deg).",
            )

        self.active_pwm = self.target_pwm
        self.phase = "SPINUP"
        self.phase_start_s = float(now)
        return (
            True,
            f"SPINUP basladi: PWM={self.active_pwm}/255 ({self.spinup_s:.2f} s sonra ates)",
        )

    def abort(self) -> bool:
        if self.phase in ("SPINUP", "FIRING", "COOLDOWN"):
            self.phase = "IDLE"
            return True
        return False

    def toggle_estop(self) -> bool:
        self.is_estop = not self.is_estop
        self.phase = "ESTOP" if self.is_estop else "IDLE"
        return self.is_estop

    def step(
        self,
        now: float,
        servo_pan: Optional[float],
        servo_tilt: Optional[float],
    ) -> tuple[float, float, int, int, bool]:
        """Tek bir kontrol adimini ilerletir -> (d_pan, d_tilt, state, speed_pwm, just_fired)."""
        self.last_pan_deg = servo_pan
        self.last_tilt_deg = servo_tilt

        if self.is_estop or self.phase == "ESTOP":
            return 0.0, 0.0, STATE_ESTOP, 0, False

        if self.phase == "IDLE":
            d_pan, d_tilt = self.compute_center_step(servo_pan, servo_tilt)
            return d_pan, d_tilt, STATE_TRACKING, 0, False

        elapsed = float(now) - self.phase_start_s

        if self.phase == "SPINUP":
            if elapsed >= self.spinup_s:
                self.phase = "FIRING"
                self.phase_start_s = float(now)
                self.shot_count += 1
                return 0.0, 0.0, STATE_FIRING, self.active_pwm, True
            return 0.0, 0.0, STATE_LOCKED, self.active_pwm, False

        if self.phase == "FIRING":
            if elapsed >= self.fire_s:
                self.phase = "COOLDOWN"
                self.phase_start_s = float(now)
                return 0.0, 0.0, STATE_TRACKING, 0, False
            return 0.0, 0.0, STATE_FIRING, self.active_pwm, False

        if self.phase == "COOLDOWN":
            if elapsed >= self.cooldown_s:
                self.phase = "IDLE"
            return 0.0, 0.0, STATE_TRACKING, 0, False

        self.phase = "IDLE"
        return 0.0, 0.0, STATE_TRACKING, 0, False


def _append_shot_log(
    csv_path: Path,
    shot_id: int,
    pwm: int,
    spinup_s: float,
    pan_deg: Optional[float],
    tilt_deg: Optional[float],
    voltage_v: Optional[float],
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(
                [
                    "timestamp_utc",
                    "shot_id",
                    "pwm",
                    "duty_pct",
                    "spinup_s",
                    "pan_deg",
                    "tilt_deg",
                    "voltage_v",
                ]
            )
        writer.writerow(
            [
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                shot_id,
                pwm,
                round((pwm / 255.0) * 100.0, 2),
                round(spinup_s, 3),
                "" if pan_deg is None else round(pan_deg, 2),
                "" if tilt_deg is None else round(tilt_deg, 2),
                "" if voltage_v is None else round(voltage_v, 3),
            ]
        )


def _print_banner(bench: PWMFireBench, port_label: str, voltage_v: Optional[float]) -> None:
    v_txt = f"{voltage_v:.2f} V" if voltage_v is not None else "Belirtilmedi"
    print("=" * 72)
    print("TURRET PWM <-> HIZ KALIBRASYON ATIS TEZGAHI (0, 0 SABIT)")
    print("=" * 72)
    print(f"Port         : {port_label}")
    print(f"Aktif PWM    : {bench.target_pwm}/255 (%{bench.target_pwm / 255.0 * 100.0:.1f})")
    print(f"Spin-up      : {bench.spinup_s:.2f} s | Pil/Kaynak: {v_txt}")
    print("-" * 72)
    print("Kontroller:")
    print("  [0-9] + Enter : PWM degeri gir (50..255)")
    print("  [+] / [-]     : PWM +/- 10 adim   |  []] / [[] : PWM +/- 5 adim")
    print("  [Y]           : Volani dondurup ATES ET (tek 80 ms solenoid darbesi)")
    print("  [N]           : Atisi / spin-up'i aninda IPTAL ET")
    print("  [SPACE]       : E-STOP ac / kapat")
    print("  [Q] / [ESC]   : Guvenli cikis")
    print("=" * 72)


def run_cli(args: argparse.Namespace) -> int:
    has_posix_tty = termios is not None and tty is not None and sys.stdin.isatty()
    if msvcrt is None and not has_posix_tty and not args.dry_run:
        print("[HATA] Etkilesimli klavye okuma icin TTY gereklidir.")
        return 1

    bench = PWMFireBench(
        initial_pwm=args.pwm,
        spinup_s=args.spinup,
        require_centered=not args.no_center_check,
    )
    comm = None if args.dry_run else FCSCommunicator(port=args.port, baudrate=args.baudrate)
    log_csv = Path(args.log_csv) if args.log_csv else None

    lock = threading.Lock()
    stop_event = threading.Event()

    port_label = "DRY-RUN (Simule)"
    if comm is not None:
        port_label = comm.port if comm.is_connected else "Araniyor (ST-Link 0483)..."
    _print_banner(bench, port_label, args.voltage)

    def tx_worker() -> None:
        next_tick = time.monotonic()
        while not stop_event.is_set():
            now = time.monotonic()
            pan_deg, tilt_deg = (0.0, 0.0) if comm is None else comm.get_servo_angles()
            with lock:
                d_pan, d_tilt, state, speed_pwm, just_fired = bench.step(now, pan_deg, tilt_deg)
                shot_id = bench.shot_count
                active_pwm = bench.active_pwm
                spinup_s = bench.spinup_s

            if comm is not None:
                comm.send(d_pan, d_tilt, state, speed_pwm=speed_pwm)

            if just_fired:
                print(f"\n[ATES #{shot_id}] PWM={active_pwm}/255 -> Solenoid tetiklendi!")
                if log_csv is not None:
                    _append_shot_log(log_csv, shot_id, active_pwm, spinup_s, pan_deg, tilt_deg, args.voltage)

            next_tick += 0.02  # 50 Hz (300 ms watchdog'a karsi bol guvenlik marji)
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                next_tick = time.monotonic()

    worker = threading.Thread(target=tx_worker, daemon=True)
    worker.start()

    pwm_buffer = ""
    last_status_t = 0.0

    try:
        with _NonBlockingKeyReader() as key_reader:
            while not stop_event.is_set():
                now = time.monotonic()
                if now - last_status_t >= 0.25:
                    last_status_t = now
                    if comm is None:
                        conn_txt = "DRY"
                        ang_txt = "Pan=+0.0° Tilt=+0.0°"
                    else:
                        conn_txt = f"OK({comm.port})" if comm.is_connected else "BAGLANTI YOK"
                        p_deg, t_deg = comm.get_servo_angles()
                        ang_txt = (
                            "Telemetri bekleniyor"
                            if p_deg is None or t_deg is None
                            else f"Pan={p_deg:+.1f}° Tilt={t_deg:+.1f}°"
                        )
                    with lock:
                        line = (
                            f"\r[{conn_txt}] {ang_txt} | Faz={bench.phase:<8} | "
                            f"PWM={bench.target_pwm:>3}/255 | Atis={bench.shot_count:<2} | "
                            f"Giris: {pwm_buffer:<4}"
                        )
                    print(line, end="", flush=True)

                ch = key_reader.poll_key()
                if ch is not None:
                    if ch in ("q", "Q", "\x1b"):
                        print("\n[CIKIS] Volanlar kapatiliyor...")
                        break

                    if ch == " ":
                        with lock:
                            estop = bench.toggle_estop()
                        state_txt = "AKTIF (KILITLI)" if estop else "DEVRE DISI"
                        print(f"\n[E-STOP] {state_txt}")
                        continue

                    if ch in ("y", "Y"):
                        with lock:
                            ok, msg = bench.trigger_fire(time.monotonic())
                        print(f"\n[{'Y' if ok else 'RED'}] {msg}")
                        continue

                    if ch in ("n", "N"):
                        with lock:
                            cancelled = bench.abort()
                        if cancelled:
                            print("\n[IPTAL] Atis / spin-up iptal edildi, volan durduruldu.")
                        else:
                            print("\n[BILGI] Aktif atis yok (volanlar zaten kapali).")
                        continue

                    if ch in ("+", "="):
                        with lock:
                            _, msg = bench.adjust_pwm(+10)
                        print(f"\n[PWM] {msg}")
                        continue

                    if ch == "-":
                        with lock:
                            _, msg = bench.adjust_pwm(-10)
                        print(f"\n[PWM] {msg}")
                        continue

                    if ch == "]":
                        with lock:
                            _, msg = bench.adjust_pwm(+5)
                        print(f"\n[PWM] {msg}")
                        continue

                    if ch == "[":
                        with lock:
                            _, msg = bench.adjust_pwm(-5)
                        print(f"\n[PWM] {msg}")
                        continue

                    if ch.isdigit() and len(pwm_buffer) < 3:
                        pwm_buffer += ch
                        continue

                    if ch in ("\x08", "\x7f"):
                        pwm_buffer = pwm_buffer[:-1]
                        continue

                    if ch in ("\r", "\n") and pwm_buffer:
                        entered = int(pwm_buffer)
                        pwm_buffer = ""
                        with lock:
                            _, msg = bench.set_pwm(entered)
                        print(f"\n[PWM] {msg}")
                        continue

                time.sleep(0.02)
    except KeyboardInterrupt:
        print("\n[CIKIS] Ctrl+C algilandi.")
    finally:
        stop_event.set()
        worker.join(timeout=0.5)
        if comm is not None:
            comm.send(0.0, 0.0, STATE_TRACKING, speed_pwm=0)
            time.sleep(0.03)
            comm.close()

    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tareti (0, 0) noktasina sabitleyip klavyeden girilen PWM ile atis yapan test betigi."
    )
    parser.add_argument("--port", type=str, default=None, help="Acik COM portu (ornegin COM5). Bos ise ST-Link otomatik secilir.")
    parser.add_argument("--baudrate", type=int, default=115200, help="UART baud hizi (varsayilan: 115200).")
    parser.add_argument("--pwm", type=int, default=DEFAULT_PWM, help="Baslangic PWM degeri (50..255).")
    parser.add_argument("--spinup", type=float, default=DEFAULT_SPINUP_S, help="Atis oncesi volan spin-up suresi (saniye).")
    parser.add_argument("--voltage", type=float, default=None, help="Opsiyonel pil/guc kaynagi voltaji (V), CSV loguna yazilir.")
    parser.add_argument("--log-csv", type=str, default=None, help="Atis kayitlarini eklemek icin opsiyonel CSV dosya yolu.")
    parser.add_argument("--no-center-check", action="store_true", help="Atis izni icin (0, 0) merkez tolerans kontrolunu kapatir.")
    parser.add_argument("--dry-run", action="store_true", help="STM32 seri portu olmadan akisi test eder.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    return run_cli(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
