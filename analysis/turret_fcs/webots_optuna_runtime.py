"""Shared persistent Webots <extern> runtime, parallel worker pool, and WAL checkpoint utilities."""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import optuna


def find_webots_root() -> Path:
    """WEBOTS_HOME, PATH veya isletim sistemi varsayilanlarindan Webots kok dizinini bulur."""
    env_home = os.environ.get("WEBOTS_HOME", "").strip()
    if env_home:
        candidate = Path(env_home)
        if candidate.exists():
            return candidate

    which_exe = shutil.which("webots") or shutil.which("webots.exe")
    if which_exe:
        exe_path = Path(which_exe).resolve()
        for parent in exe_path.parents:
            if (parent / "lib" / "controller").is_dir():
                return parent

    if sys.platform == "win32":
        return Path(r"C:\Program Files\Webots")
    if sys.platform == "darwin":
        return Path("/Applications/Webots.app/Contents")
    return Path("/usr/local/webots")


def find_webots_exe(webots_root: Path | None = None) -> str:
    """Webots calistirilabilir dosya yolunu dinamik olarak dondurur."""
    root = webots_root or find_webots_root()
    if sys.platform == "win32":
        candidates = [
            root / "msys64" / "mingw64" / "bin" / "webots.exe",
            root / "webots.exe",
        ]
    elif sys.platform == "darwin":
        candidates = [root / "MacOS" / "webots"]
    else:
        candidates = [root / "webots"]

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    which_exe = shutil.which("webots") or shutil.which("webots.exe")
    if which_exe:
        return which_exe
    return str(candidates[0])


WEBOTS_ROOT = find_webots_root()
WEBOTS_EXE = find_webots_exe(WEBOTS_ROOT)
WEBOTS_BIN_DIR = str(Path(WEBOTS_EXE).parent)


def setup_webots_python_env(project_root: Path) -> None:
    """Adds Webots Python controller API, DLL directories, and project paths."""
    webots_py = str(WEBOTS_ROOT / "lib" / "controller" / "python")
    if webots_py not in sys.path:
        sys.path.insert(0, webots_py)
    os.environ["WEBOTS_HOME"] = str(WEBOTS_ROOT)

    if hasattr(os, "add_dll_directory"):
        for dll_dir in (
            str(WEBOTS_ROOT / "lib" / "controller"),
            str(WEBOTS_ROOT / "msys64" / "mingw64" / "bin"),
        ):
            if os.path.exists(dll_dir):
                os.add_dll_directory(dll_dir)

    for path_entry in (
        str(project_root),
        str(project_root / "turret_fcs"),
        str(project_root / "webots" / "controllers" / "webots_turret_fcs"),
    ):
        if path_entry not in sys.path and os.path.exists(path_entry):
            sys.path.insert(0, path_entry)


def create_extern_world(
    orig_world: Path,
    worlds_dir: Path,
    out_path: Path,
    asset_folders: tuple[str, ...],
    extern_controller: str,
    none_controllers: tuple[str, ...] = (),
) -> Path:
    """Copies a .wbt world to out_path with absolute asset URLs and <extern> controller."""
    text = orig_world.read_text(encoding="utf-8")
    worlds_base = worlds_dir.as_posix()
    for folder in asset_folders:
        text = text.replace(f'"{folder}/', f'"{worlds_base}/{folder}/')
    text = text.replace(f'controller "{extern_controller}"', 'controller "<extern>"')
    for ctrl in none_controllers:
        text = text.replace(f'controller "{ctrl}"', 'controller "<none>"')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def launch_webots_extern(
    world_path: Path,
    port: int,
    robot_name: str = "turret_fcs",
    timeout_s: float = 60.0,
) -> tuple[subprocess.Popen, str]:
    """Starts Webots with --extern-urls and waits for the extern controller URL."""
    proc = subprocess.Popen(
        [
            WEBOTS_EXE,
            f"--port={port}",
            "--extern-urls",
            "--batch",
            "--minimize",
            "--no-rendering",
            "--mode=fast",
            str(world_path),
        ],
        cwd=str(world_path.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    url_q: queue.Queue[str] = queue.Queue()
    lines_seen: list[str] = []

    def _reader() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            lines_seen.append(line)
            m = re.search(r"((?:tcp|ipc)://\S+)", line)
            if m:
                url_q.put(m.group(1))

    threading.Thread(target=_reader, daemon=True).start()

    deadline = time.perf_counter() + timeout_s
    chosen_url: str | None = None
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Webots exited early (rc={proc.returncode}) on port {port}. Output: {lines_seen[-10:]}"
            )
        try:
            cand = url_q.get(timeout=0.2)
            if robot_name in cand or chosen_url is None:
                chosen_url = cand
                if robot_name in cand:
                    break
        except queue.Empty:
            pass

    if not chosen_url:
        cleanup_webots(None, proc)
        raise TimeoutError(
            f"Timed out waiting for Webots extern URL on port {port}. Output: {lines_seen[-10:]}"
        )
    return proc, chosen_url


def cleanup_webots(robot: Any, proc: subprocess.Popen | None) -> None:
    """Gracefully quits Webots and force-kills the process tree on timeout."""
    if robot is not None:
        try:
            robot.simulationQuit(0)
        except Exception:
            pass
    if proc is not None:
        try:
            proc.wait(timeout=4.0)
        except Exception:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)


def make_rdb_storage(db_path: Path) -> optuna.storages.RDBStorage:
    """Builds an Optuna RDBStorage backed by SQLite with generous lock timeout."""
    return optuna.storages.RDBStorage(
        url=f"sqlite:///{db_path.as_posix()}",
        engine_kwargs={"connect_args": {"timeout": 60}},
    )


def init_wal_study(
    db_path: Path,
    study_name: str,
    enqueued_trials: list[dict[str, float]],
    fresh: bool = False,
    ckpt_path: Path | None = None,
) -> tuple[optuna.Study, optuna.storages.RDBStorage]:
    """Creates or loads a WAL-mode SQLite Optuna study and enqueues initial candidates if empty."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if fresh:
        for p in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
            if p.exists():
                p.unlink()
        if ckpt_path is not None and ckpt_path.exists():
            ckpt_path.unlink()

    storage = make_rdb_storage(db_path)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        load_if_exists=True,
    )
    if len(study.trials) == 0:
        for params in enqueued_trials:
            study.enqueue_trial(dict(params))

    with sqlite3.connect(str(db_path), timeout=60) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=60000;")
    return study, storage


def count_complete_trials(db_path: Path, study_name: str) -> int:
    """Returns the number of COMPLETE trials currently stored in the SQLite study."""
    if not db_path.exists():
        return 0
    storage = make_rdb_storage(db_path)
    try:
        study = optuna.load_study(study_name=study_name, storage=storage)
        return sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    except Exception:
        return 0


class CrossProcessFileLock:
    """Simple exclusive-create file lock to serialize SQLite ask/tell across parallel workers."""

    def __init__(self, lock_path: Path, timeout_s: float = 120.0):
        self.lock_path = lock_path
        self.timeout_s = timeout_s
        self._fd: int | None = None

    def __enter__(self) -> "CrossProcessFileLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.perf_counter() + self.timeout_s
        while True:
            try:
                self._fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self._fd, f"{os.getpid()}\n".encode("ascii"))
                return self
            except FileExistsError as exc:
                try:
                    age_s = time.time() - self.lock_path.stat().st_mtime
                    if age_s > self.timeout_s:
                        self.lock_path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                if time.perf_counter() >= deadline:
                    raise TimeoutError(f"Timed out acquiring lock: {self.lock_path}") from exc
                time.sleep(0.03)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        try:
            self.lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def run_locked_ask_tell_optimize(
    study: optuna.Study,
    lock_path: Path,
    n_trials: int,
    suggest_fn: Callable[[optuna.Trial], dict[str, float]],
    eval_fn: Callable[[dict[str, float]], tuple[float, dict[str, Any]]],
    after_tell_fn: Callable[[optuna.Study], None],
) -> None:
    """Runs Optuna ask/tell loop with cross-process lock around SQLite mutations only."""
    for _ in range(int(n_trials)):
        with CrossProcessFileLock(lock_path):
            trial = study.ask()
            params = suggest_fn(trial)
        cost, user_attrs = eval_fn(params)
        with CrossProcessFileLock(lock_path):
            for k, v in user_attrs.items():
                trial.set_user_attr(k, v)
            study.tell(trial, cost)
            after_tell_fn(study)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically writes JSON using a PID/thread-unique temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp.{os.getpid()}.{threading.get_ident()}{path.suffix}")
    text = json.dumps(payload, indent=2)
    tmp_path.write_text(text, encoding="utf-8")
    for attempt in range(12):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    path.write_text(text, encoding="utf-8")
    if tmp_path.exists():
        tmp_path.unlink(missing_ok=True)


def snap_motors_to_zero(
    robot: Any,
    step_fn: Callable[[], int],
    pan_motor: Any,
    tilt_motor: Any,
    get_pos_deg_fn: Callable[[], tuple[float, float]],
    restore_pan_vel: float,
    restore_tilt_vel: float,
    before_reset_cb: Callable[[], None] | None = None,
) -> tuple[float, float]:
    """Snaps turret motors back to (0, 0), resets ODE physics, and restores velocity limits."""
    if pan_motor is not None:
        pan_motor.setVelocity(100.0)
        pan_motor.setPosition(0.0)
    if tilt_motor is not None:
        tilt_motor.setVelocity(100.0)
        tilt_motor.setPosition(0.0)

    if before_reset_cb is not None:
        before_reset_cb()

    for _ in range(20):
        if step_fn() == -1:
            break
        p_deg, t_deg = get_pos_deg_fn()
        if abs(p_deg) < 0.02 and abs(t_deg) < 0.02:
            break

    robot.simulationResetPhysics()
    if pan_motor is not None:
        pan_motor.setPosition(0.0)
    if tilt_motor is not None:
        tilt_motor.setPosition(0.0)
    if before_reset_cb is not None:
        before_reset_cb()
    step_fn()

    if pan_motor is not None:
        pan_motor.setVelocity(restore_pan_vel)
    if tilt_motor is not None:
        tilt_motor.setVelocity(restore_tilt_vel)
    return get_pos_deg_fn()


def run_parallel_worker_pool(
    python_exe: str,
    worker_script: Path,
    common_args: list[str],
    ports: list[int],
    total_trials: int,
    db_path: Path,
    study_name: str,
    ckpt_path: Path,
    progress_label: str = "Optuna",
) -> None:
    """Runs remaining Optuna trials across persistent parallel Webots worker processes."""
    completed = count_complete_trials(db_path, study_name)
    remaining = max(0, int(total_trials) - int(completed))
    if remaining == 0:
        print(
            f"[{progress_label}] Tum {total_trials} trial zaten tamamlanmis (resume gerekmedi).",
            flush=True,
        )
        return

    active_ports = ports[: min(len(ports), remaining)]
    base_share, extra = divmod(remaining, len(active_ports))
    shares = [base_share + (1 if i < extra else 0) for i in range(len(active_ports))]

    print(
        f"[{progress_label}] Hedef={total_trials} | Tamamlanan={completed} | Kalan={remaining} | "
        f"Worker={len(active_ports)} (Dagilim={shares}, Portlar={active_ports})",
        flush=True,
    )

    procs: list[tuple[int, subprocess.Popen]] = []
    t0 = time.perf_counter()
    last_reported = -1
    last_heartbeat_t = t0

    try:
        for port, k_trials in zip(active_ports, shares, strict=True):
            cmd = [
                python_exe,
                str(worker_script),
                *common_args,
                "--worker",
                "--port",
                str(port),
                "--worker-trials",
                str(k_trials),
            ]
            worker_env = os.environ.copy()
            worker_env["PYTHONUNBUFFERED"] = "1"
            p = subprocess.Popen(
                cmd,
                cwd=str(worker_script.parent),
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            procs.append((port, p))

        while any(p.poll() is None for _, p in procs):
            now = time.perf_counter()
            if ckpt_path.exists():
                try:
                    data = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    cnt = int(data.get("n_complete", data.get("n_trials", len(data.get("trials", [])))))
                    best_val = data.get("best_cost", data.get("best_value"))
                    if cnt != last_reported or (now - last_heartbeat_t) >= 60.0:
                        last_reported = cnt
                        last_heartbeat_t = now
                        best_str = f"{float(best_val):.3f}" if best_val is not None else "?"
                        print(
                            f"  [{progress_label}] {cnt}/{total_trials} trial tamamlandi | "
                            f"best={best_str} | gecen={((now - t0) / 60.0):.1f} dk",
                            flush=True,
                        )
                except Exception:
                    pass
            time.sleep(5.0)

        failures = []
        for port, p in procs:
            out, _ = p.communicate()
            if p.returncode != 0:
                tail = "\n".join(out.splitlines()[-25:]) if out else ""
                failures.append(f"Worker port {port} failed (rc={p.returncode}):\n{tail}")
        if failures:
            raise RuntimeError("\n\n".join(failures))
    finally:
        for _, p in procs:
            if p.poll() is None:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
