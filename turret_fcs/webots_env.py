"""
================================================================================
MODUL: TASINABILIR WEBOTS & ORTAM COZUMLEYICISI (WEBOTS ENV / PORTABILITY)
================================================================================
Projeyi sifirdan farkli bir bilgisayara (Windows / Linux / macOS) klonlayip
kurarken gereken kok dizin, Webots kurulum/calistirici yolu, sanal ortam
`site-packages`, `.env`, Webots `runtime.ini` yapilandirmalari ve capraz
platform surec sonlandirmasini saf Python standart kutuphanesiyle cozumler.
================================================================================
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

WORLD_REL_PATH = Path("webots") / "worlds" / "turret_fcs.wbt"
DEFAULT_WEBOTS_CONTROLLERS: tuple[str, ...] = (
    "balloon_mover",
    "webots_turret_basket",
    "webots_turret_dart",
    "webots_turret_fcs",
)


def find_project_root(anchor: Path | None = None) -> Path:
    """Proje kok dizinini (`webots/worlds/turret_fcs.wbt` iceren dizin) bulur."""
    candidates: list[Path] = []
    if anchor is not None:
        a = Path(anchor).resolve()
        candidates.append(a if a.is_dir() else a.parent)
    candidates.append(Path(__file__).resolve().parent)
    candidates.append(Path.cwd().resolve())

    seen: set[Path] = set()
    for start in candidates:
        for parent in (start, *start.parents):
            if parent in seen:
                continue
            seen.add(parent)
            if (parent / WORLD_REL_PATH).is_file():
                return parent

    return Path(__file__).resolve().parents[1]


def _walk_up_for_webots_root(path: Path) -> Path | None:
    resolved = path.resolve()
    start = resolved if resolved.is_dir() else resolved.parent
    for parent in (start, *start.parents):
        if (parent / "lib" / "controller").is_dir():
            return parent
    return None


def find_webots_root(executable: str | Path | None = None) -> Path:
    """WEBOTS_EXECUTABLE, WEBOTS_HOME, PATH veya IS varsayilanlarindan Webots kok dizinini bulur."""
    if executable:
        found = _walk_up_for_webots_root(Path(executable))
        if found is not None:
            return found

    env_exe = os.environ.get("WEBOTS_EXECUTABLE", "").strip()
    if env_exe:
        found = _walk_up_for_webots_root(Path(env_exe))
        if found is not None:
            return found

    env_home = os.environ.get("WEBOTS_HOME", "").strip()
    if env_home:
        candidate = Path(env_home)
        if (candidate / "lib" / "controller").is_dir() or candidate.exists():
            return candidate

    which_exe = shutil.which("webots") or shutil.which("webots.exe")
    if which_exe:
        found = _walk_up_for_webots_root(Path(which_exe))
        if found is not None:
            return found

    if sys.platform == "win32":
        return Path(r"C:\Program Files\Webots")
    if sys.platform == "darwin":
        return Path("/Applications/Webots.app/Contents")
    return Path("/usr/local/webots")


def _exe_candidates_in_dir(base: Path) -> tuple[Path, ...]:
    return (
        base / "msys64" / "mingw64" / "bin" / "webots.exe",
        base / "webots.exe",
        base / "MacOS" / "webots",
        base / "Contents" / "MacOS" / "webots",
        base / "bin" / "webots",
        base / "webots",
    )


def find_webots_exe(webots_root: Path | None = None) -> str:
    """Webots calistirilabilir dosya yolunu isletim sistemine gore dinamik olarak dondurur."""
    if webots_root is None:
        for env_key in ("WEBOTS_EXECUTABLE", "WEBOTS_HOME"):
            env_val = os.environ.get(env_key, "").strip()
            if not env_val:
                continue
            p = Path(env_val)
            if p.is_file():
                return str(p)
            for cand in _exe_candidates_in_dir(p):
                if cand.is_file():
                    return str(cand)

    root = webots_root or find_webots_root()
    if sys.platform == "win32":
        candidates = (
            root / "msys64" / "mingw64" / "bin" / "webots.exe",
            root / "webots.exe",
        )
    elif sys.platform == "darwin":
        candidates = (
            root / "MacOS" / "webots",
            root / "Contents" / "MacOS" / "webots",
        )
    else:
        candidates = (
            root / "webots",
            root / "bin" / "webots",
        )

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    which_exe = shutil.which("webots") or shutil.which("webots.exe")
    if which_exe:
        return which_exe
    return str(candidates[0])


def kill_process_tree(proc: subprocess.Popen[Any] | None) -> None:
    """Bir Webots surecini ve alt sureclerini isletim sistemine uygun sekilde sonlandirir."""
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
        return
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass


def discover_venv_site_packages(project_root: Path) -> list[Path]:
    """Proje kokundeki venv/.venv icindeki Windows ve POSIX site-packages dizinlerini bulur."""
    root = Path(project_root)
    discovered: list[Path] = []
    for venv_name in ("venv", ".venv"):
        venv_dir = root / venv_name
        win_site = venv_dir / "Lib" / "site-packages"
        if win_site.is_dir():
            discovered.append(win_site)
        posix_lib = venv_dir / "lib"
        if posix_lib.is_dir():
            for site_dir in sorted(posix_lib.glob("python*/site-packages")):
                if site_dir.is_dir():
                    discovered.append(site_dir)
    return discovered


def ensure_local_env_file(project_root: Path | None = None) -> Path | None:
    """`.env` yoksa `.env.example` dosyasindan olusturur; mevcutsa korur."""
    root = find_project_root(project_root) if project_root is None else Path(project_root).resolve()
    env_path = root / ".env"
    if env_path.is_file():
        return env_path
    example_path = root / ".env.example"
    if example_path.is_file():
        shutil.copyfile(example_path, env_path)
        return env_path
    return None


def configure_webots_runtime_ini(
    project_root: Path | None = None,
    python_executable: str | Path | None = None,
    controllers: tuple[str, ...] = DEFAULT_WEBOTS_CONTROLLERS,
) -> list[Path]:
    """Webots kontrolculeri icin yerel mutlak Python yoluna gore `runtime.ini` dosyalarini uretir."""
    root = find_project_root(project_root) if project_root is None else Path(project_root).resolve()
    py_path = Path(python_executable) if python_executable is not None else Path(sys.executable)
    py_posix = py_path.absolute().as_posix()

    content = (
        "[python]\n"
        f"COMMAND = {py_posix}\n\n"
        "[environment variables]\n"
        "PYTHONUNBUFFERED = 1\n"
        "PYTHONDONTWRITEBYTECODE = 1\n"
        "PYTHONUTF8 = 1\n"
    )

    written: list[Path] = []
    for ctrl in controllers:
        ctrl_dir = root / "webots" / "controllers" / ctrl
        if ctrl_dir.is_dir():
            ini_path = ctrl_dir / "runtime.ini"
            with ini_path.open("w", encoding="utf-8", newline="\n") as f:
                f.write(content)
            written.append(ini_path)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turret_fcs.webots_env",
        description="Yerel .env ve Webots controllers/*/runtime.ini dosyalarini yapilandirir.",
    )
    parser.add_argument(
        "--python",
        default=None,
        help="Webots runtime.ini COMMAND alani icin Python yolu (varsayilan: aktif Python).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = find_project_root(Path(__file__).resolve())
    env_file = ensure_local_env_file(root)
    written = configure_webots_runtime_ini(root, python_executable=args.python)
    if env_file is not None:
        print(f"[SETUP] Yerel .env hazir: {env_file}")
    for ini_path in written:
        print(f"[SETUP] Webots runtime.ini yazildi: {ini_path}")
    if not written:
        print("[UYARI] Hicbir Webots kontrolcu dizini bulunamadi.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
