"""Clean-install portability, cross-platform Webots resolution, and stdlib helper tests."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from turret_fcs.webots_env import (
    DEFAULT_WEBOTS_CONTROLLERS,
    configure_webots_runtime_ini,
    discover_venv_site_packages,
    find_project_root,
    find_webots_exe,
    find_webots_root,
)


def test_find_project_root_locates_repo() -> None:
    root = find_project_root()
    assert (root / "webots" / "worlds" / "turret_fcs.wbt").is_file()


def test_find_webots_root_cross_platform_layouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WEBOTS_EXECUTABLE", raising=False)
    monkeypatch.delenv("WEBOTS_HOME", raising=False)

    win_root = tmp_path / "win_webots"
    (win_root / "lib" / "controller").mkdir(parents=True)
    win_exe = win_root / "msys64" / "mingw64" / "bin" / "webots.exe"
    win_exe.parent.mkdir(parents=True)
    win_exe.write_text("", encoding="utf-8")
    assert find_webots_root(win_exe) == win_root.resolve()

    linux_root = tmp_path / "linux_webots"
    (linux_root / "lib" / "controller").mkdir(parents=True)
    linux_exe = linux_root / "webots"
    linux_exe.write_text("", encoding="utf-8")
    assert find_webots_root(linux_exe) == linux_root.resolve()

    mac_root = tmp_path / "Webots.app" / "Contents"
    (mac_root / "lib" / "controller").mkdir(parents=True)
    mac_exe = mac_root / "MacOS" / "webots"
    mac_exe.parent.mkdir(parents=True)
    mac_exe.write_text("", encoding="utf-8")
    assert find_webots_root(mac_exe) == mac_root.resolve()

    monkeypatch.setenv("WEBOTS_HOME", str(linux_root))
    assert find_webots_root() == linux_root


def test_find_webots_exe_env_file_and_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WEBOTS_EXECUTABLE", raising=False)
    monkeypatch.delenv("WEBOTS_HOME", raising=False)

    custom_exe = tmp_path / "custom_webots" / "webots"
    custom_exe.parent.mkdir(parents=True)
    custom_exe.write_text("", encoding="utf-8")

    monkeypatch.setenv("WEBOTS_EXECUTABLE", str(custom_exe))
    assert find_webots_exe() == str(custom_exe)

    monkeypatch.delenv("WEBOTS_EXECUTABLE", raising=False)
    home_dir = tmp_path / "webots_home"
    win_exe = home_dir / "msys64" / "mingw64" / "bin" / "webots.exe"
    win_exe.parent.mkdir(parents=True)
    win_exe.write_text("", encoding="utf-8")
    monkeypatch.setenv("WEBOTS_HOME", str(home_dir))
    assert find_webots_exe() == str(win_exe)


def test_configure_webots_runtime_ini_all_controllers(tmp_path: Path) -> None:
    for ctrl in DEFAULT_WEBOTS_CONTROLLERS:
        (tmp_path / "webots" / "controllers" / ctrl).mkdir(parents=True)
    fake_py = tmp_path / "venv" / "Scripts" / "python.exe"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("", encoding="utf-8")

    written = configure_webots_runtime_ini(project_root=tmp_path, python_executable=fake_py)
    assert len(written) == len(DEFAULT_WEBOTS_CONTROLLERS)
    for ini_path in written:
        text = ini_path.read_text(encoding="utf-8")
        assert f"COMMAND = {fake_py.resolve().as_posix()}" in text
        assert "PYTHONUNBUFFERED = 1" in text
        assert "PYTHONDONTWRITEBYTECODE = 1" in text
        assert "PYTHONUTF8 = 1" in text
        assert "\\" not in text.splitlines()[1]


def test_discover_venv_site_packages_windows_and_posix(tmp_path: Path) -> None:
    win_site = tmp_path / "venv" / "Lib" / "site-packages"
    posix_site = tmp_path / ".venv" / "lib" / "python3.12" / "site-packages"
    win_site.mkdir(parents=True)
    posix_site.mkdir(parents=True)

    found = discover_venv_site_packages(tmp_path)
    assert win_site in found
    assert posix_site in found


def test_webots_env_module_is_pure_stdlib() -> None:
    stdlib = set(sys.stdlib_module_names)
    src_path = ROOT / "turret_fcs" / "webots_env.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    third_party: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".")[0]
                if mod not in stdlib:
                    third_party.add(mod)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mod = node.module.split(".")[0]
            if mod not in stdlib:
                third_party.add(mod)
    assert third_party == set()


def test_no_raw_taskkill_outside_webots_env() -> None:
    targets = [
        *(ROOT / "turret_fcs").rglob("*.py"),
        *(ROOT / "turret_basket").rglob("*.py"),
        *(ROOT / "turret_dart").rglob("*.py"),
        ROOT / "analysis" / "turret_fcs" / "webots_optuna_runtime.py",
        *(ROOT / "analysis" / "turret_fcs" / "comparison").rglob("*.py"),
        *(ROOT / "analysis" / "turret_fcs" / "controllers" / "p").rglob("*.py"),
    ]
    offenders: list[str] = []
    for py_file in targets:
        if py_file == ROOT / "turret_fcs" / "webots_env.py":
            continue
        if '"taskkill"' in py_file.read_text(encoding="utf-8", errors="ignore"):
            offenders.append(py_file.relative_to(ROOT).as_posix())
    assert offenders == []
