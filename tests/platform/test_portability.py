"""Temiz kurulum tasinabilirligi, capraz platform Webots cozumlemesi ve stdlib yardimci testleri."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]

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
    for rel_path in (("turret_core", "paths.py"), ("turret_core", "webots_env.py")):
        src_path = ROOT.joinpath(*rel_path)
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
                if mod not in stdlib and mod != "turret_core":
                    third_party.add(mod)
        assert third_party == set(), f"{rel_path}: {third_party}"

    shim_tree = ast.parse((ROOT / "turret_fcs" / "webots_env.py").read_text(encoding="utf-8"))
    for node in ast.walk(shim_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".")[0]
                assert mod in stdlib or mod == "turret_core"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mod = node.module.split(".")[0]
            assert mod in stdlib or mod == "turret_core"


def test_no_raw_taskkill_outside_webots_env() -> None:
    targets = [
        *(ROOT / "turret_core").rglob("*.py"),
        *(ROOT / "turret_fcs").rglob("*.py"),
        *(ROOT / "turret_basket").rglob("*.py"),
        *(ROOT / "turret_dart").rglob("*.py"),
        ROOT / "analysis" / "turret_fcs" / "webots_optuna_runtime.py",
        *(ROOT / "analysis" / "turret_fcs" / "comparison").rglob("*.py"),
        *(ROOT / "analysis" / "turret_fcs" / "controllers" / "p").rglob("*.py"),
        *(ROOT / "analysis" / "turret_fcs" / "controllers" / "rl").rglob("*.py"),
    ]
    offenders: list[str] = []
    for py_file in targets:
        if py_file == ROOT / "turret_core" / "webots_env.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "taskkill" in node.value.lower():
                    offenders.append(f"{py_file.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert offenders == []


def test_webots_env_helpers_and_stm32_toolchain_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """kill_process_tree, ensure_local_env_file, webots_env main() ve ARM GCC kesfini dogrular."""
    import os
    import types
    import turret_fcs.webots_env as we
    import stm32.build_firmware as bf

    # 1. ensure_local_env_file: .env.example kopyalar ve mevcut .env'yi ezmez
    proj = tmp_path / "proj"
    proj.mkdir()
    assert we.ensure_local_env_file(proj) is None
    (proj / ".env.example").write_text("SAMPLE=1\n", encoding="utf-8")
    env_p = we.ensure_local_env_file(proj)
    assert env_p == proj / ".env" and env_p.read_text(encoding="utf-8") == "SAMPLE=1\n"
    env_p.write_text("CUSTOM=2\n", encoding="utf-8")
    assert we.ensure_local_env_file(proj).read_text(encoding="utf-8") == "CUSTOM=2\n"

    # 2. webots_env.main(): kontrolcu yoksa 1, varsa 0 doner
    monkeypatch.setattr(we, "find_project_root", lambda *_a: proj)
    assert we.main([]) == 1
    ctrl_dir = proj / "webots" / "controllers" / we.DEFAULT_WEBOTS_CONTROLLERS[0]
    ctrl_dir.mkdir(parents=True)
    assert we.main(["--python", str(sys.executable)]) == 0
    assert (ctrl_dir / "runtime.ini").is_file()

    # 3. kill_process_tree: aktif sureci sonlandirir, bitmis surecte no-op
    assert we.kill_process_tree(None) is None
    calls = []
    if os.name == "nt":
        monkeypatch.setattr(we.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
        fake_proc = types.SimpleNamespace(pid=4321, poll=lambda: None)
        we.kill_process_tree(fake_proc)
        assert calls and "/PID" in calls[0] and "4321" in calls[0]
    else:
        fake_proc = types.SimpleNamespace(pid=4321, poll=lambda: None, terminate=lambda: calls.append("term"), wait=lambda timeout=None: None)
        we.kill_process_tree(fake_proc)
        assert calls == ["term"]

    # 4. find_arm_gcc_toolchain: ARM_GCC_BIN -> PATH -> eksik FileNotFoundError
    ext = ".exe" if os.name == "nt" else ""
    bin_dir = tmp_path / "arm_bin"
    bin_dir.mkdir()
    for tool in ("arm-none-eabi-gcc", "arm-none-eabi-objcopy", "arm-none-eabi-size"):
        (bin_dir / f"{tool}{ext}").write_text("", encoding="utf-8")

    monkeypatch.setenv("ARM_GCC_BIN", str(bin_dir))
    cc, obj, sz = bf.find_arm_gcc_toolchain()
    assert cc.endswith(f"arm-none-eabi-gcc{ext}")
    assert obj.endswith(f"arm-none-eabi-objcopy{ext}")
    assert sz.endswith(f"arm-none-eabi-size{ext}")

    monkeypatch.delenv("ARM_GCC_BIN", raising=False)
    monkeypatch.setattr(bf.shutil, "which", lambda _name: None)
    # C:\ST kontrolunu izole etmek icin gecici olarak Path.is_dir'i sahte C:\ST'de False yap
    orig_is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda p: False if str(p) == r"C:\ST" else orig_is_dir(p))
    with pytest.raises(FileNotFoundError, match="arm-none-eabi-gcc"):
        bf.find_arm_gcc_toolchain()
