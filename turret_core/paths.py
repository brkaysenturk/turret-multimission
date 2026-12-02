"""
================================================================================
MODUL: TASINABILIR PROJE KOKU VE CALISMA ZAMANI YOL COZUMLEYICISI
================================================================================
Saf Python standart kutuphanesiyle (0 dis bagimlilik) depo kok dizinini
(`webots/worlds/turret_fcs.wbt` veya `pyproject.toml`) ve editable olmayan
wheel (`site-packages` / `dist-packages`) kurulumlarinda guvenli CWD tabanli
calisma zamani kok dizinini cozumler.
================================================================================
"""

from __future__ import annotations

from pathlib import Path

WORLD_REL_PATH = Path("webots") / "worlds" / "turret_fcs.wbt"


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


def resolve_runtime_root(anchor: Path | None = None) -> Path:
    """
    Calisma zamani `weights/` ve `logs/` kok dizinini cozumler.
    Gercek bir depo icindeyse depo kokunu dondurur; editable olmayan wheel
    (`site-packages` / `dist-packages`) kurulumunda `Path.cwd()` kullanir.
    """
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
            if (parent / WORLD_REL_PATH).is_file() or (parent / "pyproject.toml").is_file():
                return parent

    module_parts = {p.lower() for p in Path(__file__).resolve().parts}
    if "site-packages" in module_parts or "dist-packages" in module_parts:
        return Path.cwd().resolve()
    return Path(__file__).resolve().parents[1]
