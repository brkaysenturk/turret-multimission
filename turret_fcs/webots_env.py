"""Uyumluluk kabugu: kanonik modul `turret_core.webots_env` altindadir."""

from __future__ import annotations

import sys

import turret_core.webots_env as _core_webots_env

if __name__ != "__main__":
    sys.modules[__name__] = _core_webots_env

if __name__ == "__main__":
    raise SystemExit(_core_webots_env.main())
