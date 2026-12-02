"""Uyumluluk kabugu: kanonik modul `turret_core.weights` altindadir."""

from __future__ import annotations

import sys

import turret_core.weights as _core_weights

if __name__ != "__main__":
    sys.modules[__name__] = _core_weights

if __name__ == "__main__":
    raise SystemExit(_core_weights._main_cli())
