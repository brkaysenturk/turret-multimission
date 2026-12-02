"""PPO politika agirliklarini SB3'ten bagimsiz NumPy artifact'ina aktaran CLI sarmalayicisi.

Kullanim:
    python analysis/turret_fcs/controllers/rl/export_rl_policy.py turret_fcs/rl/models/turret_ppo_v14.zip
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from turret_fcs.rl.export_policy import export
except ImportError:
    _root = Path(__file__).resolve().parents[4]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    from turret_fcs.rl.export_policy import export

__all__ = ["export"]

if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("turret_fcs/rl/models/rl_v2-1.zip")
    export(path)
