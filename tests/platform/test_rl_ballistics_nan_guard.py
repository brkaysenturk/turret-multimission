"""
================================================================================
PLATFORM TESTI: POLICY 2 RL BALISTIK NAN VE ASIRI GIRDI KORUMASI (REGRESYON)
================================================================================
`turret_dart.rl_ballistics.RLBallistics` ve `turret_basket.rl_ballistics.RLBallistics`
siniflarina `NaN` mesafe, `NaN` kot farki (`delta_z_m`), `NaN` atis geri bildirimi
veya `NaN` super-elevasyon degeri geldiginde cikislarin sonlu (finite) ve fiziksel
sinirlar icinde kaldigini dogrular.
================================================================================
"""

import math

from turret_basket.rl_ballistics import RLBallistics as BasketBallistics
from turret_dart.rl_ballistics import RLBallistics as DartBallistics


def test_dart_rl_ballistics_nan_input_and_feedback_guard():
    """Dart RLBallistics NaN girislerde veya NaN atis geri bildiriminde NaN uretmemelidir."""
    db = DartBallistics()

    lp_dz_nan = db.compute_launch_parameters(dist_m=1.65, delta_z_m=float("nan"))
    assert math.isfinite(lp_dz_nan.tilt_offset_deg)
    assert math.isfinite(lp_dz_nan.speed_mps)
    assert math.isfinite(lp_dz_nan.pan_trim_deg)
    assert db.tilt_min <= lp_dz_nan.tilt_offset_deg <= db.tilt_max
    assert db.speed_min <= lp_dz_nan.speed_mps <= db.speed_max
    assert db.pan_trim_min <= lp_dz_nan.pan_trim_deg <= db.pan_trim_max

    db.reset_feedback()
    db.compute_launch_parameters(dist_m=1.65, delta_z_m=0.0)
    db.record_shot_feedback(
        vertical_err_m=float("nan"),
        dist_m=1.65,
        horizontal_err_m=float("nan"),
    )
    lp_after = db.compute_launch_parameters(dist_m=1.65, delta_z_m=0.0)
    assert math.isfinite(lp_after.tilt_offset_deg)
    assert math.isfinite(lp_after.speed_mps)
    assert math.isfinite(lp_after.pan_trim_deg)

    se_nan = db.compute_super_elevation(float("nan"))
    assert math.isfinite(se_nan)
    assert db.tilt_min <= se_nan <= db.tilt_max


def test_basket_rl_ballistics_nan_input_guard():
    """Basket RLBallistics NaN mesafe veya kot farkinda NaN uretmemelidir."""
    bb = BasketBallistics()

    for dist_m, delta_z_m in (
        (float("nan"), -0.2222),
        (1.80, float("nan")),
        (float("nan"), float("nan")),
    ):
        lp = bb.compute_launch_parameters(dist_m=dist_m, delta_z_m=delta_z_m)
        assert math.isfinite(lp.tilt_offset_deg)
        assert math.isfinite(lp.speed_mps)
        assert bb.tilt_min <= lp.tilt_offset_deg <= bb.tilt_max
        assert bb.speed_min <= lp.speed_mps <= bb.speed_max

    se_nan = bb.compute_super_elevation(float("nan"))
    assert math.isfinite(se_nan)
    assert bb.tilt_min <= se_nan <= bb.tilt_max
