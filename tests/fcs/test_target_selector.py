"""Hedef secici (TargetSelector) ve sinif cozumleme (resolve_target_classes) birim testleri."""
import numpy as np
import pytest

from turret_fcs.target_selector import TargetSelector, resolve_target_classes


class _Tensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self.value)


class _Box:
    def __init__(self, coords, conf=0.9, track_id=1):
        self.xyxy = [_Tensor(coords)]
        self.conf = [_Tensor(conf)]
        self.id = [_Tensor(track_id)] if track_id is not None else None


def test_target_selector_tracking_and_spatial_gating():
    """TargetSelector kisa sureli hedef kaybi histerezisi, mekansal kapi ve guven agirlikli secimi dogrular."""
    # 1. Histerezis ve kisa sureli kayip toleransi
    sel = TargetSelector(
        min_conf=0.28, track_min_conf=0.16, max_lost_frames=3, spatial_gate_px=250, acquisition_frames=1
    )
    first = sel.select_best_target([_Box([600, 340, 640, 380], track_id=1)], 640, 360)
    assert first == (600, 340, 640, 380)
    assert sel.min_conf == 0.16

    # 1 kare kayip: hala takip modunda kalmali
    sel.select_best_target([], 640, 360)
    assert sel.is_tracking is True
    assert sel.min_conf == 0.16

    # 4 kare kayip: arama moduna geri donmeli
    for _ in range(4):
        sel.select_best_target([], 640, 360)
    assert sel.is_tracking is False
    assert sel.min_conf == 0.28

    # 2. Mekansal kapilama: ayni ID uzakta, yeni ID son konumun yaninda ise mekansal aday secilmeli
    sel.select_best_target([_Box([600, 340, 640, 380], track_id=1)], 640, 360)
    chosen = sel.select_best_target(
        [
            _Box([980, 340, 1020, 380], track_id=1),
            _Box([610, 342, 650, 382], track_id=2),
        ],
        640,
        360,
    )
    assert chosen == (610, 342, 650, 382)
    assert sel.locked_track_id == 2

    # 3. Guven agirlikli secim: merkeze cok az daha yakin ama dusuk guvenli (0.30) sahte kutu yerine
    #    hemen yanindaki yuksek guvenli (0.95) gercek hedef secilmeli
    sel_conf = TargetSelector(min_conf=0.28, acquisition_frames=1)
    best_conf = sel_conf.select_best_target(
        [
            _Box([720, 340, 760, 380], conf=0.30, track_id=10),  # dx = 100 px, score = 10000 / 0.30 = 33333
            _Box([735, 340, 775, 380], conf=0.95, track_id=11),  # dx = 115 px, score = 13225 / 0.95 = 13921
        ],
        640,
        360,
    )
    assert best_conf == (735, 340, 775, 380)
    assert sel_conf.locked_track_id == 11

    # 4. 4:3 cozunurlukte en-boy orani piksel geometrisinden hesaplanmali (sx/sy carpiltmamali)
    sel_ar = TargetSelector(min_conf=0.28, min_aspect_ratio=0.75, max_aspect_ratio=1.35, acquisition_frames=1)
    box_ar = sel_ar.select_best_target([_Box([275, 202, 365, 278], conf=0.90, track_id=3)], 320, 240)
    assert box_ar == (275, 202, 365, 278)

    # 5. Varsayilan 2-kare onay kapisi + bos karede bayat _pending temizligi
    sel_acq = TargetSelector()
    assert sel_acq.acquisition_frames == 2
    assert sel_acq.select_best_target([_Box([600, 340, 640, 380], conf=0.85, track_id=None)], 640, 360) is None
    assert sel_acq._pending is not None
    assert sel_acq.select_best_target([], 640, 360) is None
    assert sel_acq._pending is None

    assert sel_acq.select_best_target([_Box([600, 340, 640, 380], conf=0.85, track_id=None)], 640, 360) is None
    confirmed = sel_acq.select_best_target([_Box([602, 341, 642, 381], conf=0.88, track_id=7)], 640, 360)
    assert confirmed == (602, 341, 642, 381)
    assert sel_acq.locked_track_id == 7


def test_resolve_target_classes_supports_tensorrt_placeholders():
    assert resolve_target_classes({0: "balloon"}) == [0]
    assert resolve_target_classes({i: f"class{i}" for i in range(999)}) == [0]
    with pytest.raises(ValueError):
        resolve_target_classes({0: "person", 1: "bicycle"})


def test_target_selector_handoff_filters_and_ego_shift():
    """ByteTrack ID degisiminde handoff esiklerini, filtre redlerini ve ego_shift otelemesini dogrular."""
    class _ClsBox(_Box):
        def __init__(self, coords, conf=0.9, track_id=1, cls_id=0):
            super().__init__(coords, conf=conf, track_id=track_id)
            self.cls = [_Tensor(cls_id)]

    # 1. allowed_class_ids, dejenere kutu (x2 <= x1), NaN conf, min_area filtreleri
    sel = TargetSelector(min_conf=0.28, acquisition_frames=1, min_area=400.0)
    bad_boxes = [
        _ClsBox([600, 340, 640, 380], conf=float("nan"), track_id=1, cls_id=0),
        _ClsBox([600, 340, 640, 380], conf=0.95, track_id=2, cls_id=1),  # yanlis sinif
        _ClsBox([640, 340, 640, 380], conf=0.95, track_id=3, cls_id=0),  # sifir genislik
        _ClsBox([600, 340, 610, 350], conf=0.95, track_id=4, cls_id=0),  # alan 100 < 400
    ]
    assert sel.select_best_target(bad_boxes, 640, 360, allowed_class_ids=[0]) is None

    # 2. _handoff_matches(): sinif farki, asiri boyut orani, merkez farki ve yuksek IoU kabulu
    ref = {"box": (600.0, 340.0, 640.0, 380.0), "center": (620.0, 360.0), "class_id": 0}
    assert sel._handoff_matches(
        {"box": (602.0, 341.0, 642.0, 381.0), "center": (622.0, 361.0), "class_id": 0}, ref
    ) is True
    assert sel._handoff_matches(
        {"box": (602.0, 341.0, 642.0, 381.0), "center": (622.0, 361.0), "class_id": 2}, ref
    ) is False
    assert sel._handoff_matches(
        {"box": (590.0, 330.0, 670.0, 410.0), "center": (630.0, 370.0), "class_id": 0}, ref
    ) is False  # 2x boyut orani > handoff_max_size_ratio (1.35)
    assert sel._handoff_matches(
        {"box": (625.0, 340.0, 665.0, 380.0), "center": (645.0, 360.0), "class_id": 0}, ref
    ) is False  # merkez 25 px > 0.25 * 40

    # 3. ego_shift hem last_target_box/center hem _pending uzerine uygulanmali
    sel_ego = TargetSelector(acquisition_frames=2)
    assert sel_ego.select_best_target([_ClsBox([600, 340, 640, 380], track_id=10)], 640, 360) is None
    assert sel_ego._pending is not None
    assert sel_ego.select_best_target(
        [_ClsBox([615, 345, 655, 385], track_id=10)], 640, 360, ego_shift=(15.0, 5.0)
    ) == (615, 345, 655, 385)
    assert sel_ego.last_target_box == (615, 345, 655, 385)
    sel_ego.select_best_target([], 640, 360, ego_shift=(-10.0, 4.0))
    assert sel_ego.last_target_center == pytest.approx((625.0, 369.0))
    assert sel_ego.last_target_box == pytest.approx((605.0, 349.0, 645.0, 389.0))
