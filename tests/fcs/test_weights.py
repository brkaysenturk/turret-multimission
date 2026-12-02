"""`turret_fcs.weights` agirlik yoneticisi icin SHA256 dogrulama ve dosya yolu cozumleme testleri."""

from pathlib import Path
import pytest

from turret_fcs.weights import (
    KNOWN_WEIGHTS,
    compute_file_sha256,
    ensure_weight_file,
)


def test_weights_metadata_and_release_contracts(tmp_path: Path):
    """KNOWN_WEIGHTS sozluk yapisi ve GitHub Release v4.3 indirme URL sozlesmelerini dogrular."""
    import io
    from unittest.mock import patch
    import turret_fcs.weights as weights

    # 1. Bilinen agirliklar ve SHA256 ozetleri
    assert "best.pt" in KNOWN_WEIGHTS
    assert "yolov8n.pt" in KNOWN_WEIGHTS
    for info in KNOWN_WEIGHTS.values():
        assert "sha256" in info
        assert len(info["sha256"]) == 64
        int(info["sha256"], 16)  # gecerli hex olmali

    # 2. Release surumu ve download_weight_file uzerinden gercek URL olusturma
    assert weights.DEFAULT_RELEASE_TAG == "v4.3"
    assert not hasattr(weights, "LEGACY_RELEASE_TAG")

    captured_urls: list[str] = []

    class _FakeOkResp(io.BytesIO):
        headers = {"content-length": "4"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        captured_urls.append(req.full_url)
        return _FakeOkResp(b"test")

    dest = tmp_path / "best.pt"
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        ok = weights.download_weight_file("best.pt", dest, verify_checksum=False)
    assert ok is True
    assert captured_urls == [
        "https://github.com/brkaysenturk/turret-multimission/releases/download/v4.3/best.pt"
    ]


def test_weights_resolution_and_hashing(tmp_path: Path):
    """SHA256 ozetleme, mevcut agirlik dosyasini dondurme ve kayip dosyada hata firlatmayi dogrular."""
    import hashlib

    # 1. SHA256 ozet dogrulugu
    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(b"Turret FCS SHA256 Test")
    expected = hashlib.sha256(b"Turret FCS SHA256 Test").hexdigest()
    assert compute_file_sha256(sample_file) == expected

    # 2. Mevcut dosyanin dogrudan dondurulmesi
    dummy_weight = tmp_path / "custom_model.pt"
    dummy_weight.write_bytes(b"0" * 2000)
    assert ensure_weight_file(dummy_weight, required=True) == dummy_weight

    # 3. Bulunamayan dosyada FileNotFoundError firlatilmasi
    non_existent = tmp_path / "unknown_model_12345.pt"
    with pytest.raises(FileNotFoundError):
        ensure_weight_file(non_existent, required=True)


def test_weights_sha256_tampering_rejected(tmp_path: Path):
    """Indirilen/bozuk agirlik dosyasinin SHA256 uyusmazliginda reddedilip silindigini dogrular."""
    import io
    from unittest.mock import patch
    import turret_fcs.weights as weights

    dest = tmp_path / "best.pt"
    tampered = b"corrupted payload not matching best.pt sha256"

    class _FakeResp(io.BytesIO):
        headers = {"content-length": str(len(tampered))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("urllib.request.urlopen", return_value=_FakeResp(tampered)):
        ok = weights.download_weight_file("best.pt", dest, verify_checksum=True)
    assert ok is False
    assert not dest.exists()
    assert not dest.with_suffix(".tmp").exists()

    # Yerel dosya bozuksa ensure_all_weights yeniden indirip dogrular (tampered -> False)
    dest.write_bytes(b"corrupt" * 300)
    (tmp_path / "yolov8n.pt").write_bytes(b"corrupt" * 300)
    with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: _FakeResp(tampered)):
        assert weights.ensure_all_weights(weights_dir=tmp_path) is False


def test_weights_safe_extract_zip_and_webots_asset_lifecycle(tmp_path: Path):
    """Zip-slip saldirilarinin engellenmesi ve Webots asset indir/reload akisi dogrulanir."""
    import zipfile
    from unittest.mock import patch
    import turret_fcs.weights as weights

    # 1. Path traversal (zip-slip) engeli
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    extract_dir = tmp_path / "out_evil"
    extract_dir.mkdir()
    with pytest.raises(ValueError, match="Guvensiz arsiv yolu"):
        weights._safe_extract_zip(evil_zip, extract_dir)
    assert not (tmp_path / "escape.txt").exists()

    # 2. Gecerli Webots asset arsivi indirme -> cikarma -> gecici zip temizligi
    worlds_dir = tmp_path / "worlds"
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        for req_dir in weights.WEBOTS_REQUIRED_ASSET_DIRS:
            zf.writestr(f"{req_dir}/placeholder.txt", "ok")

    def _fake_download_ok(filename, dest_path, **kwargs):
        dest_path.write_bytes(good_zip.read_bytes())
        return True

    reloaded = []

    class _FakeSupervisor:
        def worldReload(self):
            reloaded.append(True)

    with patch.object(weights, "download_weight_file", side_effect=_fake_download_ok):
        assert weights.ensure_webots_assets_for_supervisor(_FakeSupervisor(), worlds_dir=worlds_dir) is True
    assert len(reloaded) == 1
    assert not (worlds_dir / weights.WEBOTS_ASSETS_ARCHIVE).exists()
    for req_dir in weights.WEBOTS_REQUIRED_ASSET_DIRS:
        assert (worlds_dir / req_dir / "placeholder.txt").is_file()

    # 3. Varliklar zaten varken ikinci cagri worldReload tetiklememeli
    assert weights.ensure_webots_assets_for_supervisor(_FakeSupervisor(), worlds_dir=worlds_dir) is False
    assert len(reloaded) == 1

    # 4. Cikarim sonrasi eksik zorunlu dizin kalirsa False donmeli
    incomplete_worlds = tmp_path / "worlds_incomplete"
    incomplete_zip = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(incomplete_zip, "w") as zf:
        zf.writestr("unrelated/a.txt", "x")

    def _fake_download_bad(filename, dest_path, **kwargs):
        dest_path.write_bytes(incomplete_zip.read_bytes())
        return True

    with patch.object(weights, "download_weight_file", side_effect=_fake_download_bad):
        assert weights.ensure_webots_assets(worlds_dir=incomplete_worlds) is False
