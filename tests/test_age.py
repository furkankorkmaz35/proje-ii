"""US6 white-box testleri."""
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("transformers")

from core.age import TITLE, analyze, detect_faces  # noqa: E402
from core.loader import load_image  # noqa: E402

DATA = Path(__file__).parent / "data" / "us5"  # US5 ile aynı örnek fotoğraflar


def _load(name):
    return load_image((DATA / name).read_bytes(), name)


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return load_image(buf.getvalue(), "x.png")


def test_two_adults_get_adult_ages():
    image = _load("zidane.jpg")
    result = analyze(image)
    assert result.title == TITLE
    assert result.details["yüz_sayısı"] == 2
    for person in result.details["kişiler"]:
        assert 20 <= person["tahmini_yaş"] <= 69
    assert result.overlay.shape == image.bgr.shape


def test_only_visible_faces_are_counted():
    # bus.jpg: 4 kişi var ama sadece 2'sinin yüzü görünüyor (biri kesik, biri arkasını dönmüş)
    assert len(detect_faces(_load("bus.jpg").bgr)) == 2


def test_no_face_message_and_no_crash():
    result = analyze(_png(np.full((240, 320, 3), 120, np.uint8)))
    assert result.details["yüz_sayısı"] == 0
    assert "yüz bulunamadı" in result.verdict
    assert result.overlay is None


def test_tiny_image_does_not_crash():
    assert analyze(_png(np.zeros((3, 3, 3), np.uint8))).details["yüz_sayısı"] == 0


def test_empty_bgr_returns_no_faces():
    assert detect_faces(np.zeros((0, 0, 3), np.uint8)) == []


def test_age_model_uses_local_copy_first(monkeypatch):
    # İnternetsiz açılışta Hub'a gitmeden models/hf'deki kopyayı kullanmalı; kopya yoksa indirmeli.
    import transformers

    import core.age as age

    calls = []

    def fake(local_ok):
        def from_pretrained(name, cache_dir=None, local_files_only=False):
            calls.append(local_files_only)
            if local_files_only and not local_ok:
                raise OSError("yerelde yok")
            return type("M", (), {"eval": lambda self: self})()
        return from_pretrained

    for local_ok, expected in ((True, [True, True]), (False, [True, False, False])):
        calls.clear()
        monkeypatch.setattr(transformers.AutoImageProcessor, "from_pretrained", fake(local_ok))
        monkeypatch.setattr(transformers.AutoModelForImageClassification, "from_pretrained", fake(local_ok))
        age._age_model.cache_clear()
        age._age_model()
        assert calls == expected
    age._age_model.cache_clear()
