"""US5 white-box testleri."""
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("ultralytics")

from core.loader import load_image  # noqa: E402
from core.people import TITLE, analyze  # noqa: E402

DATA = Path(__file__).parent / "data" / "us5"


def _load(name):
    return load_image((DATA / name).read_bytes(), name)


@pytest.mark.parametrize("name, expected", [("bus.jpg", 4), ("zidane.jpg", 2)])
def test_known_photos_person_count(name, expected):
    result = analyze(_load(name))
    assert result.title == TITLE
    assert result.details["kişi_sayısı"] == expected
    assert result.verdict == f"{expected} kişi"


def test_overlay_same_size_as_input():
    image = _load("zidane.jpg")
    result = analyze(image)
    assert result.overlay is not None
    assert result.overlay.shape == image.bgr.shape


def test_no_people_returns_zero_without_overlay():
    buf = io.BytesIO()
    Image.fromarray(np.full((240, 320, 3), 120, np.uint8)).save(buf, format="PNG")
    result = analyze(load_image(buf.getvalue(), "bos.png"))
    assert result.details["kişi_sayısı"] == 0
    assert result.overlay is None
    assert "0 kişi" in result.verdict


def test_tiny_image_does_not_crash():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buf, format="PNG")
    result = analyze(load_image(buf.getvalue(), "kucuk.png"))
    assert result.details["kişi_sayısı"] == 0


def test_empty_bgr_returns_no_people():
    from core.people import detect_people

    assert detect_people(np.zeros((0, 0, 3), np.uint8)) == []
