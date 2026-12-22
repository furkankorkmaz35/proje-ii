"""Kayıt ve hata yakalama testleri."""
import io
import sys
import types

from PIL import Image

from core.loader import load_image
from core.registry import ANALYSES, run


def _img():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    return load_image(buf.getvalue())


def test_every_registered_module_returns_result_without_crashing():
    for module_name, title in ANALYSES:
        result = run(module_name, title, _img())
        assert result.title == title and result.verdict


def test_crashing_module_does_not_crash_app():
    mod = types.ModuleType("fake_crash")
    mod.analyze = lambda image: 1 / 0
    sys.modules["fake_crash"] = mod
    result = run("fake_crash", "Sahte", _img())
    assert "hata" in result.details


def test_not_implemented_module_returns_pending_message():
    mod = types.ModuleType("fake_todo")

    def _todo(_image):
        raise NotImplementedError

    mod.analyze = _todo
    sys.modules["fake_todo"] = mod
    result = run("fake_todo", "Bekleyen", _img())
    assert result.title == "Bekleyen"
    assert "hazır değil" in result.verdict
