"""US1 white-box testleri."""
import io

import numpy as np
import pytest
from PIL import Image

from core.loader import ImageLoadError, load_image


def _bytes(fmt: str, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (40, 30), "red").save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "GIF", "BMP", "TIFF", "WEBP"])
def test_supported_formats_load(fmt):
    img = load_image(_bytes(fmt), f"x.{fmt.lower()}")
    assert img.format == fmt
    assert img.bgr.shape == (30, 40, 3)


def test_animated_gif_first_frame():
    buf = io.BytesIO()
    frames = [Image.new("RGB", (10, 10), c) for c in ("red", "blue")]
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:])
    img = load_image(buf.getvalue(), "a.gif")
    r, g, b = img.pil.getpixel((0, 0))
    assert r > 200 and b < 50


def test_rgba_png_converted_to_rgb():
    assert load_image(_bytes("PNG", "RGBA")).pil.mode == "RGB"


@pytest.mark.parametrize("raw", [b"", b"bu bir resim degil", b"%PDF-1.4 sahte"])
def test_bad_input_raises_friendly_error(raw):
    with pytest.raises(ImageLoadError):
        load_image(raw)


def test_phone_photo_mpo_is_treated_as_jpeg():
    # Çoğu telefon fotoğrafı Pillow'da "MPO" olarak açılır; aslında JPEG'dir.
    buf = io.BytesIO()
    frames = [Image.new("RGB", (20, 10), "red"), Image.new("RGB", (20, 10), "blue")]
    frames[0].save(buf, format="MPO", save_all=True, append_images=frames[1:])
    img = load_image(buf.getvalue(), "telefon.jpg")
    assert img.format == "JPEG"


def test_exif_orientation_applied():
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # 90 derece döndürülmüş çekim
    Image.new("RGB", (40, 30), "red").save(buf, format="JPEG", exif=exif)
    img = load_image(buf.getvalue())
    assert img.pil.size == (30, 40)


def test_huge_image_gives_friendly_error(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # 2x eşik aşılınca Pillow hata atar
    with pytest.raises(ImageLoadError):
        load_image(_bytes("PNG"))


@pytest.mark.parametrize("fmt, values", [
    ("PNG", np.linspace(0, 65535, 64 * 32).reshape(32, 64).astype(np.uint16)),  # 16 bit gri (tıbbi, tarayıcı)
    ("TIFF", np.linspace(0, 1, 64 * 32).reshape(32, 64).astype(np.float32)),  # 0-1 arası float
])
def test_high_bit_depth_gray_keeps_contrast(fmt, values):
    # Eskiden 255'te kırpılıyordu: 16 bit görüntü bembeyaz, float görüntü simsiyah oluyordu.
    buf = io.BytesIO()
    Image.fromarray(values).save(buf, format=fmt)
    arr = np.asarray(load_image(buf.getvalue()).pil)
    assert arr.min() <= 5 and arr.max() >= 250 and 100 < arr.mean() < 155


def test_unsupported_pillow_format_raises_friendly_error():
    with pytest.raises(ImageLoadError, match="Desteklenmeyen format"):
        load_image(_bytes("PPM"), "x.ppm")


def test_oversized_file_raises_friendly_error(monkeypatch):
    import core.loader as loader

    monkeypatch.setattr(loader, "MAX_BYTES", 10)
    with pytest.raises(ImageLoadError, match="50 MB"):
        load_image(_bytes("PNG"), "big.png")
