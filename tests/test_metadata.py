"""US4 white-box testleri."""
from __future__ import annotations

import io
import json
import struct
import zlib
from pathlib import Path

from PIL import Image, PngImagePlugin

from core.loader import load_image
from core.metadata import C2PA_JUMBF_UUID, TITLE, analyze

DATA_DIR = Path(__file__).resolve().parent / "data" / "us4"


def _make_png_with_chunks(extra_chunks: list[tuple[bytes, bytes]]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (40, 120, 200)).save(buf, format="PNG")
    raw = buf.getvalue()
    # IEND chunk son 12 bayttır; yeni chunk'ları hemen öncesine ekle
    head, iend = raw[:-12], raw[-12:]
    injected = bytearray()
    for ctype, data in extra_chunks:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        injected.extend(struct.pack(">I", len(data)))
        injected.extend(ctype)
        injected.extend(data)
        injected.extend(struct.pack(">I", crc))
    return head + bytes(injected) + iend


def _make_jpeg_with_exif(exif_tags: dict[int, str], extra_segments: list[tuple[int, bytes]] | None = None) -> bytes:
    img = Image.new("RGB", (64, 64), (100, 140, 180))
    exif = img.getexif()
    for tag_id, value in exif_tags.items():
        exif[tag_id] = value
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    raw = buf.getvalue()
    if not extra_segments:
        return raw
    # SOI (\xff\xd8) hemen arkasına APP/COM segmentleri ekle
    injected = bytearray()
    for marker, payload in extra_segments:
        injected.extend(bytes([0xFF, marker]))
        injected.extend(struct.pack(">H", len(payload) + 2))
        injected.extend(payload)
    return raw[:2] + bytes(injected) + raw[2:]


def test_clean_sample_photo_has_no_ai_tag():
    path = DATA_DIR / "clean_photo.jpg"
    assert path.exists(), "tests/data/us4/clean_photo.jpg mevcut olmalı"
    img = load_image(path.read_bytes(), path.name)
    res = analyze(img)

    assert res.title == TITLE
    assert res.details["ai_etiketi_bulundu"] is False
    assert res.details["bulgu_sayisi"] == 0
    assert res.score == 0.0
    assert "bulunamadı" in res.verdict


def test_stable_diffusion_sample_png_detected():
    path = DATA_DIR / "ai_stable_diffusion.png"
    assert path.exists(), "tests/data/us4/ai_stable_diffusion.png mevcut olmalı"
    img = load_image(path.read_bytes(), path.name)
    res = analyze(img)

    assert res.title == TITLE
    assert res.details["ai_etiketi_bulundu"] is True
    assert res.score is not None and res.score >= 0.9
    locations = [b["konum"] for b in res.details["bulgular"]]
    assert any("PNG tEXt (parameters)" in loc for loc in locations)


def test_comfyui_sample_png_detected():
    path = DATA_DIR / "ai_comfyui.png"
    assert path.exists(), "tests/data/us4/ai_comfyui.png mevcut olmalı"
    img = load_image(path.read_bytes(), path.name)
    res = analyze(img)

    assert res.details["ai_etiketi_bulundu"] is True
    assert any("ComfyUI" in b["etiket"] for b in res.details["bulgular"])


def test_xmp_and_c2pa_sample_jpg_detected():
    path = DATA_DIR / "ai_xmp_c2pa.jpg"
    assert path.exists(), "tests/data/us4/ai_xmp_c2pa.jpg mevcut olmalı"
    img = load_image(path.read_bytes(), path.name)
    res = analyze(img)

    assert res.details["ai_etiketi_bulundu"] is True
    locations = {b["konum"] for b in res.details["bulgular"]}
    assert "XMP DigitalSourceType" in locations
    assert "C2PA (JUMBF)" in locations


def test_exif_software_known_ai_generator():
    raw = _make_jpeg_with_exif({305: "Midjourney v6.1", 271: "AI Studio"})
    img = load_image(raw, "mj.jpg")
    res = analyze(img)

    assert res.details["ai_etiketi_bulundu"] is True
    assert any(
        b["konum"] == "EXIF Software" and b["etiket"] == "Midjourney"
        for b in res.details["bulgular"]
    )


def test_xmp_digital_source_type_trained_algorithmic_media():
    xmp_xml = (
        b"http://ns.adobe.com/xap/1.0/\x00"
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
        b'iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>'
        b"</rdf:RDF></x:xmpmeta>"
    )
    raw = _make_jpeg_with_exif({271: "Camera"}, extra_segments=[(0xE1, xmp_xml)])
    res = analyze(load_image(raw, "xmp_ai.jpg"))

    assert res.details["ai_etiketi_bulundu"] is True
    assert any(
        b["konum"] == "XMP DigitalSourceType" and b["etiket"] == "trainedAlgorithmicMedia"
        for b in res.details["bulgular"]
    )


def test_c2pa_signature_without_other_tags():
    c2pa_payload = b"JP\x00\x01jumb" + C2PA_JUMBF_UUID + b"c2pa.assertions\x00c2pa.claim"
    raw = _make_jpeg_with_exif({}, extra_segments=[(0xEB, c2pa_payload)])
    res = analyze(load_image(raw, "c2pa_only.jpg"))

    assert res.details["ai_etiketi_bulundu"] is True
    assert any(b["konum"] == "C2PA (JUMBF)" for b in res.details["bulgular"])


def test_png_ztxt_and_itxt_compressed_chunks():
    ztxt_data = b"Software\x00\x00" + zlib.compress(b"Adobe Firefly 3")
    itxt_prompt = json.dumps({"3": {"class_type": "KSampler", "inputs": {"steps": 20}}}).encode("utf-8")
    itxt_data = b"prompt\x00\x01\x00\x00\x00" + zlib.compress(itxt_prompt)
    raw = _make_png_with_chunks([(b"zTXt", ztxt_data), (b"iTXt", itxt_data)])

    res = analyze(load_image(raw, "compressed_meta.png"))
    assert res.details["ai_etiketi_bulundu"] is True
    labels = [b["etiket"] for b in res.details["bulgular"]]
    assert "Adobe Firefly" in labels
    assert "ComfyUI prompt" in labels


def test_jpeg_comment_ai_generator():
    raw = _make_jpeg_with_exif({}, extra_segments=[(0xFE, b"Created using DALL-E 3")])
    res = analyze(load_image(raw, "dalle_comment.jpg"))

    assert res.details["ai_etiketi_bulundu"] is True
    assert any(b["konum"] == "JPEG COM" and b["etiket"] == "DALL-E" for b in res.details["bulgular"])


def test_corrupt_ztxt_and_minimal_png_do_not_crash():
    bad_ztxt = b"parameters\x00\x00not_valid_zlib_bytes"
    raw = _make_png_with_chunks([(b"zTXt", bad_ztxt)])
    res = analyze(load_image(raw, "bad_chunk.png"))
    assert res.title == TITLE
    assert isinstance(res.details["bulgular"], list)

    # Normal Pillow PNG (meta verisiz)
    buf = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    info.add_text("Author", "Normal Photographer")
    Image.new("RGB", (16, 16), "green").save(buf, format="PNG", pnginfo=info)
    clean_res = analyze(load_image(buf.getvalue(), "clean.png"))
    assert clean_res.details["ai_etiketi_bulundu"] is False


def test_empty_raw_bytes_returns_clean_result():
    img = load_image(
        (lambda b: (Image.new("RGB", (8, 8)).save(b, format="PNG"), b.getvalue())[1])(io.BytesIO()),
        "empty_raw.png",
    )
    img.raw = b""
    res = analyze(img)
    assert res.details["ai_etiketi_bulundu"] is False
    assert res.details["bulgu_sayisi"] == 0
    assert res.score == 0.0
