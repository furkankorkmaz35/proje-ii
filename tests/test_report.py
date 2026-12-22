"""PDF analiz raporu testleri."""
import hashlib
import io
from datetime import datetime

import numpy as np
from PIL import Image

from core.loader import load_image
from core.report import build_pdf_report, overall_assessment, sha256_hex
from core.result import AnalysisResult


def _sample_image():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (80, 140, 200)).save(buf, format="PNG")
    return load_image(buf.getvalue(), "ornek.png")


def test_sha256_hex_matches_hashlib():
    data = b"goruntu-dogrulama-test"
    assert sha256_hex(data) == hashlib.sha256(data).hexdigest()


def test_overall_assessment_reflects_levels():
    ok_res = [("m1", AnalysisResult(title="Modül 1", verdict="Temiz", level="ok"))]
    assert "temiz" in overall_assessment(ok_res).lower()

    warn_res = [
        ("m1", AnalysisResult(title="Modül 1", verdict="Temiz", level="ok")),
        ("m2", AnalysisResult(title="Modül 2", verdict="Şüpheli", level="warn")),
    ]
    assert "şüphe" in overall_assessment(warn_res).lower()


def test_build_pdf_report_returns_valid_pdf_with_overlays():
    img = _sample_image()
    overlay = np.full((48, 64, 3), 128, dtype=np.uint8)
    results = [
        ("core.forgery_classic", AnalysisResult(
            title="US2 · Klasik sahtecilik tespiti",
            verdict="Temiz",
            score=0.0,
            level="ok",
            details={"toplam_supheli_eslesme": 0},
        )),
        ("core.forgery_ai", AnalysisResult(
            title="US3 · Yapay zekâ ile sahtecilik tespiti",
            verdict="Sahtecilik şüphesi var",
            score=0.82,
            level="warn",
            details={"ELA-CNN sahte olasılığı": 0.81, "ELA-EfficientNet-B0 sahte olasılığı": 0.83},
            overlay=overlay,
        )),
        ("core.metadata", AnalysisResult(
            title="US4 · Dosyada AI etiketi",
            verdict="AI etiketi bulunamadı",
            score=0.0,
            level="ok",
        )),
        ("core.people", AnalysisResult(
            title="US5 · Kişi sayısı",
            verdict="2 kişi",
            details={"kişi_sayısı": 2, "kişiler": [{"no": 1, "güven": 0.91}]},
            overlay=overlay,
        )),
        ("core.age", AnalysisResult(
            title="US6 · Yaş tahmini",
            verdict="1. kişi ~30 yaş (30-39)",
            details={"yüz_sayısı": 1},
            overlay=overlay,
        )),
    ]

    pdf_bytes = build_pdf_report(img, results, generated_at=datetime(2026, 12, 22, 22, 10, 0))
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-64:]
    assert len(pdf_bytes) > 5000
