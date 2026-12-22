"""PDF analiz raporu oluşturucu."""
from __future__ import annotations

import hashlib
import io
import textwrap
from datetime import datetime
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from core.result import AnalysisResult, LoadedImage

LEVEL_LABELS = {
    "ok": "Temiz",
    "warn": "Şüpheli",
    "info": "Bilgi",
    "error": "Hata",
}

OVERLAY_TITLES = {
    "core.forgery_classic": "Klasik Sahtecilik (Kopyala-Taşı)",
    "core.forgery_ai": "Yapay Zekâ ELA Haritası",
    "core.people": "Tespit Edilen Kişiler",
    "core.age": "Tespit Edilen Yüzler ve Yaşlar",
}


def sha256_hex(raw: bytes) -> str:
    """Ham dosya baytlarının SHA-256 özetini döndürür."""
    return hashlib.sha256(raw).hexdigest()


def overall_assessment(results: Iterable[tuple[str, AnalysisResult]]) -> str:
    """Tüm modül sonuçlarından kısa bir genel değerlendirme üretir."""
    items = list(results)
    warns = [r.title for _, r in items if r.level == "warn"]
    infos = [r.title for _, r in items if r.level == "info"]
    errors = [r.title for _, r in items if r.level == "error"]

    if warns:
        return (
            f"Dikkat: {len(warns)} analiz modülünde sahtecilik/AI şüphesi tespit edildi "
            f"({', '.join(warns)}). Ayrıntılı bulgular aşağıda yer almaktadır."
        )
    if errors:
        return (
            f"Kısmi değerlendirme: {len(errors)} modül hata verdi ({', '.join(errors)}), "
            "diğer modüllerde şüpheli bulguya rastlanmadı."
        )
    if infos:
        return (
            "Görüntüde kesin bir sahtecilik bulgusu saptanmadı; ancak bazı modüller "
            "bilgilendirme/kararsızlık durumu bildirdi."
        )
    return "Tüm analiz modülleri temiz sonuç verdi; görüntüde sahtecilik veya AI etiketi izine rastlanmadı."


def _wrap_lines(text: str, width: int = 92) -> list[str]:
    lines: list[str] = []
    for raw_line in str(text).splitlines() or [""]:
        wrapped = textwrap.wrap(raw_line, width=width) or [""]
        lines.extend(wrapped)
    return lines


def _format_details(details: dict, limit: int = 8) -> list[str]:
    lines: list[str] = []
    for k, v in list(details.items())[:limit]:
        if isinstance(v, dict):
            summary = ", ".join(f"{sk}: {sv}" for sk, sv in list(v.items())[:5])
            lines.extend(_wrap_lines(f"  - {k}: {summary}", width=90))
        elif isinstance(v, list):
            if not v:
                lines.append(f"  - {k}: Yok")
            elif all(isinstance(x, dict) for x in v):
                lines.append(f"  - {k} ({len(v)} kayıt):")
                for item in v[:4]:
                    row = ", ".join(f"{ik}={iv}" for ik, iv in item.items())
                    lines.extend(_wrap_lines(f"      • {row}", width=88))
            else:
                lines.extend(_wrap_lines(f"  - {k}: {', '.join(map(str, v[:6]))}", width=90))
        else:
            lines.extend(_wrap_lines(f"  - {k}: {v}", width=90))
    return lines


def build_pdf_report(
    image: LoadedImage,
    results: list[tuple[str, AnalysisResult]],
    generated_at: datetime | None = None,
) -> bytes:
    """Analiz edilen görüntü, SHA-256 özeti, tüm modül sonuçları ve işaretlenmiş görsellerden PDF üretir."""
    ts = generated_at or datetime.now()
    digest = sha256_hex(image.raw)
    summary_text = overall_assessment(results)

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # --- Sayfa 1: Başlık, Görüntü, Dosya Bilgileri ve Genel Değerlendirme ---
        fig = plt.figure(figsize=(8.27, 11.69))  # A4
        fig.patch.set_facecolor("white")

        ax_title = fig.add_axes([0.07, 0.89, 0.86, 0.08])
        ax_title.axis("off")
        ax_title.text(0.0, 0.72, "Görüntü Doğrulama ve Yaş Tahmini — Analiz Raporu",
                      fontsize=15, fontweight="bold", color="#111827")
        ax_title.text(0.0, 0.25, f"Analiz Tarihi: {ts.strftime('%Y-%m-%d %H:%M:%S')}",
                      fontsize=10, color="#4B5563")

        # Analiz edilen görüntü
        ax_img = fig.add_axes([0.07, 0.57, 0.40, 0.30])
        ax_img.imshow(image.pil)
        ax_img.set_title("Analiz Edilen Görüntü", fontsize=10, fontweight="bold", pad=6)
        ax_img.axis("off")

        # Dosya bilgileri ve SHA-256
        ax_meta = fig.add_axes([0.50, 0.57, 0.43, 0.30])
        ax_meta.axis("off")
        size_kb = len(image.raw) / 1024.0
        meta_lines = [
            ("Dosya Adı", image.name),
            ("Format", image.format),
            ("Çözünürlük", f"{image.pil.width} × {image.pil.height} piksel"),
            ("Boyut", f"{size_kb:,.1f} KB ({len(image.raw):,} bayt)"),
            ("SHA-256", digest[:32]),
            ("", digest[32:]),
        ]
        y = 0.92
        ax_meta.text(0.0, 1.0, "Dosya Bilgileri ve Bütünlük", fontsize=10.5, fontweight="bold", color="#111827")
        for label, val in meta_lines:
            prefix = f"{label}: " if label else "         "
            ax_meta.text(0.0, y, f"{prefix}{val}", fontsize=8.8, family="monospace" if label in ("SHA-256", "") else "sans-serif",
                         color="#1F2937")
            y -= 0.13

        # Genel değerlendirme kutusu
        ax_eval = fig.add_axes([0.07, 0.44, 0.86, 0.10])
        ax_eval.axis("off")
        ax_eval.text(0.0, 0.82, "Genel Değerlendirme", fontsize=11, fontweight="bold", color="#111827")
        wrapped_eval = "\n".join(_wrap_lines(summary_text, width=92))
        ax_eval.text(0.0, 0.58, wrapped_eval, fontsize=9.5, va="top", color="#1F2937",
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="#F3F4F6", edgecolor="#D1D5DB"))

        # Özet sonuç listesi (sayfa 1 alt kısmı)
        ax_list = fig.add_axes([0.07, 0.06, 0.86, 0.35])
        ax_list.axis("off")
        ax_list.text(0.0, 0.97, "Modül Özeti", fontsize=11, fontweight="bold", color="#111827")
        y_pos = 0.88
        for _, res in results:
            badge = LEVEL_LABELS.get(res.level, "Bilgi")
            score_txt = f" (Skor: {res.score:.2f})" if res.score is not None else ""
            header = f"[{badge}] {res.title}{score_txt}"
            ax_list.text(0.0, y_pos, header, fontsize=9.5, fontweight="bold", color="#111827")
            y_pos -= 0.055
            for line in _wrap_lines(res.verdict, width=94)[:2]:
                ax_list.text(0.02, y_pos, line, fontsize=9, color="#374151")
                y_pos -= 0.048
            y_pos -= 0.02

        pdf.savefig(fig)
        plt.close(fig)

        # --- Sayfa 2: Ayrıntılı Modül Bulguları ---
        fig2 = plt.figure(figsize=(8.27, 11.69))
        fig2.patch.set_facecolor("white")
        ax_det = fig2.add_axes([0.07, 0.05, 0.86, 0.90])
        ax_det.axis("off")
        ax_det.text(0.0, 0.98, "Ayrıntılı Analiz Bulguları", fontsize=13, fontweight="bold", color="#111827")

        y_cur = 0.93
        for _, res in results:
            if y_cur < 0.14:
                pdf.savefig(fig2)
                plt.close(fig2)
                fig2 = plt.figure(figsize=(8.27, 11.69))
                fig2.patch.set_facecolor("white")
                ax_det = fig2.add_axes([0.07, 0.05, 0.86, 0.90])
                ax_det.axis("off")
                y_cur = 0.96

            badge = LEVEL_LABELS.get(res.level, "Bilgi")
            ax_det.text(0.0, y_cur, f"{res.title}  [{badge}]", fontsize=10.5, fontweight="bold", color="#111827")
            y_cur -= 0.026
            for line in _wrap_lines(f"Sonuç: {res.verdict}", width=92):
                ax_det.text(0.01, y_cur, line, fontsize=9, color="#1F2937")
                y_cur -= 0.022
            if res.details:
                for dline in _format_details(res.details):
                    if y_cur < 0.06:
                        break
                    ax_det.text(0.01, y_cur, dline, fontsize=8.3, color="#374151")
                    y_cur -= 0.020
            y_cur -= 0.020

        pdf.savefig(fig2)
        plt.close(fig2)

        # --- Sayfa 3+: İşaretlenmiş Görüntüler (Overlays) ---
        overlays = [(m, r) for m, r in results if r.overlay is not None]
        if overlays:
            for start in range(0, len(overlays), 4):
                chunk = overlays[start : start + 4]
                fig_ov, axes = plt.subplots(2, 2, figsize=(8.27, 11.69))
                fig_ov.patch.set_facecolor("white")
                fig_ov.suptitle("İşaretlenmiş Görüntüler", fontsize=13, fontweight="bold", y=0.96)
                flat_axes = list(axes.flat)
                for ax in flat_axes:
                    ax.axis("off")
                for ax, (mod, res) in zip(flat_axes, chunk):
                    rgb_overlay = res.overlay[:, :, ::-1]  # BGR -> RGB
                    ax.imshow(rgb_overlay)
                    ax.set_title(OVERLAY_TITLES.get(mod, res.title), fontsize=9.5, fontweight="bold")
                fig_ov.tight_layout(rect=[0.03, 0.03, 0.97, 0.93])
                pdf.savefig(fig_ov)
                plt.close(fig_ov)

    return buf.getvalue()
