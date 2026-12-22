"""Streamlit arayüzü (sunum katmanı).

Çalıştır:  streamlit run app/main.py
Arayüz modelleri doğrudan çağırmaz; core.loader ve core.registry üzerinden gider.
Sonuçlar dosya içeriğine göre önbelleğe alınır; aynı görüntü için analizler tekrar çalışmaz.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from core.loader import SUPPORTED, ImageLoadError, load_image  # noqa: E402
from core.registry import ANALYSES, run  # noqa: E402
from core.report import build_pdf_report, sha256_hex  # noqa: E402

SAMPLES = Path(__file__).resolve().parent / "samples"
SAMPLE_NAMES = {
    "sokak.jpg": "Sokak (4 kişi)",
    "iki_kisi.jpg": "İki kişi (yaş tahmini)",
    "kopyala_tasi.png": "Kopyala-taşı sahteciliği",
    "ai_uretimi.png": "Yapay zekâ üretimi (etiketli)",
    "temiz_foto.jpg": "Temiz fotoğraf",
}
SHORT = {
    "core.forgery_classic": "Klasik sahtecilik",
    "core.forgery_ai": "Yapay zekâ ile sahtecilik",
    "core.metadata": "AI etiketi",
    "core.people": "Kişi sayısı",
    "core.age": "Yaş",
}
OVERLAY_CAPTION = {
    "core.forgery_classic": "Birbirine kopyalanmış bölgeler",
    "core.forgery_ai": "ELA (hata seviyesi) haritası: yapıştırılmış bölgeler farklı parlaklıkta görünür",
    "core.people": "Bulunan kişiler",
    "core.age": "Bulunan yüzler ve tahmini yaşlar",
}
LEVEL = {  # durum: (rozet metni, renk, simge, kutu fonksiyonu)
    "ok": ("Temiz", "green", ":material/check_circle:", st.success),
    "warn": ("Şüpheli", "orange", ":material/warning:", st.warning),
    "info": ("Bilgi", "blue", ":material/info:", st.info),
    "error": ("Hata", "red", ":material/error:", st.error),
}

st.set_page_config(page_title="Görüntü Doğrulama", page_icon=":material/image_search:", layout="wide")


@st.cache_data(show_spinner=False, max_entries=64)
def analyze_cached(raw: bytes, name: str, module: str, title: str):
    return run(module, title, load_image(raw, name))


def md(text: str) -> str:
    """Metni markdown olarak yorumlanmadan göster (ör. baştaki "1." numaralı listeye dönmesin)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~])", r"\\\1", text)


LABELS = {  # modüllerin ASCII alan adları için görünen etiketler
    "toplam_supheli_eslesme": "Toplam şüpheli eşleşme", "supheli_eslesme": "Şüpheli eşleşme",
    "aday_eslesme": "Aday eşleşme", "anahtar_nokta": "Anahtar nokta", "suphe": "Şüphe",
    "suphe_tespit_eden_algoritmalar": "Şüphe bulan algoritmalar", "algoritmalar": "Algoritmalar",
    "ai_etiketi_bulundu": "AI etiketi bulundu", "bulgu_sayisi": "Bulgu sayısı", "bulgular": "Bulgular",
    "taranan_alanlar": "Taranan alanlar", "deger": "Değer", "etiket": "Etiket", "konum": "Konum",
    "neden": "Neden",
}


def _pretty(key: str) -> str:
    if key in LABELS:
        return LABELS[key]
    text = key.replace("_", " ")
    return text[:1].upper() + text[1:]


def _cell(value) -> str:
    if isinstance(value, bool):
        return "Evet" if value else "Hayır"
    if isinstance(value, list):
        return ", ".join(map(str, value)) if value else "—"
    return str(value)


def _table(rows: list[dict]):
    df = pd.DataFrame([{_pretty(k): _cell(v) for k, v in row.items()} for row in rows])
    st.dataframe(df, hide_index=True, width="stretch")


def show_details(details: dict):
    scalars = {k: v for k, v in details.items() if not isinstance(v, (dict, list)) or
               (isinstance(v, list) and not any(isinstance(x, (dict, list)) for x in v))}
    if scalars:
        _table([{"Alan": _pretty(k), "Değer": v} for k, v in scalars.items()])
    for key, value in details.items():
        if key in scalars or not value:
            continue
        st.markdown(f"**{_pretty(key)}**")
        if isinstance(value, list) and all(isinstance(x, dict) for x in value):
            _table(value)
        elif isinstance(value, dict) and all(isinstance(x, dict) for x in value.values()):
            _table([{"Ad": name, **row} for name, row in value.items()])  # ör. SIFT / ORB / AKAZE
        else:
            st.json(value, expanded=False)


# --- kenar çubuğu: görüntü seçimi ---
with st.sidebar:
    st.header("Görüntü")
    uploaded = st.file_uploader(
        "Dosya yükle", type=sorted({f.lower() for f in SUPPORTED} | {"jpg", "jpeg", "tif"}),
        help="Desteklenen formatlar: " + ", ".join(sorted(SUPPORTED)),
    )
    sample = st.selectbox(
        "ya da örnek görüntü seç", [None, *SAMPLE_NAMES],
        format_func=lambda n: "—" if n is None else SAMPLE_NAMES[n], disabled=uploaded is not None,
        placeholder="Örnek seçin",
    )
    st.caption("Yüklenen dosya örnek seçimine göre önceliklidir. "
               "İlk analiz modeller yüklenirken 10-20 saniye sürebilir.")

st.title("Görüntü doğrulama ve yaş tahmini")

if uploaded is not None:
    raw, name = uploaded.getvalue(), uploaded.name
elif sample is not None:
    raw, name = (SAMPLES / sample).read_bytes(), sample
else:
    st.markdown(
        "Bir görüntü yükleyin ya da soldan örnek seçin. Görüntü şu analizlerden geçer:\n\n"
        "1. **Format kontrolü:** JPEG, PNG, GIF, BMP, TIFF, WEBP\n"
        "2. **Klasik sahtecilik tespiti:** SIFT, ORB ve AKAZE ile kopyala-taşı izi\n"
        "3. **Yapay zekâ ile sahtecilik tespiti:** ELA üzerinde iki derin öğrenme modeli\n"
        "4. **AI etiketi:** EXIF, XMP, C2PA ve PNG metin alanlarında yapay zekâ izi\n"
        "5. **Kişi sayısı:** YOLOv8\n"
        "6. **Yaş tahmini:** yüz tespiti ve ViT yaş modeli"
    )
    st.stop()

try:
    image = load_image(raw, name)
except ImageLoadError as e:
    st.error(f"**{name}** açılamadı: {e}")
    st.stop()

# --- sonuçlar ---
results = []
progress = st.progress(0.0, text="Analizler başlıyor...")
for i, (module, title) in enumerate(ANALYSES):
    progress.progress(i / len(ANALYSES), text=f"{SHORT.get(module, title)} analiz ediliyor...")
    results.append((module, analyze_cached(raw, name, module, title)))
progress.empty()

left, right = st.columns([2, 3], gap="large")
with left:
    st.image(image.pil, caption=name, width="stretch")
    st.markdown(f"**{image.format}** · {image.pil.width}×{image.pil.height} piksel · {len(raw) / 1024:,.0f} KB")
    st.caption(f"SHA-256: `{sha256_hex(raw)[:16]}...`")
    st.badge("US1 · Format desteklendi", color="green", icon=":material/check_circle:")
    pdf_bytes = build_pdf_report(image, results)
    report_name = f"{Path(name).stem}_analiz_raporu.pdf"
    st.download_button(
        "Analiz Raporunu İndir",
        data=pdf_bytes,
        file_name=report_name,
        mime="application/pdf",
        type="primary",
        use_container_width=True,
        icon=":material/download:",
    )

with right:
    st.subheader("Özet")
    for module, result in results:
        label, color, icon, _ = LEVEL.get(result.level, LEVEL["info"])
        with st.container(border=True):
            a, b = st.columns([1, 4], vertical_alignment="center")
            a.badge(label, color=color, icon=icon)
            b.markdown(f"**{md(result.title)}**  \n{md(result.verdict)}")

st.divider()
st.subheader("Ayrıntılar")
tabs = st.tabs([SHORT.get(module, result.title) for module, result in results])
for tab, (module, result) in zip(tabs, results):
    with tab:
        LEVEL.get(result.level, LEVEL["info"])[3](md(result.verdict))
        if result.score is not None and result.level == "warn":
            st.progress(min(max(result.score, 0.0), 1.0), text=f"Şüphe gücü: {result.score:.0%}")
        if result.overlay is not None:
            o1, o2 = st.columns(2)
            o1.image(image.pil, caption="Orijinal", width="stretch")
            o2.image(result.overlay, channels="BGR", caption=OVERLAY_CAPTION.get(module, "Sonuç"), width="stretch")
        if result.details:
            show_details(result.details)
