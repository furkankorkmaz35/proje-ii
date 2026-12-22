"""US6 - Görüntüdeki kişilerin yaşı.

1. Yüzler OpenCV'nin YuNet dedektörüyle bulunur (models/face_detection_yunet_2023mar.onnx).
2. Her yüz kırpılıp (kenar payıyla) ViT yaş sınıflandırıcısına verilir (Hugging Face: nateraw/vit-age-classifier).
   Model 9 yaş aralığı için olasılık verir; en olası aralık ve aralık ortalarının ağırlıklı
   ortalamasından tek bir tahmini yaş gösterilir.
Model dosyaları ilk kullanımda models/ altına iner; sonra internet gerekmez. lru_cache ile bir kez yüklenir.
"""
import functools
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.result import AnalysisResult, LoadedImage

TITLE = "US6 · Yaş tahmini"
MODELS = Path(__file__).resolve().parent.parent / "models"
YUNET_PATH = MODELS / "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
AGE_MODEL = "nateraw/vit-age-classifier"
FACE_CONF = 0.7
MIN_FACE = 20          # piksel; bundan küçük yüzlerde yaş tahmini güvenilmez
DETECT_MAX_SIDE = 1280  # dedektör için görüntü en fazla bu boyuta küçültülür
MARGIN = 0.25          # yüz kutusuna eklenen kenar payı (saç, çene)
BUCKET_MID = {"0-2": 1, "3-9": 6, "10-19": 15, "20-29": 25, "30-39": 35,
              "40-49": 45, "50-59": 55, "60-69": 65, "more than 70": 75}
BUCKET_TR = {"more than 70": "70+"}


@functools.lru_cache(maxsize=1)
def _face_detector():
    if not YUNET_PATH.exists():
        MODELS.mkdir(exist_ok=True)
        tmp = YUNET_PATH.with_suffix(".part")
        urllib.request.urlretrieve(YUNET_URL, tmp)
        tmp.replace(YUNET_PATH)
    return cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), FACE_CONF)


@functools.lru_cache(maxsize=1)
def _age_model():
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    cache = str(MODELS / "hf")
    try:  # önce models/hf içindeki kopya: internetsiz açılışta Hub'a bağlanmayı deneyip beklemez
        processor = AutoImageProcessor.from_pretrained(AGE_MODEL, cache_dir=cache, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(AGE_MODEL, cache_dir=cache, local_files_only=True)
    except OSError:  # ilk çalıştırma: indir
        processor = AutoImageProcessor.from_pretrained(AGE_MODEL, cache_dir=cache)
        model = AutoModelForImageClassification.from_pretrained(AGE_MODEL, cache_dir=cache)
    return processor, model.eval()


def detect_faces(bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
    """Yüz kutuları (x, y, genişlik, yükseklik, güven), soldan sağa sıralı, orijinal koordinatlarda."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] == 0 or bgr.shape[1] == 0:
        return []
    h, w = bgr.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale)))) if scale < 1 else bgr
    det = _face_detector()
    det.setInputSize((small.shape[1], small.shape[0]))
    _, faces = det.detect(small)
    boxes = []
    for f in [] if faces is None else faces:
        x, y, fw, fh = (v / scale for v in f[:4])
        x, y = max(0, x), max(0, y)
        fw, fh = min(fw, w - x), min(fh, h - y)
        if min(fw, fh) >= MIN_FACE:
            boxes.append((int(x), int(y), int(fw), int(fh), float(f[14])))
    return sorted(boxes, key=lambda b: b[0])


def _crop(bgr: np.ndarray, box) -> Image.Image:
    x, y, fw, fh = box[:4]
    h, w = bgr.shape[:2]
    mx, my = int(fw * MARGIN), int(fh * MARGIN)
    x1, y1, x2, y2 = max(0, x - mx), max(0, y - my), min(w, x + fw + mx), min(h, y + fh + my)
    return Image.fromarray(cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))


def estimate_ages(faces: list[Image.Image]) -> list[dict]:
    import torch

    processor, model = _age_model()
    with torch.no_grad():
        probs = torch.softmax(model(**processor(images=faces, return_tensors="pt")).logits, 1)
    labels = [model.config.id2label[i] for i in range(probs.shape[1])]
    mids = torch.tensor([BUCKET_MID[label] for label in labels], dtype=torch.float32)
    out = []
    for p in probs:
        best = int(p.argmax())
        out.append({
            "aralık": BUCKET_TR.get(labels[best], labels[best]),
            "aralık_olasılığı": round(float(p[best]), 3),
            "tahmini_yaş": round(float((p * mids).sum())),
        })
    return out


def _draw(bgr: np.ndarray, boxes, ages) -> np.ndarray:
    out = bgr.copy()
    thick = max(2, round(min(out.shape[:2]) / 300))
    font = 0.6 * thick / 2
    for i, (box, age) in enumerate(zip(boxes, ages), 1):
        x, y, fw, fh = box[:4]
        cv2.rectangle(out, (x, y), (x + fw, y + fh), (255, 140, 0), thick)
        label = f"{i}: ~{age['tahmini_yaş']} yas"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
        top = max(0, y - th - 8)
        cv2.rectangle(out, (x, top), (x + tw + 6, top + th + 8), (255, 140, 0), -1)
        cv2.putText(out, label, (x + 3, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), thick)
    return out


def analyze(image: LoadedImage) -> AnalysisResult:
    try:
        boxes = detect_faces(image.bgr)
        ages = estimate_ages([_crop(image.bgr, b) for b in boxes]) if boxes else []
    except (ConnectionError, OSError) as e:
        if YUNET_PATH.exists() and (MODELS / "hf").exists():
            raise
        return AnalysisResult(
            title=TITLE,
            verdict="Yaş modeli indirilemedi; ilk çalıştırmada internet gerekli.",
            level="error",
            details={"hata": str(e)},
        )
    if not boxes:
        return AnalysisResult(title=TITLE, verdict="Görüntüde yüz bulunamadı",
                              details={"yüz_sayısı": 0})
    people = [{"no": i, "kutu": list(b[:4]), "yüz_güveni": round(b[4], 3),
               "tahmini_yaş": a["tahmini_yaş"], "aralık": a["aralık"],
               "aralık_olasılığı": a["aralık_olasılığı"]}
              for i, (b, a) in enumerate(zip(boxes, ages), 1)]
    verdict = ", ".join(f"{p['no']}. kişi ~{p['tahmini_yaş']} yaş ({p['aralık']})" for p in people)
    return AnalysisResult(
        title=TITLE,
        verdict=verdict,
        details={"yüz_sayısı": len(people), "kişiler": people},
        overlay=_draw(image.bgr, boxes, ages),
    )
