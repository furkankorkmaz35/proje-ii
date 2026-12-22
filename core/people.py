"""US5 - Görüntüdeki kişi sayısı.

YOLOv8n (COCO ile önceden eğitilmiş) ile yalnızca "person" sınıfı (0) sayılır, her kişi kutu içine alınır.
Model dosyası ilk kullanımda models/yolov8n.pt olarak indirilir; sonra internet gerekmez.
Model functools.lru_cache ile bir kez yüklenir (Singleton). US6 da aynı tespiti kullanır.
"""
import functools
from pathlib import Path

import cv2
import numpy as np

from core.result import AnalysisResult, LoadedImage

TITLE = "US5 · Kişi sayısı"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "yolov8n.pt"
PERSON = 0
CONF = 0.25  # Ultralytics varsayılanı; kenarda yarısı görünen kişileri de yakalar


@functools.lru_cache(maxsize=1)
def _model():
    from ultralytics import YOLO

    MODEL_PATH.parent.mkdir(exist_ok=True)
    return YOLO(str(MODEL_PATH))


def detect_people(bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
    """Kişi kutuları: (x1, y1, x2, y2, güven), güvene göre azalan sırada."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] == 0 or bgr.shape[1] == 0:
        return []
    result = _model().predict(bgr, classes=[PERSON], conf=CONF, verbose=False)[0]
    boxes = [
        (*(int(v) for v in xyxy), float(conf))
        for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())
    ]
    return sorted(boxes, key=lambda b: b[4], reverse=True)


def _draw(bgr: np.ndarray, boxes) -> np.ndarray:
    out = bgr.copy()
    thick = max(2, round(min(out.shape[:2]) / 300))
    for i, (x1, y1, x2, y2, conf) in enumerate(boxes, 1):
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), thick)
        label = f"{i} ({conf:.0%})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * thick / 2, thick)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (0, 200, 0), -1)
        cv2.putText(out, label, (x1 + 3, max(th, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * thick / 2, (255, 255, 255), thick)
    return out


def analyze(image: LoadedImage) -> AnalysisResult:
    try:
        boxes = detect_people(image.bgr)
    except (ConnectionError, OSError) as e:
        if MODEL_PATH.exists():
            raise
        return AnalysisResult(
            title=TITLE,
            verdict="Kişi tespit modeli indirilemedi; ilk çalıştırmada internet gerekli.",
            level="error",
            details={"hata": str(e)},
        )
    count = len(boxes)
    return AnalysisResult(
        title=TITLE,
        verdict=f"{count} kişi" if count else "Görüntüde kişi bulunamadı (0 kişi)",
        score=None,
        details={
            "kişi_sayısı": count,
            "güven_eşiği": CONF,
            "kişiler": [{"no": i, "güven": round(b[4], 3), "kutu": list(b[:4])}
                        for i, b in enumerate(boxes, 1)],
        },
        overlay=_draw(image.bgr, boxes) if boxes else None,
    )
