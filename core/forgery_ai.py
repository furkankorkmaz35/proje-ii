"""US3 - Yapay zekâ ile görüntü sahteciliği tespiti (iki model).

Model 1: ELA görüntüsü üzerinde küçük bir CNN (sıfırdan eğitilir).
Model 2: ELA görüntüsü üzerinde EfficientNet-B0 (ImageNet ile önceden eğitilmiş, transfer öğrenme).

ELA (Error Level Analysis): görüntü JPEG olarak yeniden kaydedilir, orijinalle farkı alınıp
parlaklaştırılır; sonradan yapıştırılmış bölgeler genellikle farklı parlaklıkta görünür.
Eğitim: training/us3_egitim.ipynb. ela_array() ve to_tensor() eğitimde ve uygulamada aynıdır.
torch/timm sadece gerektiğinde içe aktarılır; böylece bu modül torch olmadan da yüklenir.
Eğitilen ağırlıklar GitHub Releases'taki "us3-modeller" sürümünden ilk kullanımda models/ altına iner.
"""
import functools
import io
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance

from core.result import AnalysisResult, LoadedImage

ELA_QUALITY = 90
INPUT_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASSES = ("gercek", "sahte")

TITLE = "US3 · Yapay zekâ ile sahtecilik tespiti"
MODELS = Path(__file__).resolve().parent.parent / "models"
RELEASE_URL = "https://github.com/MoonBorn0/proje-ii/releases/download/us3-modeller/"
FILES = {"cnn": "ela_cnn.pt", "effnet": "ela_effnet.pt", "meta": "meta.json"}
LOCAL = {"cnn": "us3_ela_cnn.pt", "effnet": "us3_ela_effnet.pt", "meta": "us3_meta.json"}
OPT_LOCAL = {"vit": "us3_ela_vit.pt"}
VIT_MODEL_NAME = "vit_tiny_patch16_224"
THRESHOLD = 0.5


def ela(img: Image.Image, quality: int = ELA_QUALITY) -> Image.Image:
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    diff = ImageChops.difference(img, Image.open(buf))
    peak = max(channel[1] for channel in diff.getextrema())
    scale = 255.0 / peak if peak else 1.0
    return ImageEnhance.Brightness(diff).enhance(scale)


def ela_array(img: Image.Image) -> np.ndarray:
    """Tam çözünürlükte ELA, sonra INPUT_SIZE'a küçültme. Çıktı: uint8, (H, W, 3)."""
    small = ela(img).resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    return np.asarray(small, dtype=np.uint8)


def to_tensor(arr: np.ndarray):
    """uint8 (H,W,3) ya da (N,H,W,3) -> normalize edilmiş float tensör (N,3,H,W)."""
    import torch

    t = torch.from_numpy(np.array(arr, dtype=np.uint8)).float().div(255)  # kopya: yazılabilir dizi
    if t.ndim == 3:
        t = t.unsqueeze(0)
    t = t.permute(0, 3, 1, 2)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (t - mean) / std


def build_cnn():
    from torch import nn

    def block(c_in, c_out):
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        block(3, 32), block(32, 64), block(64, 128), block(128, 128),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, len(CLASSES)),
    )


def build_effnet(pretrained: bool = False):
    import timm

    return timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=len(CLASSES))


def build_vit(pretrained: bool = False):
    """Üçüncü AI modeli: ELA görüntüsü üzerinde Vision Transformer (ViT-Tiny)."""
    import timm

    return timm.create_model(VIT_MODEL_NAME, pretrained=pretrained, num_classes=len(CLASSES))


def _fetch(key: str) -> Path:
    path = MODELS / LOCAL[key]
    if not path.exists():
        MODELS.mkdir(exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(RELEASE_URL + FILES[key], tmp)
        tmp.replace(path)
    return path


@functools.lru_cache(maxsize=1)
def _models():
    import torch

    meta = json.loads(_fetch("meta").read_text(encoding="utf-8"))
    loaded = {}
    for key, builder in (("cnn", build_cnn), ("effnet", build_effnet)):
        model = builder()
        model.load_state_dict(torch.load(_fetch(key), map_location="cpu", weights_only=True))
        loaded[key] = model.eval()
    vit_path = MODELS / OPT_LOCAL["vit"]
    if vit_path.exists():
        vit_model = build_vit()
        vit_model.load_state_dict(torch.load(vit_path, map_location="cpu", weights_only=True))
        loaded["vit"] = vit_model.eval()
    return loaded, meta


def predict(img: Image.Image) -> dict[str, float]:
    """Her model için sahte olma olasılığı (0-1)."""
    import torch

    models, _ = _models()
    x = to_tensor(ela_array(img))
    with torch.no_grad():
        return {key: float(torch.softmax(m(x), 1)[0, 1]) for key, m in models.items()}


def analyze(image: LoadedImage) -> AnalysisResult:
    try:
        probs = predict(image.pil)
    except OSError as e:  # internet yok ya da model dosyası indirilemedi (URLError da OSError'dır)
        if all((MODELS / name).exists() for name in LOCAL.values()):
            raise
        return AnalysisResult(
            title=TITLE,
            verdict="Yapay zekâ modelleri indirilemedi; ilk çalıştırmada internet gerekli.",
            level="error",
            details={"hata": str(e)},
        )
    _, meta = _models()
    avg = sum(probs.values()) / len(probs)
    fake_votes = sum(1 for p in probs.values() if p >= THRESHOLD)
    if len(probs) >= 3:
        # 3 model (CNN + EfficientNet + ViT): çoğunluk oyu ikili belirsizliği çözer
        if fake_votes >= 2:
            verdict, level = "Sahtecilik şüphesi var", "warn"
        else:
            verdict, level = "Sahtecilik izi bulunmadı", "ok"
    else:
        votes = {p >= THRESHOLD for p in probs.values()}
        if len(votes) > 1:  # iki model farklı karar verdi: ortalamaya güvenip tek tarafı seçme
            verdict, level = "Kararsız: iki model farklı karar verdi", "info"
        elif avg >= THRESHOLD:
            verdict, level = "Sahtecilik şüphesi var", "warn"
        else:
            verdict, level = "Sahtecilik izi bulunmadı", "ok"
    details = {
        "ELA-CNN sahte olasılığı": round(probs["cnn"], 3),
        "ELA-EfficientNet-B0 sahte olasılığı": round(probs["effnet"], 3),
    }
    if "vit" in probs:
        details["ELA-ViT sahte olasılığı"] = round(probs["vit"], 3)
    details["ortalama"] = round(avg, 3)
    details["test sonuçları (CASIA 2.0)"] = meta.get("test", {})
    if level == "info":
        details["kararsızlık"] = ("Modeller eğitimde görmediği türden görüntülerde (ör. çok sıkıştırılmış "
                                  "JPEG) çelişebilir; bu durumda sonuç bildirilmez.")
    if image.format != "JPEG":
        verdict += " (JPEG değil, sonuç güvenilir değil)"
        details["not"] = ("Modeller JPEG görüntülerle eğitildi; ELA, sıkıştırılmamış formatlarda "
                          "(PNG, BMP, TIFF) her yeri parlak gösterir.")
    overlay = cv2.cvtColor(np.asarray(ela(image.pil)), cv2.COLOR_RGB2BGR)
    return AnalysisResult(title=TITLE, verdict=verdict, details=details, overlay=overlay,
                          level=level)
