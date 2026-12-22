"""US3 white-box testleri. Gerçek ağırlıklar yerine geçici klasörde rastgele ağırlıklar kullanılır."""
import io
import json
import urllib.error
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

import core.forgery_ai as fa  # noqa: E402
from core.loader import load_image  # noqa: E402

PHOTO = Path(__file__).parent / "data" / "us5" / "zidane.jpg"


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(fa, "MODELS", tmp_path)
    fa._models.cache_clear()
    yield tmp_path
    fa._models.cache_clear()


@pytest.fixture
def random_weights(models_dir):
    torch.manual_seed(0)
    torch.save(fa.build_cnn().state_dict(), models_dir / fa.LOCAL["cnn"])
    torch.save(fa.build_effnet().state_dict(), models_dir / fa.LOCAL["effnet"])
    meta = {"test": {"ela_cnn": {"accuracy": 0.9}, "ela_effnet": {"accuracy": 0.95}}}
    (models_dir / fa.LOCAL["meta"]).write_text(json.dumps(meta), encoding="utf-8")
    return models_dir


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(buf, format="PNG")
    return load_image(buf.getvalue(), "x.png")


def test_ela_array_matches_training_input():
    arr = fa.ela_array(Image.open(PHOTO))
    assert arr.shape == (fa.INPUT_SIZE, fa.INPUT_SIZE, 3) and arr.dtype == np.uint8
    assert np.array_equal(arr, fa.ela_array(Image.open(PHOTO)))  # aynı girdi, aynı ELA


def test_two_models_give_probabilities(random_weights):
    image = load_image(PHOTO.read_bytes(), "zidane.jpg")
    result = fa.analyze(image)
    assert result.title == fa.TITLE
    for key in ("ELA-CNN sahte olasılığı", "ELA-EfficientNet-B0 sahte olasılığı"):
        assert 0.0 <= result.details[key] <= 1.0
    assert result.verdict in ("Sahtecilik şüphesi var", "Sahtecilik izi bulunmadı",
                              "Kararsız: iki model farklı karar verdi")
    assert result.overlay.shape == image.bgr.shape
    assert result.details["test sonuçları (CASIA 2.0)"]["ela_effnet"]["accuracy"] == 0.95


@pytest.mark.parametrize("cnn, effnet, level, start", [
    (0.9, 0.8, "warn", "Sahtecilik şüphesi"),
    (0.1, 0.2, "ok", "Sahtecilik izi bulunmadı"),
    (0.41, 0.88, "info", "Kararsız"),  # iki model çelişiyor: ortalama 0.645 olsa da karar verilmez
])
def test_verdict_follows_both_models(random_weights, monkeypatch, cnn, effnet, level, start):
    monkeypatch.setattr(fa, "predict", lambda img: {"cnn": cnn, "effnet": effnet})
    result = fa.analyze(load_image(PHOTO.read_bytes(), "zidane.jpg"))
    assert result.level == level and result.verdict.startswith(start)
    assert ("kararsızlık" in result.details) == (level == "info")


def test_non_jpeg_is_flagged_as_unreliable(random_weights):
    result = fa.analyze(_png())
    assert "JPEG değil" in result.verdict
    assert "not" in result.details


def test_missing_models_without_internet_does_not_crash(models_dir, monkeypatch):
    def offline(*args, **kwargs):
        raise urllib.error.URLError("internet yok")

    monkeypatch.setattr(fa.urllib.request, "urlretrieve", offline)
    result = fa.analyze(_png())
    assert "internet" in result.verdict
    assert "hata" in result.details


def test_models_downloaded_from_release(models_dir, monkeypatch):
    urls = []

    def fake_download(url, dest):
        urls.append(url)
        Path(dest).write_bytes(b"x")

    monkeypatch.setattr(fa.urllib.request, "urlretrieve", fake_download)
    path = fa._fetch("effnet")
    assert urls == [fa.RELEASE_URL + "ela_effnet.pt"]
    assert path == models_dir / "us3_ela_effnet.pt" and path.exists()
    fa._fetch("effnet")
    assert len(urls) == 1  # ikinci kez indirmez


def test_vit_architecture_runs_forward_pass():
    model = fa.build_vit().eval()
    x = torch.zeros((1, 3, fa.INPUT_SIZE, fa.INPUT_SIZE))
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, len(fa.CLASSES))


@pytest.mark.parametrize("vit_prob, level, start", [
    (0.85, "warn", "Sahtecilik şüphesi"),
    (0.15, "ok", "Sahtecilik izi bulunmadı"),
])
def test_three_models_majority_vote_resolves_tie(random_weights, monkeypatch, vit_prob, level, start):
    torch.manual_seed(0)
    torch.save(fa.build_vit().state_dict(), random_weights / fa.OPT_LOCAL["vit"])
    fa._models.cache_clear()

    # İlk çalıştırmada ViT ağırlığının gerçekten yüklendiğini doğrula
    loaded_probs = fa.predict(Image.open(PHOTO))
    assert set(loaded_probs.keys()) == {"cnn", "effnet", "vit"}

    # CNN (0.41) ve EfficientNet (0.88) çeliştiğinde ViT çoğunluk oyuyla karar vermeli
    monkeypatch.setattr(fa, "predict", lambda img: {"cnn": 0.41, "effnet": 0.88, "vit": vit_prob})
    result = fa.analyze(load_image(PHOTO.read_bytes(), "zidane.jpg"))
    assert result.level == level
    assert result.verdict.startswith(start)
    assert "ELA-ViT sahte olasılığı" in result.details
