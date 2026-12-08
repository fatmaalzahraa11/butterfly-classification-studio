"""Smoke tests for the model factory and the prediction interface (no downloads)."""

import io
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference import Predictor  # noqa: E402
from src.models.model_factory import build_model  # noqa: E402

CLASSES = ["A", "B", "C", "D", "E"]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("ckpt") / "model.pt"
    model = build_model("efficientnet_b0", len(CLASSES), pretrained=False)
    torch.save({
        "state_dict": model.state_dict(), "arch": "efficientnet_b0", "dropout": 0.3,
        "class_names": CLASSES, "img_size": 224,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    }, path)
    return path


def test_predict_returns_sorted_top3(checkpoint):
    predictor = Predictor(checkpoint, device="cpu")
    image = Image.new("RGB", (300, 200), color=(120, 60, 200))
    result = predictor.predict(image, top_k=3)
    assert len(result) == 3
    probs = [r["probability"] for r in result]
    assert probs == sorted(probs, reverse=True)
    assert all(r["label"] in CLASSES for r in result)
    assert 0.0 <= sum(probs) <= 1.0 + 1e-6


def test_predict_accepts_file_like_upload(checkpoint):
    predictor = Predictor(checkpoint, device="cpu")
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 200, 30)).save(buffer, format="JPEG")
    buffer.seek(0)
    assert len(predictor.predict(buffer, top_k=1)) == 1


def test_invalid_image_raises_value_error(checkpoint):
    predictor = Predictor(checkpoint, device="cpu")
    with pytest.raises(ValueError):
        predictor.predict(io.BytesIO(b"this is not an image"))


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor(tmp_path / "nope.pt")
        

@pytest.mark.parametrize("arch", ["efficientnet_b0", "mobilenet_v2"])
def test_build_model_output_shape(arch):
    model = build_model(arch, 5, pretrained=False).eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 3, 224, 224))
    assert output.shape == (1, 5)