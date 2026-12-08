"""Grad-CAM smoke tests (random weights, no downloads)."""

import io
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.gradcam import explain  # noqa: E402
from src.inference import Predictor  # noqa: E402
from src.models.model_factory import build_model  # noqa: E402

CLASSES = ["A", "B", "C", "D", "E"]


@pytest.fixture(scope="module", params=["efficientnet_b0", "mobilenet_v2"])
def predictor(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("ckpt") / "model.pt"
    model = build_model(request.param, len(CLASSES), pretrained=False)
    torch.save({
        "state_dict": model.state_dict(), "arch": request.param, "dropout": 0.3,
        "class_names": CLASSES, "img_size": 224,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    }, path)
    return Predictor(path, device="cpu")


def test_explain_outputs(predictor):
    result = explain(predictor, Image.new("RGB", (300, 200), color=(120, 60, 200)), top_k=3)
    assert result["overlay"].size == (224, 224)
    cam = result["heatmap"]
    assert cam.shape == (224, 224)
    assert 0.0 <= cam.min() and cam.max() <= 1.0
    assert len(result["predictions"]) == 3
    assert result["target_class"] in CLASSES


def test_hooks_are_removed(predictor):
    explain(predictor, Image.new("RGB", (64, 64)))
    assert len(predictor.target_layer._forward_hooks) == 0


def test_explain_a_chosen_class(predictor):
    assert explain(predictor, Image.new("RGB", (64, 64)), class_idx=2)["target_class"] == "C"


def test_explain_accepts_file_like(predictor):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 200, 30)).save(buffer, format="JPEG")
    buffer.seek(0)
    assert explain(predictor, buffer)["overlay"].size == (224, 224)


def test_invalid_image_raises(predictor):
    with pytest.raises(ValueError):
        explain(predictor, io.BytesIO(b"not an image"))