"""Simple prediction interface for the app (P6) and Grad-CAM (P5).

    from src.inference import Predictor
    predictor = Predictor("models/simple_cnn_best.pt")
    predictor.predict(uploaded_file_or_path_or_PIL, top_k=3)
    # -> [{"label": "MONARCH", "probability": 0.91}, ...]
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.models.model_factory import build_model, gradcam_target_layer

DEFAULT_CHECKPOINT = Path("models/simple_cnn_best.pt")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _make_conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class SimpleCNN(nn.Module):
    """Matches the 4-stage CNN checkpoint (32 -> 64 -> 128 -> 256) with classifier.2."""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            _make_conv_block(3, 32),
            _make_conv_block(32, 64),
            _make_conv_block(64, 128),
            _make_conv_block(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def _get_simple_cnn_gradcam_layer(model: nn.Module) -> nn.Module:
    # Last Conv2d layer inside features.3 (index 3 in the sequential block)
    return model.features[3][3]


def load_image(source) -> Image.Image:
    """Accept a path, a file-like object (Streamlit upload) or a PIL image."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    try:
        with Image.open(source) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, TypeError) as error:
        raise ValueError(f"not a valid image: {error}") from error


class Predictor:
    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT, device=None):
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        self.arch = ckpt.get("arch", "simple_cnn")
        self.class_names = list(ckpt["class_names"])
        num_classes = len(self.class_names)
        dropout = float(ckpt.get("dropout", 0.3))

        if self.arch == "simple_cnn":
            self.model = SimpleCNN(num_classes=num_classes, dropout=dropout)
            self.target_layer = _get_simple_cnn_gradcam_layer(self.model)
        else:
            self.model = build_model(
                self.arch,
                num_classes,
                pretrained=False,
                dropout=dropout,
            )
            self.target_layer = gradcam_target_layer(self.model, self.arch)

        state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
        if state_dict is None:
            raise KeyError("Neither 'model_state_dict' nor 'state_dict' found in checkpoint.")
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()

        size = int(ckpt.get("img_size", 96))
        mean = ckpt.get("mean", IMAGENET_MEAN)
        std = ckpt.get("std", IMAGENET_STD)
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    def preprocess(self, source) -> torch.Tensor:
        return self.transform(load_image(source)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_proba(self, source) -> torch.Tensor:
        return torch.softmax(self.model(self.preprocess(source)), dim=1)[0].cpu()

    def predict(self, source, top_k: int = 3):
        probs = self.predict_proba(source)
        top_k = min(top_k, len(self.class_names))
        values, indices = probs.topk(top_k)
        return [
            {"label": self.class_names[i], "probability": float(v)}
            for v, i in zip(values.tolist(), indices.tolist())
        ]


if __name__ == "__main__":
    sample_images = (
        list(Path("data").rglob("*.jpg"))[:1]
        or list(Path("data").rglob("*.png"))[:1]
        or list(Path(".").rglob("*.jpg"))[:1]
        or list(Path(".").rglob("*.png"))[:1]
    )
    if not sample_images:
        print("No sample image found. Pass an image path to Predictor.predict().")
    else:
        predictor = Predictor()
        print("Testing image:", sample_images[0])
        for item in predictor.predict(sample_images[0], top_k=3):
            print(f"- {item['label']}: {item['probability']:.2%}")