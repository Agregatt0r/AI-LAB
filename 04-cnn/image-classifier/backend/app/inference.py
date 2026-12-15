"""Model loading and inference. The model is loaded once and reused for every request."""

from __future__ import annotations

from pathlib import Path

import torch

from src.data import CLASSES
from src.evaluate import predict_logits
from src.models import build_model
from src.utils import get_device


class Classifier:
    def __init__(self, checkpoint_path: Path, top_k: int = 3):
        self.device = get_device()
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.kind: str = ckpt["kind"]
        self.normalization: str = ckpt["normalization"]
        self.best_epoch: int = ckpt["best_epoch"]
        self.val_acc: float = ckpt["val_acc"]
        self.model = build_model(self.kind, **ckpt["model_kwargs"]).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.top_k = min(top_k, len(CLASSES))

    @torch.inference_mode()
    def predict(self, image_uint8: torch.Tensor) -> dict:
        """image_uint8: (1, 3, 32, 32) uint8, as produced by src.transforms.pil_to_tensor."""
        logits = predict_logits(self.model, image_uint8, self.device, self.normalization)
        probs = torch.softmax(logits[0], dim=0)
        values, indices = torch.topk(probs, self.top_k)
        top = [{"class": CLASSES[i], "probability": float(v)} for v, i in zip(values.tolist(), indices.tolist())]
        return {"predicted_class": top[0]["class"], "confidence": top[0]["probability"],
                "top_k": top, "probabilities": {c: float(p) for c, p in zip(CLASSES, probs.tolist())}}
