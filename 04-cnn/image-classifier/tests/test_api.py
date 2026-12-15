"""API tests with a tiny randomly initialized checkpoint (no CIFAR-10 needed).

Covers: model loaded once at startup, GET /health, POST /predict success,
content-type / size / empty / corrupt-file validation, and probability normalization.
"""

import io
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from src.data import CLASSES
from src.models import build_model
from src.utils import CHECKPOINT_DIR


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> Path:
    """Save a small MLP checkpoint in the same format as src.train."""
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    kwargs = {"hidden": (32,), "dropout": 0.0}
    model = build_model("mlp", **kwargs)
    torch.save({"state_dict": model.state_dict(), "kind": "mlp", "model_kwargs": kwargs,
                "normalization": "cifar", "best_epoch": 1, "val_acc": 0.0, "config": {}}, path)
    return path


@pytest.fixture(scope="module")
def client(tiny_checkpoint):
    settings = Settings(checkpoint_path=tiny_checkpoint, top_k=3, max_upload_bytes=200_000,
                        allowed_content_types=("image/png", "image/jpeg"),
                        cors_origins=("http://localhost:5173",))
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def png_bytes(size=(64, 64), color=(120, 60, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_health_reports_loaded_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_kind"] == "mlp"


def test_predict_returns_class_probabilities_and_top_k(client):
    r = client.post("/predict", files={"file": ("cat.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in CLASSES
    assert len(body["top_k"]) == 3
    assert set(body["probabilities"]) == set(CLASSES)
    total = sum(body["probabilities"].values())
    assert total == pytest.approx(1.0, abs=1e-5)
    assert body["top_k"][0]["class"] == body["predicted_class"]
    assert body["filename"] == "cat.png"


def test_predict_rejects_unsupported_content_type(client):
    r = client.post("/predict", files={"file": ("x.gif", png_bytes(), "image/gif")})
    assert r.status_code == 415


def test_predict_rejects_empty_file(client):
    r = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 400


def test_predict_rejects_oversized_file(client):
    # Random noise does not compress, so the PNG is larger than the 200 KB test limit.
    noise = Image.frombytes("RGB", (512, 512), torch.randint(0, 256, (512 * 512 * 3,), dtype=torch.uint8).numpy().tobytes())
    buf = io.BytesIO()
    noise.save(buf, format="PNG")
    big = buf.getvalue()
    assert len(big) > 200_000
    r = client.post("/predict", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413


def test_predict_rejects_corrupt_image(client):
    r = client.post("/predict", files={"file": ("bad.png", b"not really a png", "image/png")})
    assert r.status_code == 400


def test_predict_requires_file_field(client):
    r = client.post("/predict")
    assert r.status_code == 422


def test_startup_fails_without_checkpoint(tmp_path):
    settings = Settings(checkpoint_path=tmp_path / "missing.pt")
    app = create_app(settings)
    with pytest.raises(RuntimeError, match="checkpoint not found"):
        with TestClient(app):
            pass
