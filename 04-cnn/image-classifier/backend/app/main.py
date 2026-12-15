"""FastAPI backend: GET /health and POST /predict for the CIFAR-10 classifier.

Run from 04-cnn/image-classifier:
    MODEL_CHECKPOINT=checkpoints/best.pt uvicorn app.main:app --app-dir backend --reload
"""

from __future__ import annotations

import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from app.config import Settings, load_settings
from app.inference import Classifier
from src.transforms import pil_to_tensor


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    if not settings.checkpoint_path.exists():
        raise RuntimeError(f"checkpoint not found: {settings.checkpoint_path}. "
                           "Train a model first or set MODEL_CHECKPOINT.")
    app.state.classifier = Classifier(settings.checkpoint_path, top_k=settings.top_k)
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(title="CIFAR-10 Image Classifier", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health(request: Request):
        clf = getattr(request.app.state, "classifier", None)
        if clf is None:
            raise HTTPException(status_code=503, detail="model is not loaded")
        return {"status": "ok", "model_kind": clf.kind, "device": str(clf.device),
                "best_epoch": clf.best_epoch, "val_accuracy": clf.val_acc}

    @app.post("/predict")
    async def predict(request: Request, file: UploadFile = File(...)):
        settings: Settings = request.app.state.settings
        clf: Classifier | None = getattr(request.app.state, "classifier", None)
        if clf is None:
            raise HTTPException(status_code=503, detail="model is not loaded")

        if file.content_type not in settings.allowed_content_types:
            raise HTTPException(status_code=415,
                                detail=f"unsupported type {file.content_type!r}; "
                                       f"allowed: {', '.join(settings.allowed_content_types)}")
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) == 0:
            raise HTTPException(status_code=400, detail="empty file")
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(status_code=413,
                                detail=f"file larger than {settings.max_upload_bytes // (1024 * 1024)} MB")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(status_code=400, detail="file is not a valid image")

        result = clf.predict(pil_to_tensor(image))
        result["filename"] = file.filename
        return result

    return app


app = create_app()
