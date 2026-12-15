"""Runtime settings, read from environment variables with safe defaults."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    checkpoint_path: Path
    top_k: int = 3
    max_upload_bytes: int = 5 * 1024 * 1024  # 5 MB
    allowed_content_types: tuple[str, ...] = ("image/jpeg", "image/png", "image/webp", "image/bmp")
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")


def load_settings() -> Settings:
    default_ckpt = PROJECT_ROOT / "checkpoints" / "best.pt"
    return Settings(
        checkpoint_path=Path(os.getenv("MODEL_CHECKPOINT", str(default_ckpt))),
        top_k=int(os.getenv("TOP_K", "3")),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024,
        cors_origins=tuple(o.strip() for o in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()),
    )
