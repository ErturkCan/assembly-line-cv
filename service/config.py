"""Service settings, read from environment variables."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model_path: str = "models/best.pt"
    conf_threshold: float = 0.4
    img_size: int = 640
    device: str = "cpu"
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 4096 * 4096
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_path=os.getenv("MODEL_PATH", cls.model_path),
            conf_threshold=float(os.getenv("CONF_THRESHOLD", cls.conf_threshold)),
            img_size=int(os.getenv("IMG_SIZE", cls.img_size)),
            device=os.getenv("DEVICE", cls.device),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", cls.max_upload_bytes)),
            max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", cls.max_image_pixels)),
            log_level=os.getenv("LOG_LEVEL", cls.log_level),
        )
