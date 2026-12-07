"""Detector interface and the Ultralytics-backed implementation."""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    cls: str
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class Detector(Protocol):
    name: str

    def predict(self, image: np.ndarray) -> list[Detection]: ...


class YoloDetector:
    """Wraps an Ultralytics YOLO model. Calls are serialised with a lock."""

    def __init__(self, weights: str, conf: float = 0.4, img_size: int = 640, device: str = "cpu"):
        from ultralytics import YOLO  # imported here so the API module loads without torch

        self.name = Path(weights).name
        self.conf = conf
        self.img_size = img_size
        self.device = device
        self._model = YOLO(weights)
        self._lock = threading.Lock()

    def warmup(self) -> None:
        self.predict(np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8))

    def predict(self, image: np.ndarray) -> list[Detection]:
        with self._lock:
            result = self._model(image, conf=self.conf, imgsz=self.img_size, device=self.device, verbose=False)[0]
        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            detections.append(Detection(result.names[class_id], class_id, float(box.conf[0]), x1, y1, x2, y2))
        return detections


def load_detector(weights: str, conf: float, img_size: int, device: str) -> YoloDetector | None:
    """Load and warm up the model. Returns None instead of raising so the process can stay up unready."""
    if not Path(weights).is_file():
        log.warning("model file not found, service will report not ready", extra={"model_path": weights})
        return None
    try:
        detector = YoloDetector(weights, conf=conf, img_size=img_size, device=device)
        detector.warmup()
    except Exception:
        log.exception("model failed to load", extra={"model_path": weights})
        return None
    log.info("model loaded", extra={"model_path": weights, "device": device})
    return detector
