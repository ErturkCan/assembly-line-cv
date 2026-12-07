"""HTTP inference service for the defect detector.

Run with:  uvicorn --factory service.app:build --host 0.0.0.0 --port 8000 --no-access-log
"""

import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from service.config import Settings
from service.log import configure_logging
from service.metrics import Metrics
from service.model import Detector, load_detector

log = logging.getLogger("service")


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionOut(BaseModel):
    class_name: str = Field(serialization_alias="class")
    class_id: int
    confidence: float
    box: Box


class DetectResponse(BaseModel):
    model: str
    width: int
    height: int
    inference_ms: float
    detections: list[DetectionOut]


def _route_label(request: Request) -> str:
    # Use the route template, not the raw path, so label cardinality stays bounded.
    route = request.scope.get("route")
    return getattr(route, "path", "unmatched")


def create_app(settings: Settings | None = None, detector: Detector | None = None) -> FastAPI:
    """Build the app. Pass `detector` to skip loading weights (used by tests)."""
    settings = settings or Settings()
    metrics = Metrics()

    def _load() -> None:
        loaded = load_detector(settings.model_path, settings.conf_threshold, settings.img_size, settings.device)
        app.state.detector = loaded
        app.state.model_state = "ready" if loaded else "failed"
        metrics.model_ready.set(1 if loaded else 0)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.detector is None:
            # Load in the background so /healthz answers while weights load; /readyz gates traffic.
            app.state.model_state = "loading"
            app.state.loader = threading.Thread(target=_load, name="model-loader", daemon=True)
            app.state.loader.start()
        else:
            app.state.model_state = "ready"
            metrics.model_ready.set(1)
        log.info("service started", extra={"model_path": settings.model_path, "model_state": app.state.model_state})
        yield
        log.info("service stopping")

    app = FastAPI(title="Assembly-line defect detector", version="1.0.0", lifespan=lifespan)
    app.state.detector = detector
    app.state.model_state = "ready" if detector else "loading"
    app.state.loader = None
    app.state.metrics = metrics

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id", "")[:128] or uuid.uuid4().hex
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"request_id": request_id, "path": request.url.path})
            response = JSONResponse({"detail": "internal error"}, status_code=500)
        elapsed = time.perf_counter() - start
        route = _route_label(request)
        metrics.requests.labels(request.method, route, str(response.status_code)).inc()
        metrics.request_latency.labels(request.method, route).observe(elapsed)
        response.headers["X-Request-ID"] = request_id
        log.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "route": route,
                "status": response.status_code,
                "duration_ms": round(elapsed * 1000, 2),
            },
        )
        return response

    @app.get("/healthz")
    def healthz() -> dict:
        """Liveness: the process is up and serving HTTP."""
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        """Readiness: a model is loaded and /detect can serve traffic."""
        state = app.state.model_state
        body = {"status": state, "model": getattr(app.state.detector, "name", None)}
        return JSONResponse(body, status_code=200 if state == "ready" else 503)

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/detect", response_model=DetectResponse)
    def detect(file: Annotated[UploadFile, File()]) -> DetectResponse:
        # A plain `def` endpoint runs in the threadpool, so inference does not block the event loop.
        detector = app.state.detector
        if detector is None:
            raise HTTPException(status_code=503, detail="model not loaded", headers={"Retry-After": "5"})
        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"image larger than {settings.max_upload_bytes} bytes")
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None:
            raise HTTPException(status_code=400, detail="could not decode image")

        start = time.perf_counter()
        detections = detector.predict(image)
        elapsed = time.perf_counter() - start
        metrics.inference_latency.observe(elapsed)
        for d in detections:
            metrics.detections.labels(d.cls).inc()

        height, width = image.shape[:2]
        return DetectResponse(
            model=detector.name,
            width=width,
            height=height,
            inference_ms=round(elapsed * 1000, 2),
            detections=[
                DetectionOut(
                    class_name=d.cls,
                    class_id=d.class_id,
                    confidence=round(d.confidence, 4),
                    box=Box(x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2),
                )
                for d in detections
            ],
        )

    return app


def build() -> FastAPI:
    """Entry point for uvicorn --factory: settings from the environment, JSON logs."""
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    # Route uvicorn's own logs through the JSON handler. The middleware already logs
    # every request with a request id, so the plain-text access log is dropped.
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True
    logging.getLogger("uvicorn.access").disabled = True
    return create_app(settings)
