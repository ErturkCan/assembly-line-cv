import json
import logging

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from service.app import create_app
from service.config import Settings
from service.log import JsonFormatter
from service.model import Detection


class StubDetector:
    name = "stub.pt"

    def __init__(self):
        self.calls = 0

    def predict(self, image):
        self.calls += 1
        self.last_image = image
        return [
            Detection("scratch", 0, 0.91, 10.0, 12.0, 40.0, 30.0),
            Detection("dent", 1, 0.55, 5.0, 5.0, 20.0, 25.0),
        ]


def _png(width=64, height=48) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((height, width, 3), 128, dtype=np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture
def client():
    with TestClient(create_app(detector=StubDetector())) as c:
        yield c


@pytest.fixture
def unready_client(tmp_path):
    app = create_app(Settings(model_path=str(tmp_path / "missing.pt")))
    with TestClient(app) as c:
        app.state.loader.join(timeout=10)
        yield c


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ready_with_model(client):
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json()["model"] == "stub.pt"


def test_missing_model_is_live_but_not_ready(unready_client):
    assert unready_client.get("/healthz").status_code == 200
    r = unready_client.get("/readyz")
    assert r.status_code == 503
    assert r.json()["status"] == "failed"


def test_detect_without_model_returns_503(unready_client):
    r = unready_client.post("/detect", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 503
    assert r.headers["retry-after"] == "5"


def test_detect_response_shape(client):
    r = client.post("/detect", files={"file": ("a.png", _png(64, 48), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "stub.pt"
    assert (body["width"], body["height"]) == (64, 48)
    assert body["inference_ms"] >= 0
    assert len(body["detections"]) == 2
    first = body["detections"][0]
    assert set(first) == {"class", "class_id", "confidence", "box"}
    assert first["class"] == "scratch"
    assert first["box"] == {"x1": 10.0, "y1": 12.0, "x2": 40.0, "y2": 30.0}


def test_detect_rejects_non_image(client):
    r = client.post("/detect", files={"file": ("a.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_detect_rejects_large_upload():
    app = create_app(Settings(max_upload_bytes=100), detector=StubDetector())
    with TestClient(app) as c:
        r = c.post("/detect", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 413


def _noise_png(width, height) -> bytes:
    rng = np.random.default_rng(0)
    ok, buf = cv2.imencode(".png", rng.integers(0, 255, (height, width, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def test_oversized_content_length_rejected_before_endpoint():
    stub = StubDetector()
    app = create_app(Settings(max_upload_bytes=1024), detector=stub)
    body = _noise_png(200, 200)  # about 120 KB, above 1 KB plus multipart allowance
    assert len(body) > 1024 + 16 * 1024
    with TestClient(app) as c:
        r = c.post("/detect", files={"file": ("a.png", body, "image/png")})
        text = c.get("/metrics").text
    assert r.status_code == 413
    assert stub.calls == 0
    assert 'http_requests_total{method="POST",route="/detect",status="413"} 1.0' in text


def test_declared_content_length_over_limit_is_rejected():
    app = create_app(Settings(max_upload_bytes=1024), detector=StubDetector())
    with TestClient(app) as c:
        r = c.post("/detect", content=b"x" * 64, headers={"Content-Length": "999999999"})
    assert r.status_code == 413


def test_chunked_body_over_limit_is_aborted():
    stub = StubDetector()
    app = create_app(Settings(max_upload_bytes=1024), detector=stub)

    def chunks():
        for _ in range(64):
            yield b"x" * 1024

    with TestClient(app) as c:
        r = c.post("/detect", content=chunks(), headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
    assert stub.calls == 0


def test_oversized_dimensions_rejected_before_decode():
    stub = StubDetector()
    # 5000x5000 single-channel zeros compress to a few KB but would decode to 25 M pixels.
    ok, buf = cv2.imencode(".png", np.zeros((5000, 5000), dtype=np.uint8))
    assert ok and len(buf) < 100_000
    with TestClient(create_app(detector=stub)) as c:
        r = c.post("/detect", files={"file": ("bomb.png", buf.tobytes(), "image/png")})
    assert r.status_code == 413
    assert "5000x5000" in r.json()["detail"]
    assert stub.calls == 0


def test_pixel_limit_is_configurable():
    app = create_app(Settings(max_image_pixels=100 * 100), detector=StubDetector())
    with TestClient(app) as c:
        assert c.post("/detect", files={"file": ("a.png", _png(100, 100), "image/png")}).status_code == 200
        assert c.post("/detect", files={"file": ("a.png", _png(101, 100), "image/png")}).status_code == 413


def test_normal_image_still_accepted_with_limits():
    app = create_app(Settings(max_upload_bytes=1024 * 1024), detector=StubDetector())
    with TestClient(app) as c:
        r = c.post("/detect", files={"file": ("a.png", _noise_png(200, 200), "image/png")})
    assert r.status_code == 200
    assert (r.json()["width"], r.json()["height"]) == (200, 200)


def test_decoded_shape_is_checked_after_decode(monkeypatch):
    # Simulate a file whose header passes the size check but decodes larger than the limit.
    import service.app as app_module

    stub = StubDetector()
    huge = np.broadcast_to(np.zeros(3, dtype=np.uint8), (5000, 5000, 3))  # a view, no allocation
    monkeypatch.setattr(app_module.np, "asarray", lambda _img: huge)
    with TestClient(create_app(detector=stub)) as c:
        r = c.post("/detect", files={"file": ("a.png", _png(64, 48), "image/png")})
    assert r.status_code == 413
    assert stub.calls == 0


def test_detector_receives_bgr_image(client):
    red_bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    red_bgr[:, :, 2] = 255
    ok, buf = cv2.imencode(".png", red_bgr)
    assert ok
    stub = client.app.state.detector
    assert client.post("/detect", files={"file": ("r.png", buf.tobytes(), "image/png")}).status_code == 200
    assert stub.last_image.shape == (8, 8, 3)
    assert stub.last_image[0, 0].tolist() == [0, 0, 255]


def test_request_id_is_echoed(client):
    assert client.get("/healthz", headers={"X-Request-ID": "abc123"}).headers["x-request-id"] == "abc123"
    assert len(client.get("/healthz").headers["x-request-id"]) == 32


def test_metrics_format(client):
    client.get("/healthz")
    client.post("/detect", files={"file": ("a.png", _png(), "image/png")})
    client.post("/detect", files={"file": ("a.txt", b"nope", "text/plain")})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert "# TYPE http_requests_total counter" in text
    assert 'http_requests_total{method="POST",route="/detect",status="200"} 1.0' in text
    assert 'http_requests_total{method="POST",route="/detect",status="400"} 1.0' in text
    assert 'http_requests_total{method="GET",route="/healthz",status="200"} 1.0' in text
    assert "# TYPE http_request_duration_seconds histogram" in text
    assert 'http_request_duration_seconds_bucket{le="+Inf",method="POST",route="/detect"} 2.0' in text
    assert "# TYPE inference_duration_seconds histogram" in text
    assert "inference_duration_seconds_count 1.0" in text
    assert 'detections_total{class_name="scratch"} 1.0' in text
    assert "model_ready 1.0" in text


def test_unknown_route_uses_bounded_label(client):
    client.get("/does-not-exist/123")
    text = client.get("/metrics").text
    assert 'route="unmatched",status="404"' in text
    assert "does-not-exist" not in text


def test_json_log_lines_include_extra_fields():
    record = logging.makeLogRecord({"msg": "request", "levelname": "INFO", "name": "service", "status": 200})
    line = json.loads(JsonFormatter().format(record))
    assert line["msg"] == "request"
    assert line["level"] == "info"
    assert line["status"] == 200
    assert line["ts"].endswith("Z")


def test_yolo_detector_from_config_without_weights():
    # Builds the network from the bundled yolov8n.yaml with random weights: no download.
    from service.model import YoloDetector

    detector = YoloDetector("yolov8n.yaml", img_size=160)
    out = detector.predict(np.zeros((120, 160, 3), dtype=np.uint8))
    assert isinstance(out, list)
    assert all(isinstance(d, Detection) for d in out)
