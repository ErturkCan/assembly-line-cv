import os

# Keep Ultralytics from making network calls (update checks, telemetry) during tests.
os.environ.setdefault("YOLO_OFFLINE", "1")
