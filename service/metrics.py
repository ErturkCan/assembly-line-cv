"""Prometheus metrics. Each app gets its own registry so tests stay isolated."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

# Buckets in seconds, from 5 ms to 5 s: covers small CPU models up to slow cold starts.
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5, 5.0)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "http_requests_total",
            "HTTP requests by route and status code.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.request_latency = Histogram(
            "http_request_duration_seconds",
            "Wall time from request received to response sent.",
            ["method", "route"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.inference_latency = Histogram(
            "inference_duration_seconds",
            "Time spent in the model call only, excluding upload and decode.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.detections = Counter(
            "detections_total",
            "Objects returned by /detect, by class.",
            ["class_name"],
            registry=self.registry,
        )
        self.model_ready = Gauge(
            "model_ready",
            "1 when a model is loaded and the service can serve /detect.",
            registry=self.registry,
        )
