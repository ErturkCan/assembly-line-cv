"""Measure per-frame detector latency and FPS on a synthetic video.

The model is YOLOv8n built from its bundled config with random weights, so nothing is
downloaded. The numbers describe speed only and say nothing about detection accuracy.

    python benchmark.py --device cpu --frames 300
    python benchmark.py --device mps --json docs/benchmark.json
"""

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def make_synthetic_video(path, frames=300, width=640, height=480, fps=30, seed=0) -> Path:
    """Write an MP4 of parts moving across a textured belt. Content is irrelevant to speed,
    but a moving scene keeps the decoder honest."""
    rng = np.random.default_rng(seed)
    belt = rng.normal(90, 12, (height, width, 3)).clip(0, 255).astype(np.uint8)
    belt = cv2.GaussianBlur(belt, (5, 5), 0)
    parts = []
    for _ in range(4):
        size = int(rng.integers(height // 8, height // 3))
        parts.append((int(rng.integers(0, width)), int(rng.integers(0, height - size // 2)), size))
    path = Path(path)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write video: {path}")
    try:
        for i in range(frames):
            frame = np.roll(belt, i * 3, axis=1)
            for x0, y, size in parts:
                x = (x0 + i * 6) % (width + size) - size
                cv2.rectangle(frame, (x, y), (x + size, y + size // 2), (170, 170, 175), -1)
                cv2.line(frame, (x + 10, y + 8), (x + size - 15, y + size // 3), (60, 60, 60), 2)
            writer.write(frame)
    finally:
        writer.release()
    return path


def summarize(latencies_s, wall_s=None) -> dict:
    """Percentiles in milliseconds. FPS is frames over summed latency (model-only throughput);
    loop_fps uses the wall time of the whole read/infer loop when given."""
    ms = np.asarray(latencies_s, dtype=float) * 1000
    if ms.size == 0:
        raise ValueError("no latencies to summarize")
    out = {
        "frames": int(ms.size),
        "mean_ms": round(float(ms.mean()), 2),
        "p50_ms": round(float(np.percentile(ms, 50)), 2),
        "p95_ms": round(float(np.percentile(ms, 95)), 2),
        "p99_ms": round(float(np.percentile(ms, 99)), 2),
        "fps": round(float(ms.size / (ms.sum() / 1000)), 1),
    }
    if wall_s:
        out["loop_fps"] = round(ms.size / wall_s, 1)
    return out


def hardware_info() -> dict:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"cpu": cpu, "os": f"{platform.system()} {platform.release()}", "python": platform.python_version()}


def run_benchmark(video, device="cpu", imgsz=640, warmup=20, model_cfg="yolov8n.yaml", conf=0.25) -> dict:
    import torch
    from ultralytics import YOLO

    model = YOLO(model_cfg)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    latencies, seen = [], 0
    loop_start = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            seen += 1
            if seen == warmup + 1:
                loop_start = time.perf_counter()
            t0 = time.perf_counter()
            result = model(frame, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
            result.boxes.data.cpu()  # forces a device sync so MPS timings are complete
            if seen > warmup:
                latencies.append(time.perf_counter() - t0)
    finally:
        cap.release()
    if not latencies:
        raise RuntimeError(f"Video has {seen} frames, need more than warmup={warmup}")
    wall = time.perf_counter() - loop_start
    stats = summarize(latencies, wall)
    stats.update(
        {
            "device": device,
            "imgsz": imgsz,
            "warmup_frames": warmup,
            "model": f"{model_cfg} (random init, speed only)",
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
        }
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="cpu, mps, cuda:0, or a comma list such as cpu,mps")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--video", type=Path, help="Use an existing video instead of a synthetic one")
    parser.add_argument("--json", type=Path, help="Write results to this file")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        video = args.video or make_synthetic_video(
            Path(tmp) / "synthetic.mp4", args.frames + args.warmup, args.width, args.height
        )
        runs = [run_benchmark(video, d.strip(), args.imgsz, args.warmup) for d in args.device.split(",")]

    report = {"hardware": hardware_info(), "video": f"{args.width}x{args.height} synthetic", "runs": runs}
    print(f"Hardware: {report['hardware']['cpu']}, {report['hardware']['os']}")
    print("Model: YOLOv8n from yolov8n.yaml, random weights. Speed only, not accuracy.\n")
    print("| device | imgsz | frames | p50 ms | p95 ms | p99 ms | model FPS | loop FPS |")
    print("|---|---|---|---|---|---|---|---|")
    for r in runs:
        print(
            f"| {r['device']} | {r['imgsz']} | {r['frames']} | {r['p50_ms']} | {r['p95_ms']} | "
            f"{r['p99_ms']} | {r['fps']} | {r['loop_fps']} |"
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
