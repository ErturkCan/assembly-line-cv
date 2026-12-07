# Assembly-line computer vision

[![CI](https://github.com/ErturkCan/assembly-line-cv/actions/workflows/ci.yml/badge.svg)](https://github.com/ErturkCan/assembly-line-cv/actions/workflows/ci.yml)

Python scripts for training a YOLO detector and running it on video with OpenCV. At Fiat Stellantis (June–September 2025) I deployed a real-time defect detector running at 30+ FPS on an automotive assembly line. This repository is an independent re-implementation of the training and inference code.

This repository contains the training and inference code. A dataset, trained defect-detection weights and production benchmark logs are not included. The example class names are a starting point for a custom dataset.

It also includes an HTTP inference service with health checks and Prometheus metrics, a Dockerfile, a latency benchmark and a synthetic image generator, so the serving path can be run and tested without any company data.

## Run

Use Python 3.11 or later, from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Prepare images and YOLO labels under `data/images/{train,val,test}` and `data/labels/{train,val,test}`. Each label line is `class_id x_center y_center width height`, with coordinates normalized to the image size. Set an absolute dataset root in `data/defects.yaml` and update the class names to match your labels. The configuration is not a NEU dataset conversion.

```bash
python train.py --data data/defects.yaml --model yolov8n.pt --epochs 100
python evaluate.py --data data/defects.yaml --model runs/train/defect_detector/weights/best.pt
python detect.py --source /path/to/video.mp4 --model runs/train/defect_detector/weights/best.pt
python detect.py --source 0 --model /path/to/defect-weights.pt --save annotated.mp4
```

Training may download the base YOLO weights. Those base weights alone do not detect the custom defect classes. Ultralytics may increment a run directory when it already exists; use the checkpoint path printed by training.

## Architecture

```mermaid
flowchart LR
    subgraph offline[Offline]
        gen[synthetic_defects.py] --> ds[(YOLO dataset)]
        real[(Labelled line images)] --> ds
        ds --> train[train.py] --> w[(weights .pt)]
        w --> eval[evaluate.py]
    end
    subgraph online[Serving]
        cam[Camera or video] --> det[detect.py] --> out[Annotated MP4 and CSV log]
        client[Client] -- POST /detect --> api[FastAPI service]
        w -- MODEL_PATH --> api
        api -- JSON detections --> client
        orch[Orchestrator] -- /healthz, /readyz --> api
        prom[Prometheus] -- /metrics --> api
    end
```

Inside the service, a request passes through a logging and metrics middleware, then a body size limit, then the endpoint. The endpoint checks the image dimensions from the header, decodes with Pillow, and calls the model under a lock. Weights load in a background thread at startup, so the process answers `/healthz` straight away and `/readyz` only turns 200 once the model is warm.

## Inference service

| Endpoint | Purpose |
|---|---|
| `POST /detect` | Multipart image upload (`file`). Returns detections as JSON. |
| `GET /healthz` | Liveness. 200 while the process is serving HTTP. |
| `GET /readyz` | Readiness. 200 once a model is loaded, 503 while loading or if the model is missing. |
| `GET /metrics` | Prometheus text format. |

Metrics: `http_requests_total{method,route,status}`, `http_request_duration_seconds` (histogram), `inference_duration_seconds` (histogram, model call only), `detections_total{class_name}` and `model_ready`. Route labels use the route template, and unknown paths share one `unmatched` label, so label cardinality stays bounded.

Logs are one JSON object per line on stdout, with a request id that is taken from `X-Request-ID` or generated, and returned in the response header.

Configuration is through environment variables:

| Variable | Default | |
|---|---|---|
| `MODEL_PATH` | `models/best.pt` (`/models/model.pt` in Docker) | Weights to load. If missing, the service starts and `/readyz` returns 503. |
| `CONF_THRESHOLD` | `0.4` | Minimum confidence. |
| `IMG_SIZE` | `640` | Inference size. |
| `DEVICE` | `cpu` | `cpu`, `mps` or a CUDA index. |
| `MAX_UPLOAD_BYTES` | `10485760` | Larger bodies get 413 before they are buffered. |
| `MAX_IMAGE_PIXELS` | `16777216` | Larger images (by header and after decoding) get 413. |
| `LOG_LEVEL` | `INFO` | |

### Run the service

Locally:

```bash
MODEL_PATH=runs/train/defect_detector/weights/best.pt \
  uvicorn --factory service.app:build --host 0.0.0.0 --port 8000 --no-access-log
curl -F file=@part.jpg localhost:8000/detect
```

With Docker. The image does not contain weights; mount them at `/models`:

```bash
docker build -t assembly-line-cv .
docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" assembly-line-cv
```

The image uses `python:3.12-slim`, CPU-only torch, runs as a non-root user and has a `HEALTHCHECK` on `/healthz`. I built it and checked `/healthz`, `/readyz` and `/detect` locally; CI does not build it.

Example response for one synthetic validation image (two labelled dents), from the model trained on the synthetic data below with `IMG_SIZE=320`:

```json
{
  "model": "best.pt",
  "width": 320,
  "height": 320,
  "inference_ms": 14.74,
  "detections": [
    {"class": "dent", "class_id": 1, "confidence": 0.9365, "box": {"x1": 16.5, "y1": 151.1, "x2": 42.7, "y2": 177.4}},
    {"class": "dent", "class_id": 1, "confidence": 0.8015, "box": {"x1": 219.6, "y1": 97.8, "x2": 267.0, "y2": 145.9}}
  ]
}
```

One uvicorn worker runs one model, and inference calls are serialised with a lock. To handle more load I would run more replicas behind a load balancer rather than more threads per process.

## Benchmark

`benchmark.py` writes a synthetic 640x480 video with OpenCV, runs YOLOv8n on every frame and reports per-frame latency and FPS. The model is built from `yolov8n.yaml` with **random weights**, so nothing is downloaded and **the numbers measure speed only, not detection quality**.

```bash
python benchmark.py --device cpu,mps --frames 300 --json docs/benchmark-m4pro.json
```

Measured on an **Apple M4 Pro** (macOS, Python 3.12, torch 2.15.0, 8 torch threads), imgsz 640, 300 frames after 20 warm-up frames. Raw output: [`docs/benchmark-m4pro.json`](docs/benchmark-m4pro.json).

| Device | p50 ms | p95 ms | p99 ms | Model FPS | Loop FPS |
|---|---|---|---|---|---|
| CPU | 29.03 | 34.28 | 38.61 | 33.8 | 33.7 |
| MPS (Apple GPU) | 7.24 | 8.28 | 9.16 | 136.8 | 134.6 |

Caveats:

- Random weights, speed only. A trained model has the same network cost, but the number of boxes reaching NMS can differ.
- Latency covers the Ultralytics call (preprocess, forward pass, NMS) plus a device sync. Loop FPS adds video decode. Neither includes drawing, display, logging or HTTP.
- Batch size 1, one stream, laptop hardware. A second run gave CPU p50 27.66 ms and p95 29.89 ms, MPS p50 6.90 ms and p95 10.44 ms, so expect a few ms of run-to-run noise, more in the tail.
- These numbers are not the production figures from the assembly line, which used different hardware and a trained model.

## Synthetic data

<img src="docs/synthetic-samples.jpg" width="640" alt="Illustrative: procedural synthetic defect samples with their ground-truth boxes" />

*Illustrative: generated samples with ground-truth boxes. These are procedural drawings, not real line images.*

`synthetic_defects.py` draws brushed-metal backgrounds with scratches, dents, paint bubbles and contamination spots, and writes a YOLO-format dataset with a `data.yaml`. It is seeded and needs no downloads.

```bash
python synthetic_defects.py --out data/synthetic --train 400 --val 100 --preview docs/synthetic-samples.jpg
python train.py --data data/synthetic/data.yaml --model yolov8n.yaml --epochs 30 --imgsz 320 --device mps --no-plots
```

I ran that command once on the Apple M4 Pro (MPS). It trained YOLOv8n from random weights, no pretrained checkpoint, and took 2 min 21 s wall time. Validation on the 100 generated validation images (190 boxes):

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| all | 0.849 | 0.769 | 0.831 | 0.571 |
| scratch | 0.548 | 0.319 | 0.454 | 0.179 |
| dent | 0.950 | 0.933 | 0.993 | 0.718 |
| paint_bubble | 0.939 | 0.885 | 0.931 | 0.669 |
| contamination | 0.961 | 0.940 | 0.948 | 0.719 |

**These are synthetic-data results.** Train and validation images come from the same generator, so the scores show that the training and evaluation code works end to end. They do not predict accuracy on real parts. Thin scratches are the hardest class at 320 px. The trained weights are not committed.

## Public data and weights (optional)

Nothing here is downloaded by the tests, CI or the Docker build. Both items go into gitignored folders and are never committed.

| Item | Source | Size | License or terms |
|---|---|---|---|
| `yolov8n.pt` (COCO-pretrained) | [Ultralytics assets release v8.3.0](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) | 6,549,796 bytes | AGPL-3.0 |
| NEU-DET (steel surface defects, VOC XML boxes) | [Official NEU page, Kechen Song](https://faculty.neu.edu.cn/songkc/en/zhym/263264/list/index.htm), Google Drive or Baidu Pan links | 1,800 grayscale 200x200 images, six classes; archive size not checked | No formal license; the authors ask for citation of their papers, including He et al., IEEE TIM 2020 |

```bash
python scripts/download_weights.py                        # writes weights/yolov8n.pt, checks the size
python neu_to_yolo.py --src data/neu-det --out data/neu-det-yolo
python train.py --data data/neu-det-yolo/data.yaml --model weights/yolov8n.pt --imgsz 224 --device mps --no-plots
```

NEU-DET is only offered through Google Drive and Baidu Pan links, so I have not scripted its download. Unpack it by hand under `data/neu-det/`. `neu_to_yolo.py` searches that folder for the XML annotations, matches each to its image, maps the six class names to ids and writes a seeded 80/20 split with a `data.yaml`. I have not trained on NEU-DET in this repository, so there are no public-dataset metrics here.

## Code

### Public sample

<img src="demo/coco-sample.jpg" width="260" alt="Actual pretrained YOLOv8n output on the Ultralytics bus sample" />

This is an inference and annotation example using **pretrained YOLOv8n COCO weights** and the [public Ultralytics bus sample](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg). It exercises the same `draw_detections` helper as video inference. It does **not** use defect weights, company footage or a production test set.

```bash
python demo.py --model yolov8n.pt
```

The command may download the pretrained weights. Output and actual detection records go to `demo/coco-sample.jpg` and `demo/result.json`. Custom defects still require a labelled dataset and trained checkpoint.

### Files

- `train.py`: fine-tuning and validation through Ultralytics.
- `evaluate.py`: mAP, precision and recall, saved to `eval_results.json`.
- `detect.py`: video/webcam input, annotations, optional MP4 output and an FPS counter. Press `q` to stop the preview; use `--no-display` without a desktop.
- `service/`: FastAPI app, model wrapper, metrics, upload limits and JSON logging.
- `benchmark.py`: latency and FPS on a synthetic video.
- `synthetic_defects.py`: procedural YOLO dataset generator.
- `neu_to_yolo.py`, `scripts/download_weights.py`: optional public data and weights.
- `utils/`: bounding-box drawing, detection logs and augmentation helpers.

The FPS overlay in `detect.py` measures the whole loop, including display and logging. It is not a standalone model benchmark. Evaluation results depend on the data split, checkpoint and hardware used.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

The tests cover the API with a stub model (health, readiness without a model, `/detect` response shape, upload and pixel limits, metrics format), the benchmark helpers, the generator's label format, the NEU-DET converter on small fake annotations and the video loop in `detect.py`. One test builds YOLOv8n from its config to check the real model wrapper; nothing downloads weights or data. GitHub Actions runs the same commands on Python 3.11 and 3.12 with CPU-only torch.
