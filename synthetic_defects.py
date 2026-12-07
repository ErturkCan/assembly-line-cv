"""Generate a small YOLO-format dataset of procedural surface defects.

The images are drawn with OpenCV: brushed-metal backgrounds with scratches, dents, paint
bubbles and contamination spots. They exist to exercise the training, evaluation and
serving code without any external data. They are not a substitute for real line images.

    python synthetic_defects.py --out data/synthetic --train 400 --val 100
    python train.py --data data/synthetic/data.yaml --model yolov8n.yaml --epochs 30 --imgsz 320 --no-plots
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

# Same order as data/defects.yaml.
CLASSES = ("scratch", "dent", "paint_bubble", "contamination")


def textured_background(rng: np.random.Generator, size: int) -> np.ndarray:
    """Brushed metal or painted panel: base tone, directional grain and a lighting gradient."""
    base = rng.uniform(100, 190) + rng.uniform(-12, 12, 3)
    grain = rng.normal(0, 16, (size, size)).astype(np.float32)
    grain = cv2.filter2D(grain, -1, np.ones((1, int(rng.integers(9, 25))), np.float32) / 15)
    if rng.random() < 0.5:
        grain = grain.T
    ramp = np.linspace(-1, 1, size, dtype=np.float32)
    light = rng.uniform(-25, 25) * ramp[None, :] + rng.uniform(-25, 25) * ramp[:, None]
    img = base[None, None, :] + (grain + light)[..., None]
    return img.clip(0, 255).astype(np.uint8)


def _clip_box(x1, y1, x2, y2, size):
    return max(0, int(x1)), max(0, int(y1)), min(size - 1, int(x2)), min(size - 1, int(y2))


def draw_scratch(img, rng):
    size = img.shape[0]
    length = rng.uniform(0.2, 0.45) * size
    angle = rng.uniform(0, np.pi)
    cx, cy = rng.uniform(0.25, 0.75, 2) * size
    n = int(rng.integers(2, 5))
    t = np.linspace(-0.5, 0.5, n)
    bend = rng.normal(0, 0.03 * size, n)
    xs = cx + t * length * np.cos(angle) - bend * np.sin(angle)
    ys = cy + t * length * np.sin(angle) + bend * np.cos(angle)
    pts = np.stack([xs, ys], 1).astype(np.int32)
    shade = int(rng.choice([-1, 1]) * rng.uniform(45, 80))
    color = tuple(int(np.clip(img[int(cy), int(cx)].mean() + shade, 0, 255)) for _ in range(3))
    cv2.polylines(img, [pts], False, color, int(rng.integers(1, 3)), cv2.LINE_AA)
    pad = 3
    return _clip_box(xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad, size)


def draw_dent(img, rng):
    """Shallow dent: a soft blob lit from one side, dark on the other."""
    size = img.shape[0]
    r = rng.uniform(0.04, 0.1) * size
    cx, cy = rng.uniform(r + 4, size - r - 4, 2)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2)))
    shift = r * 0.35
    light = np.exp(-(((xx - cx + shift) ** 2 + (yy - cy + shift) ** 2) / (2 * (r / 2.5) ** 2)))
    shading = rng.uniform(35, 60) * (light - 0.8 * blob)
    out = img.astype(np.float32) + shading[..., None]
    img[:] = out.clip(0, 255).astype(np.uint8)
    return _clip_box(cx - r, cy - r, cx + r, cy + r, size)


def draw_bubbles(img, rng):
    """Cluster of small raised paint bubbles: bright cap, dark rim."""
    size = img.shape[0]
    spread = rng.uniform(0.04, 0.08) * size
    cx, cy = rng.uniform(spread + 8, size - spread - 8, 2)
    boxes = []
    for _ in range(int(rng.integers(3, 9))):
        r = int(rng.integers(2, 6))
        x, y = int(cx + rng.normal(0, spread / 2)), int(cy + rng.normal(0, spread / 2))
        cv2.circle(img, (x, y), r + 1, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r, (225, 225, 225), -1, cv2.LINE_AA)
        boxes.append((x - r - 2, y - r - 2, x + r + 2, y + r + 2))
    b = np.array(boxes)
    return _clip_box(b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max(), size)


def draw_contamination(img, rng):
    """Irregular dark spot with a soft edge and a few specks around it."""
    size = img.shape[0]
    r = rng.uniform(0.03, 0.08) * size
    cx, cy = rng.uniform(r * 1.6 + 4, size - r * 1.6 - 4, 2)
    angles = np.sort(rng.uniform(0, 2 * np.pi, 12))
    radii = r * rng.uniform(0.6, 1.2, 12)
    pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], 1).astype(np.int32)
    mask = np.zeros(img.shape[:2], np.float32)
    cv2.fillPoly(mask, [pts], 1.0)
    for _ in range(int(rng.integers(0, 5))):
        sx, sy = cx + rng.normal(0, r * 0.7), cy + rng.normal(0, r * 0.7)
        cv2.circle(mask, (int(sx), int(sy)), int(rng.integers(1, 3)), 1.0, -1)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    tone = np.array(rng.uniform(15, 60, 3), np.float32)
    out = img.astype(np.float32) * (1 - mask[..., None]) + tone * mask[..., None]
    img[:] = out.clip(0, 255).astype(np.uint8)
    ys, xs = np.nonzero(mask > 0.05)
    return _clip_box(xs.min() - 1, ys.min() - 1, xs.max() + 1, ys.max() + 1, size)


DRAWERS = (draw_scratch, draw_dent, draw_bubbles, draw_contamination)


def generate_sample(rng: np.random.Generator, size: int = 320, max_defects: int = 3):
    """Return (image, labels) with labels as (class_id, x_center, y_center, width, height), normalized."""
    img = textured_background(rng, size)
    labels = []
    # About one image in ten has no defect, so the model also sees clean surfaces.
    count = 0 if rng.random() < 0.1 else int(rng.integers(1, max_defects + 1))
    for _ in range(count):
        class_id = int(rng.integers(len(CLASSES)))
        x1, y1, x2, y2 = DRAWERS[class_id](img, rng)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        labels.append((class_id, (x1 + x2) / 2 / size, (y1 + y2) / 2 / size, (x2 - x1) / size, (y2 - y1) / size))
    return img, labels


def format_label(label) -> str:
    class_id, xc, yc, w, h = label
    return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def write_dataset(out, n_train=400, n_val=100, size=320, seed=0) -> Path:
    """Write images/, labels/ and data.yaml under `out`. Returns the data.yaml path."""
    out = Path(out).resolve()
    rng = np.random.default_rng(seed)
    for split, n in (("train", n_train), ("val", n_val)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, labels = generate_sample(rng, size)
            cv2.imwrite(str(out / "images" / split / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / "labels" / split / f"{i:05d}.txt").write_text("".join(format_label(lb) + "\n" for lb in labels))
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    yaml_path = out / "data.yaml"
    yaml_path.write_text(
        "# Synthetic procedural defects from synthetic_defects.py. Not real line data.\n"
        f"path: {out}\ntrain: images/train\nval: images/val\n\nnc: {len(CLASSES)}\nnames:\n{names}\n"
    )
    return yaml_path


def preview(path, n=8, size=320, seed=1) -> None:
    """Save a grid of samples with their ground-truth boxes drawn."""
    colors = ((0, 0, 255), (0, 165, 255), (0, 220, 255), (255, 0, 0))
    rng = np.random.default_rng(seed)
    tiles = []
    for _ in range(n):
        img, labels = generate_sample(rng, size)
        for class_id, xc, yc, w, h in labels:
            x1, y1 = int((xc - w / 2) * size), int((yc - h / 2) * size)
            x2, y2 = int((xc + w / 2) * size), int((yc + h / 2) * size)
            cv2.rectangle(img, (x1, y1), (x2, y2), colors[class_id], 1)
            cv2.putText(
                img,
                CLASSES[class_id],
                (x1, max(10, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                colors[class_id],
                1,
                cv2.LINE_AA,
            )
        tiles.append(img)
    cols = 4
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, n, cols)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--train", type=int, default=400)
    parser.add_argument("--val", type=int, default=100)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preview", type=Path, help="Also save a labelled sample grid to this path")
    args = parser.parse_args()
    yaml_path = write_dataset(args.out, args.train, args.val, args.size, args.seed)
    print(f"Wrote {args.train} train and {args.val} val images. Config: {yaml_path}")
    if args.preview:
        preview(args.preview, size=args.size)
        print(f"Preview: {args.preview}")


if __name__ == "__main__":
    main()
