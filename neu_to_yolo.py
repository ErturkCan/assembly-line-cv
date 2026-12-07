"""Convert NEU-DET (Pascal VOC XML boxes) to a YOLO dataset.

NEU-DET is the detection version of the NEU surface defect database: 1,800 grayscale
200x200 hot-rolled steel images in six classes, from Kechen Song's group at Northeastern
University. Get it from the official page (Google Drive or Baidu links, see the README),
unpack it under data/neu-det/, then:

    python neu_to_yolo.py --src data/neu-det --out data/neu-det-yolo
    python train.py --data data/neu-det-yolo/data.yaml --model weights/yolov8n.pt --imgsz 224 --device mps

The archive layout differs between releases, so the converter searches --src recursively
for *.xml annotations and matches each to an image by file stem.
"""

import argparse
import random
import shutil
import xml.etree.ElementTree as ET  # stdlib expat: no external entities, entity-expansion limits
from pathlib import Path

CLASSES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_voc(xml_path) -> tuple[str, int, int, list[tuple[str, float, float, float, float]]]:
    """Return (filename, width, height, [(name, xmin, ymin, xmax, ymax), ...])."""
    root = ET.parse(xml_path).getroot()
    filename = (root.findtext("filename") or Path(xml_path).stem).strip()
    width = int(float(root.findtext("size/width") or 0))
    height = int(float(root.findtext("size/height") or 0))
    boxes = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        boxes.append((name, *(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return filename, width, height, boxes


def to_yolo_line(class_id, xmin, ymin, xmax, ymax, width, height) -> str:
    """One YOLO label line, with the box clipped to the image."""
    xmin, xmax = max(0.0, min(xmin, xmax)), min(float(width), max(xmin, xmax))
    ymin, ymax = max(0.0, min(ymin, ymax)), min(float(height), max(ymin, ymax))
    xc, yc = (xmin + xmax) / 2 / width, (ymin + ymax) / 2 / height
    w, h = (xmax - xmin) / width, (ymax - ymin) / height
    return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def _image_size(path) -> tuple[int, int]:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img.shape[1], img.shape[0]


def convert(src, out, val_fraction=0.2, seed=0) -> dict:
    """Write images/, labels/ and data.yaml under `out`. Returns counts per split."""
    src, out = Path(src), Path(out).resolve()
    images = {p.stem: p for p in src.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES}
    xmls = sorted(src.rglob("*.xml"))
    if not xmls:
        raise FileNotFoundError(f"No .xml annotations under {src}")

    samples, skipped = [], []
    for xml_path in xmls:
        filename, width, height, boxes = parse_voc(xml_path)
        image = images.get(Path(filename).stem) or images.get(xml_path.stem)
        if image is None:
            skipped.append(f"{xml_path.name}: image not found")
            continue
        if not width or not height:
            width, height = _image_size(image)
        lines = []
        for name, *box in boxes:
            if name not in CLASSES:
                raise ValueError(f"{xml_path}: unknown class {name!r}, expected one of {CLASSES}")
            lines.append(to_yolo_line(CLASSES.index(name), *box, width, height))
        samples.append((image, lines))

    # Deterministic split. Sorting first makes it independent of filesystem order.
    samples.sort(key=lambda s: s[0].name)
    random.Random(seed).shuffle(samples)
    n_val = round(len(samples) * val_fraction)
    splits = {"val": samples[:n_val], "train": samples[n_val:]}

    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image, lines in items:
            shutil.copy2(image, out / "images" / split / image.name)
            (out / "labels" / split / f"{image.stem}.txt").write_text("".join(f"{line}\n" for line in lines))

    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        "# NEU-DET converted by neu_to_yolo.py. Public dataset, not company data.\n"
        f"path: {out}\ntrain: images/train\nval: images/val\n\nnc: {len(CLASSES)}\nnames:\n{names}\n"
    )
    return {"train": len(splits["train"]), "val": len(splits["val"]), "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("data/neu-det"))
    parser.add_argument("--out", type=Path, default=Path("data/neu-det-yolo"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = convert(args.src, args.out, args.val_fraction, args.seed)
    print(f"train: {result['train']}, val: {result['val']}, config: {args.out / 'data.yaml'}")
    for line in result["skipped"]:
        print(f"skipped {line}")


if __name__ == "__main__":
    main()
