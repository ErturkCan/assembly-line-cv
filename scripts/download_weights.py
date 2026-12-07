"""Download the pretrained YOLOv8n COCO checkpoint into weights/.

Source: Ultralytics assets release v8.3.0 on GitHub
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
Size: 6,549,796 bytes. License: AGPL-3.0 (Ultralytics).

    python scripts/download_weights.py
"""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
EXPECTED_BYTES = 6_549_796


def download(url: str, dest: Path, expected_bytes: int) -> str:
    """Download to a temp file, check the size, then move into place. Returns the SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(url, timeout=60) as response:
            shutil.copyfileobj(response, tmp)
    size = tmp_path.stat().st_size
    if size != expected_bytes:
        tmp_path.unlink()
        raise RuntimeError(f"Expected {expected_bytes} bytes, got {size}. Not saved.")
    digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
    tmp_path.replace(dest)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("weights/yolov8n.pt"))
    args = parser.parse_args()
    if args.out.exists():
        print(f"{args.out} already exists")
        return
    digest = download(URL, args.out, EXPECTED_BYTES)
    print(f"Saved {args.out} ({EXPECTED_BYTES} bytes, sha256 {digest})")


if __name__ == "__main__":
    main()
