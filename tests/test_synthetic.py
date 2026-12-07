import cv2
import numpy as np
import pytest

from synthetic_defects import CLASSES, generate_sample, write_dataset


def test_classes_match_dataset_config():
    text = open("data/defects.yaml").read()
    for i, name in enumerate(CLASSES):
        assert f"{i}: {name}" in text


def test_sample_labels_are_normalized_and_inside_image():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(50):
        img, labels = generate_sample(rng, size=160)
        assert img.shape == (160, 160, 3) and img.dtype == np.uint8
        for class_id, xc, yc, w, h in labels:
            seen.add(class_id)
            assert 0 <= class_id < len(CLASSES)
            assert 0 < w <= 1 and 0 < h <= 1
            assert 0 <= xc - w / 2 and xc + w / 2 <= 1
            assert 0 <= yc - h / 2 and yc + h / 2 <= 1
    assert seen == set(range(len(CLASSES)))


def test_generation_is_deterministic():
    a = generate_sample(np.random.default_rng(7), size=96)
    b = generate_sample(np.random.default_rng(7), size=96)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_write_dataset_yolo_layout(tmp_path):
    yaml_path = write_dataset(tmp_path / "ds", n_train=6, n_val=3, size=96, seed=1)
    text = yaml_path.read_text()
    assert f"path: {tmp_path / 'ds'}" in text and "nc: 4" in text
    for split, n in (("train", 6), ("val", 3)):
        images = sorted((tmp_path / "ds" / "images" / split).glob("*.jpg"))
        labels = sorted((tmp_path / "ds" / "labels" / split).glob("*.txt"))
        assert len(images) == len(labels) == n
        assert [p.stem for p in images] == [p.stem for p in labels]
        assert cv2.imread(str(images[0])).shape == (96, 96, 3)
        for label in labels:
            for line in label.read_text().splitlines():
                parts = line.split()
                assert len(parts) == 5
                assert int(parts[0]) in range(len(CLASSES))
                assert all(0 <= float(v) <= 1 for v in parts[1:])


@pytest.mark.parametrize("size", [64, 320])
def test_sizes(size):
    img, _ = generate_sample(np.random.default_rng(3), size=size)
    assert img.shape[:2] == (size, size)
