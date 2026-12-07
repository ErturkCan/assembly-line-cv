import cv2
import numpy as np
import pytest

from neu_to_yolo import CLASSES, convert, parse_voc, to_yolo_line

VOC = """<annotation>
  <filename>{filename}</filename>
  <size><width>200</width><height>200</height><depth>1</depth></size>
  {objects}
</annotation>"""
OBJ = (
    "<object><name>{name}</name>"
    "<bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
)


def _write_sample(root, stem, objects, with_ext=True):
    (root / "IMAGES").mkdir(parents=True, exist_ok=True)
    (root / "ANNOTATIONS").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "IMAGES" / f"{stem}.jpg"), np.zeros((200, 200), dtype=np.uint8))
    objs = "".join(OBJ.format(name=n, x1=a, y1=b, x2=c, y2=d) for n, a, b, c, d in objects)
    filename = f"{stem}.jpg" if with_ext else stem
    (root / "ANNOTATIONS" / f"{stem}.xml").write_text(VOC.format(filename=filename, objects=objs))


def test_to_yolo_line_normalizes_and_clips():
    assert to_yolo_line(2, 50, 20, 150, 60, 200, 200) == "2 0.500000 0.200000 0.500000 0.200000"
    # Box hanging off the image is clipped to it.
    assert to_yolo_line(0, -10, 0, 100, 250, 200, 200) == "0 0.250000 0.500000 0.500000 1.000000"


def test_parse_voc(tmp_path):
    _write_sample(tmp_path, "crazing_1", [("crazing", 1, 2, 30, 40), ("scratches", 5, 5, 10, 190)])
    filename, w, h, boxes = parse_voc(tmp_path / "ANNOTATIONS" / "crazing_1.xml")
    assert (filename, w, h) == ("crazing_1.jpg", 200, 200)
    assert boxes == [("crazing", 1, 2, 30, 40), ("scratches", 5, 5, 10, 190)]


def test_convert_layout_and_split(tmp_path):
    src = tmp_path / "NEU-DET"
    for i in range(10):
        name = CLASSES[i % len(CLASSES)]
        _write_sample(src, f"{name}_{i}", [(name, 10, 10, 100, 100)], with_ext=i % 2 == 0)
    result = convert(src, tmp_path / "out", val_fraction=0.2, seed=0)
    assert (result["train"], result["val"], result["skipped"]) == (8, 2, [])
    out = tmp_path / "out"
    assert "nc: 6" in (out / "data.yaml").read_text()
    for split, n in (("train", 8), ("val", 2)):
        labels = sorted((out / "labels" / split).glob("*.txt"))
        images = sorted((out / "images" / split).glob("*.jpg"))
        assert len(labels) == len(images) == n
        for label in labels:
            class_id, *coords = label.read_text().split()
            assert 0 <= int(class_id) < len(CLASSES)
            assert [float(c) for c in coords] == pytest.approx([0.275, 0.275, 0.45, 0.45])
    # Same seed, same split.
    again = convert(src, tmp_path / "out2", val_fraction=0.2, seed=0)
    assert again["val"] == 2
    assert sorted(p.name for p in (tmp_path / "out2" / "labels" / "val").glob("*")) == sorted(
        p.name for p in (out / "labels" / "val").glob("*")
    )


def test_unknown_class_is_an_error(tmp_path):
    _write_sample(tmp_path, "x_1", [("rust", 1, 1, 5, 5)])
    with pytest.raises(ValueError, match="unknown class"):
        convert(tmp_path, tmp_path / "out")


def test_missing_image_is_skipped_and_reported(tmp_path):
    _write_sample(tmp_path, "patches_1", [("patches", 1, 1, 5, 5)])
    _write_sample(tmp_path, "patches_2", [("patches", 1, 1, 5, 5)])
    (tmp_path / "IMAGES" / "patches_1.jpg").unlink()
    result = convert(tmp_path, tmp_path / "out", val_fraction=0.0)
    assert result["train"] == 1
    assert result["skipped"] == ["patches_1.xml: image not found"]
