import cv2
import pytest

from benchmark import hardware_info, make_synthetic_video, summarize


def test_summarize_percentiles_and_fps():
    stats = summarize([0.010] * 90 + [0.050] * 10, wall_s=2.0)
    assert stats["frames"] == 100
    assert stats["p50_ms"] == 10.0
    assert stats["p95_ms"] == 50.0
    assert stats["mean_ms"] == 14.0
    assert stats["fps"] == pytest.approx(100 / 1.4, abs=0.1)
    assert stats["loop_fps"] == 50.0


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        summarize([])


def test_synthetic_video_has_expected_frames(tmp_path):
    path = make_synthetic_video(tmp_path / "v.mp4", frames=12, width=160, height=120)
    cap = cv2.VideoCapture(str(path))
    count, shape = 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        count, shape = count + 1, frame.shape
    cap.release()
    assert count == 12
    assert shape == (120, 160, 3)


def test_hardware_info_fields():
    info = hardware_info()
    assert set(info) == {"cpu", "os", "python"}
    assert info["cpu"]
