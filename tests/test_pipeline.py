import hashlib
import json

import numpy as np
import pytest
from oceansight.common import DATA, REPORTS
from oceansight.data import group_id, yolo_box
from oceansight.inference import preprocess, postprocess
from oceansight.failures import match


def test_group_frames_stay_together():
    assert group_id("vid_000021_frame000001.jpg") == group_id("vid_000021_frame000099.jpg")
    with pytest.raises(ValueError):
        group_id("../escape.jpg")


def test_box_clipping_and_invalid_labels():
    assert yolo_box([-10, 0, 100, 50], 100, 50) == [0.5, 0.5, 1, 1]
    with pytest.raises(ValueError):
        yolo_box([10, 1, 2, 3], 100, 100)
    with pytest.raises(ValueError):
        yolo_box([float("nan"), 1, 2, 3], 100, 100)


def test_letterbox_round_trip_and_nms():
    im = np.zeros((100, 200, 3), np.uint8)
    tensor, transform = preprocess(im, 320)
    assert tensor.shape == (1, 3, 320, 320)
    # Original box [20,10,120,60] -> letterboxed xywh [112,136,160,80].
    output = np.array(
        [[[112, 112], [136, 136], [160, 160], [80, 80], [0.9, 0.8]]], dtype=np.float32
    )
    result = postprocess(output, transform, im.shape)
    assert len(result) == 1
    assert result[0]["box"] == pytest.approx([20, 10, 120, 60])
    assert postprocess(output, transform, im.shape, 0.95) == []


def test_detection_matching_does_not_reuse_ground_truth():
    pred = [{"box": [0, 0, 10, 10], "confidence": 0.9}, {"box": [0, 0, 10, 10], "confidence": 0.8}]
    assert match(pred, [[0, 0, 10, 10]]) == (1, 1, 0)
    assert match([], [[0, 0, 10, 10]]) == (0, 0, 1)


def committed(*parts):
    """A manifest from reports/. These are in the repository, so leakage checks never need the images."""
    return json.loads(REPORTS.joinpath(*parts).read_text())


@pytest.mark.parametrize("path", [("manifest.json",), ("baseline_v1", "manifest.json")])
def test_splits_share_no_file_video_or_content(path):
    rows = committed(*path)
    for field in ["file_name", "group", "sha256"]:
        sets = {s: {r[field] for r in rows if r["split"] == s} for s in ["train", "val", "test"]}
        assert all(sets.values())
        assert not sets["train"] & sets["val"]
        assert not sets["train"] & sets["test"]
        assert not sets["val"] & sets["test"]


def test_prepared_dataset_matches_the_committed_manifest():
    if not (DATA / "manifest.json").exists():
        pytest.skip("Run dataset preparation first")
    assert json.loads((DATA / "manifest.json").read_text()) == committed("manifest.json")


def test_video_is_bounded_and_playable(tmp_path):
    import cv2
    from oceansight.video import process_video

    source = tmp_path / "input.mp4"
    output = tmp_path / "output.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    class Stub:
        def predict(self, image, confidence):
            return [], 1.0

    rows = process_video(source, output, Stub(), max_frames=3)
    assert len(rows) == 3
    cap = cv2.VideoCapture(str(output))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert cap.read()[0]
    cap.release()


def test_original_holdouts_are_unchanged():
    old = committed("baseline_v1", "manifest.json")
    new = committed("manifest.json")
    for split in ("val", "test"):
        assert {(r["file_name"], r["sha256"]) for r in old if r["split"] == split} == {
            (r["file_name"], r["sha256"]) for r in new if r["split"] == split
        }


def test_fresh_audit_is_disjoint_and_locked():
    audit = committed("final_audit_manifest.json")
    used = committed("manifest.json") + committed("baseline_v1", "manifest.json")
    for field in ("group", "sha256"):
        assert not {r[field] for r in audit} & {r[field] for r in used}
    raw = (REPORTS / "final_audit_manifest.json").read_bytes()
    protocol = committed("final_audit_protocol.json")
    assert hashlib.sha256(raw).hexdigest() == protocol["manifest_sha256"]


def test_int8_calibration_used_training_frames_only():
    split = {r["file_name"]: r["split"] for r in committed("manifest.json")}
    calibration = committed("quantization.json")["calibration_files"]
    assert calibration
    assert {split[name] for name in calibration} == {"train"}
