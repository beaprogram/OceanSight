import hashlib
import json

import cv2
import pytest

from oceansight import samples
from oceansight.common import MODELS, REPORTS


def test_every_sample_has_its_credit_and_is_unchanged():
    for sample in samples.load():
        raw = (samples.SAMPLES / sample["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sample["sha256"]
        assert "NOAA" in sample["credit"]
        assert sample["source"].startswith("https://oceanexplorer.noaa.gov/")
        height, width = cv2.imread(str(samples.SAMPLES / sample["file"])).shape[:2]
        assert all(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                   for x1, y1, x2, y2 in sample["debris_boxes"])


def test_outcome_counts_hits_misses_and_false_alarms():
    marked = [[0, 0, 10, 10]]
    assert samples.outcome([{"box": [0, 0, 10, 9]}], marked) == {
        "found": 1, "missed": 0, "false_alarms": 0}
    assert samples.outcome([{"box": [50, 50, 60, 60]}], marked) == {
        "found": 0, "missed": 1, "false_alarms": 1}
    assert samples.outcome([], marked) == {"found": 0, "missed": 1, "false_alarms": 0}


@pytest.mark.parametrize("profile", samples.PROFILES)
def test_released_model_repeats_the_recorded_sample_results(profile):
    path = MODELS / samples.PROFILES[profile]
    if not path.exists():
        pytest.skip("Download the release models to run this")
    from oceansight.inference import Detector

    recorded = json.loads((REPORTS / "sample_results.json").read_text())["results"]
    expected = [r for r in recorded if r["profile"] == profile]
    actual = samples.evaluate({profile: Detector(path)})
    # Scores differ slightly between CPU types, so a box close to the threshold may come or go.
    clear = samples.CONFIDENCE + 0.05
    for a, b in zip(actual, expected, strict=True):
        assert a["file"] == b["file"]
        ours, theirs = ([d for d in row["detections"] if d["confidence"] >= clear] for row in (a, b))
        assert len(ours) == len(theirs)
        for x, y in zip(ours, theirs, strict=True):
            assert x["confidence"] == pytest.approx(y["confidence"], abs=0.05)
            assert samples.iou(x["box"], y["box"]) > 0.9
