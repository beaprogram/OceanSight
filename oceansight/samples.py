"""Public-domain sample photos for the demo, and what both model profiles find in them.

python -m oceansight.samples    # runs FP32 and INT8, writes reports/sample_results.json
"""

import json

import cv2

from .common import MODELS, REPORTS, ROOT, save_json

SAMPLES = ROOT / "samples"
PROFILES = {"onnx_fp32": "best.onnx", "onnx_int8": "best_int8.onnx"}
CONFIDENCE = 0.25
MATCH_IOU = 0.5


def load():
    return json.loads((SAMPLES / "samples.json").read_text())["images"]


def iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    overlap = max(0, width) * max(0, height)
    area = sum((x[2] - x[0]) * (x[3] - x[1]) for x in (a, b))
    return overlap / (area - overlap)


def outcome(detections, debris_boxes):
    """How many marked objects were found, and how many boxes match none of them."""
    hits = [any(iou(d["box"], box) >= MATCH_IOU for box in debris_boxes) for d in detections]
    found = sum(any(iou(d["box"], box) >= MATCH_IOU for d in detections) for box in debris_boxes)
    return {"found": found, "missed": len(debris_boxes) - found, "false_alarms": hits.count(False)}


def evaluate(detectors, confidence=CONFIDENCE):
    rows = []
    for sample in load():
        image = cv2.imread(str(SAMPLES / sample["file"]))
        for profile, detector in detectors.items():
            detections, _ = detector.predict(image, confidence)
            rows.append(
                {
                    "file": sample["file"],
                    "profile": profile,
                    **outcome(detections, sample["debris_boxes"]),
                    "detections": [
                        {"confidence": round(d["confidence"], 3), "box": [round(v) for v in d["box"]]}
                        for d in detections
                    ],
                }
            )
    return rows


def main():
    from .inference import Detector

    rows = evaluate({name: Detector(MODELS / file) for name, file in PROFILES.items()})
    save_json(
        REPORTS / "sample_results.json",
        {
            "confidence": CONFIDENCE,
            "match_iou": MATCH_IOU,
            "note": "Four photos from outside the training source. An illustration, not a benchmark.",
            "results": rows,
        },
    )
    for r in rows:
        print(f"{r['file']:<26}{r['profile']:<11}found {r['found']}  missed {r['missed']}  "
              f"false alarms {r['false_alarms']}  {[d['confidence'] for d in r['detections']]}")


if __name__ == "__main__":
    main()
