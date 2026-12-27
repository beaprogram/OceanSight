"""Run: streamlit run app.py --server.address 127.0.0.1"""

import json
import os
import io
from PIL import Image
import hashlib
import tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from oceansight.common import MODELS, REPORTS, DATA
from oceansight import samples
from oceansight.inference import Detector, annotate
from oceansight.video import process_video

st.set_page_config(page_title="OceanSight Edge", page_icon="🌊", layout="wide")
st.markdown(
    '<style>.stApp{background:#071c27}h1,h2,h3{color:#b7f4e0}div[data-testid="stMetric"]{background:#123440;padding:18px;border-radius:12px}</style>',
    unsafe_allow_html=True,
)
PUBLIC_DEMO = os.environ.get("OCEANSIGHT_PUBLIC_DEMO") == "1"
MAX_FRAMES = 60 if PUBLIC_DEMO else 150
IMAGE_MB = 10
VIDEO_MB = 20 if PUBLIC_DEMO else 50
if PUBLIC_DEMO:

    @st.cache_resource
    def prepare_public_demo():
        from oceansight.public_demo import prepare

        prepare()
        return True

    try:
        with st.spinner("Loading the verified models…"):
            prepare_public_demo()
    except Exception:
        st.error("The demo could not download its verified artifacts. Please reload in a moment.")
        st.stop()

st.caption("OCEANSIGHT EDGE  /  APPLIED MARINE VISION")
st.title("Find debris. Understand the evidence.")
st.write(
    "Marine-debris detection with video-disjoint evaluation and transparent deployment measurements."
)
st.caption("Marine debris review • one detection class • human review required")
if PUBLIC_DEMO:
    st.caption(
        f"Uploads are processed on this hosted server, not your device. The app does not intentionally persist uploads; results remain in session memory. Image limit: {IMAGE_MB} MB. Video limit: {VIDEO_MB} MB / {MAX_FRAMES} frames."
    )
status_path = REPORTS / "experiment_status.json"
experiment_status = (
    json.loads(status_path.read_text()) if status_path.exists() else {"state": "complete"}
)
if experiment_status["state"] != "complete":
    st.info(experiment_status["message"])

demo, evidence, quality, about = st.tabs(
    ["Inspect footage", "Measured results", "Data quality", "How it works"]
)


@st.cache_resource
def load_detector(path, mtime):
    return Detector(path)


def read_report(name):
    p = REPORTS / name
    if experiment_status["state"] != "complete" and name in {
        "comparison.json",
        "test_metrics.json",
        "benchmark.json",
        "selection.json",
    }:
        p = REPORTS / "baseline_v1" / name
    return json.loads(p.read_text()) if p.exists() else None


with demo:
    path = MODELS / "best.onnx"
    deployment = read_report("deployment.json") or {}
    if deployment.get("int8_quality_gate_passed") and (MODELS / "best_int8.onnx").exists():
        runtime = st.radio(
            "Model profile", ["FP32 · accuracy first", "INT8 · smaller file"], horizontal=True
        )
        if runtime.startswith("INT8"):
            path = MODELS / "best_int8.onnx"
            st.caption(
                "This compressed model passed the validation quality gate. Compare its measured accuracy and speed under Measured results."
            )
    if not path.exists():
        st.info(
            "Model preparation is not complete. Run the training and edge export scripts first."
        )
    else:
        detector = load_detector(str(path), path.stat().st_mtime)
        confidence = st.slider(
            "Confidence threshold",
            0.05,
            0.95,
            0.25,
            0.05,
            help="Lower thresholds find more candidates but usually produce more false alarms. Confidence is not a calibrated probability.",
        )
        upload = st.file_uploader(
            f"Upload your own underwater image (up to {IMAGE_MB} MB) or short video (up to {VIDEO_MB} MB)",
            type=["jpg", "jpeg", "png", "mp4", "mov"],
            max_upload_size=VIDEO_MB,
        )
        manifest = read_report("manifest.json") or []
        # The public demo shows no dataset images: their redistribution terms are unverified.
        names = (
            []
            if PUBLIC_DEMO
            else [
                r["file_name"]
                for r in manifest
                if r["split"] == "test" and (DATA / "images" / "test" / r["file_name"]).exists()
            ]
        )
        noaa = {s["title"]: s for s in samples.load()}
        sample = st.selectbox(
            "Or try a sample photo",
            [*noaa, *names],
            help="NOAA photos are public domain and come from outside the training data.",
        )
        if upload and upload.size > VIDEO_MB * 1024 * 1024:
            st.error(
                f"This file is too large. Images can be up to {IMAGE_MB} MB and videos up to {VIDEO_MB} MB."
            )
        elif upload and upload.name.lower().endswith((".mp4", ".mov")):
            st.info(
                f"Processes at most {MAX_FRAMES} frames. Counts are detections per frame, not unique tracked objects."
            )
            video_key = (
                hashlib.sha256(upload.getvalue()).hexdigest()
                + str(confidence)
                + str(path)
                + str(path.stat().st_mtime_ns)
            )
            if st.session_state.get("video_key") != video_key:
                st.session_state.pop("video_result", None)
                st.session_state["video_key"] = video_key
            if st.button("Analyze video", type="primary"):
                with tempfile.TemporaryDirectory() as temp:
                    source = Path(temp) / "clip.mp4"
                    source.write_bytes(upload.getvalue())
                    output = Path(temp) / "annotated.mp4"
                    preview = st.empty()
                    progress = st.progress(0)

                    def update(i, frame):
                        if i % 5 == 0:
                            preview.image(frame, channels="BGR")
                        progress.progress((i + 1) / MAX_FRAMES)

                    try:
                        rows = process_video(
                            source,
                            output,
                            detector,
                            confidence,
                            max_frames=MAX_FRAMES,
                            callback=update,
                        )
                        st.session_state["video_result"] = {
                            "rows": rows,
                            "video": output.read_bytes(),
                        }
                    except ValueError:
                        st.error("This file is not a readable MP4 or MOV video.")
                    except RuntimeError:
                        st.error(
                            "The server could not create the annotated video. Please try another clip."
                        )
                    finally:
                        progress.empty()
            if "video_result" in st.session_state:
                result = st.session_state["video_result"]
                st.line_chart(pd.DataFrame(result["rows"]).set_index("frame")["detections"])
                st.download_button(
                    "Download per-frame results",
                    pd.DataFrame(result["rows"]).to_csv(index=False),
                    "oceansight-video.csv",
                    "text/csv",
                )
                st.download_button(
                    "Download annotated clip", result["video"], "oceansight-video.mp4", "video/mp4"
                )
        else:
            raw = (
                upload.getvalue()
                if upload
                else (samples.SAMPLES / noaa[sample]["file"]).read_bytes()
                if sample in noaa
                else (DATA / "images" / "test" / sample).read_bytes()
            )
            if raw:
                try:
                    if len(raw) > IMAGE_MB * 1024 * 1024:
                        raise ValueError(
                            f"This image is too large. Images can be up to {IMAGE_MB} MB."
                        )
                    with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as check:
                        if max(check.size) > 6000 or check.width * check.height > 20_000_000:
                            raise ValueError(
                                "This image is too large. Use at most 6000 pixels per side and 20 megapixels."
                            )
                        check.verify()
                    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if im is None:
                        raise OSError("OpenCV could not decode the image")
                except ValueError as exc:
                    st.error(str(exc))
                    im = None
                except (OSError, SyntaxError, Image.DecompressionBombError):
                    st.error("This file is not a readable JPEG or PNG image.")
                    im = None
                if im is not None:
                    detections, ms = detector.predict(im, confidence)
                    a, b, c = st.columns(3)
                    a.metric("Debris candidates", len(detections))
                    b.metric("Pipeline latency", f"{ms:.1f} ms")
                    c.metric("Runtime", "ONNX · CPU")
                    st.image(
                        annotate(im, detections),
                        channels="BGR",
                        caption="Candidate detections need human review."
                        + (
                            ""
                            if upload
                            else f" {noaa[sample]['caption']}. {noaa[sample]['credit']}"
                            if sample in noaa
                            else " Reference imagery: JAMSTEC / TrashCan; shown for model evaluation."
                        ),
                    )
                    if not upload and sample in noaa:
                        result = samples.outcome(detections, noaa[sample]["debris_boxes"])
                        if result["found"] and not result["false_alarms"]:
                            st.success("Correct: the box is on the debris.")
                        else:
                            problems = []
                            if result["missed"]:
                                problems.append("it misses the debris")
                            if result["false_alarms"]:
                                problems.append("it marks something that is not the main debris")
                            st.warning(
                                f"The model gets this one wrong at a threshold of {confidence:.2f}: "
                                + " and ".join(problems)
                                + ". These photos come from other cameras and places than the training data."
                            )
                    with st.expander("What does the confidence score mean?"):
                        st.markdown(
                            "It is the model's own score from 0 to 1 for a box, used to rank boxes. "
                            "It is **not** the chance that the box is right. On the reference test, at a "
                            "threshold of 0.25, 49 of 85 boxes were correct and 45 of 94 marked objects were "
                            "missed. Raise the threshold for fewer false alarms, or lower it to miss less."
                        )
                    st.download_button(
                        "Download detections",
                        json.dumps(detections, indent=2),
                        "detections.json",
                        "application/json",
                    )
                    ok, encoded = cv2.imencode(".jpg", annotate(im, detections))
                    if ok:
                        st.download_button(
                            "Download annotated image",
                            encoded.tobytes(),
                            "oceansight.jpg",
                            "image/jpeg",
                        )
with evidence:
    st.subheader("Recorded experiment results · Apple M4")
    comparison = read_report("comparison.json")
    if comparison:
        st.caption(
            "Model selection uses validation mAP50–95. These are equal-budget compact YOLO models, not an exhaustive architecture comparison."
        )
        st.dataframe(
            [
                {
                    "Model": r["model"],
                    "Epochs": r["epochs"],
                    "Validation mAP50": round(r["validation"]["metrics/mAP50(B)"], 4),
                    "Validation mAP50–95": round(r["validation"]["metrics/mAP50-95(B)"], 4),
                }
                for r in comparison
            ],
            hide_index=True,
        )
    else:
        st.info("Training comparison has not completed.")
    metrics = read_report("test_metrics.json")
    benchmark = read_report("benchmark.json")
    if metrics:
        st.subheader("Reference-test evaluation")
        st.dataframe(
            [
                {
                    "Runtime": r["backend"],
                    "mAP50": round(r["test"]["metrics/mAP50(B)"], 4),
                    "mAP50–95": round(r["test"]["metrics/mAP50-95(B)"], 4),
                    "File MB": round(r["size_mb"], 2),
                }
                for r in metrics
            ],
            hide_index=True,
        )
        if any(r["backend"] == "onnx_int8" and r["test"]["metrics/mAP50(B)"] == 0 for r in metrics):
            st.warning(
                "The initial INT8 experiment produced zero test AP. It is retained as a failed optimization experiment; the demo uses FP32 ONNX."
            )
    fresh = read_report("final_audit_results.json")
    if (
        fresh
        and experiment_status["state"] == "complete"
        and any(
            r["backend"] == "onnx_fp32" and r["sha256"] == fresh["model_sha256"]
            for r in metrics or []
        )
    ):
        st.subheader("Additional fresh audit")
        st.write(
            f"{fresh['images']} images from {fresh['videos']} previously unused videos, evaluated after model selection."
        )
        st.dataframe(
            [
                {
                    "mAP50": round(fresh["metrics"]["metrics/mAP50(B)"], 4),
                    "mAP50–95": round(fresh["metrics"]["metrics/mAP50-95(B)"], 4),
                }
            ],
            hide_index=True,
        )
        st.caption(
            "A small remaining-video sample; not evidence of broad geographic generalization."
        )
    if benchmark:
        st.subheader("Warm CPU forward-pass latency")
        st.dataframe(
            [
                {
                    "Runtime": r["backend"],
                    "Median ms": round(r["median_ms"], 2),
                    "P95 ms": round(r["p95_ms"], 2),
                    "Measurements": r["samples"],
                }
                for r in benchmark["results"]
            ],
            hide_index=True,
        )
        st.caption(benchmark["scope"])
    if (REPORTS / "failure_contact_sheet.jpg").exists():
        st.image(
            str(REPORTS / "failure_contact_sheet.jpg"),
            caption="Failure review: green predictions, blue ground truth.",
        )
with quality:
    st.subheader("Which training images deserve another look?")
    st.write(
        "Two views help prioritize review: interpretable color/quality features and frozen ResNet18 visual embeddings. PCA, clustering and Isolation Forest use training images only. An outlier is a review candidate, not proof of a bad label."
    )
    for name in [
        "embedding_clusters.png",
        "embedding_contact_sheet.jpg",
        "quality_clusters.png",
        "outlier_contact_sheet.jpg",
    ]:
        if (REPORTS / name).exists():
            st.image(str(REPORTS / name))
    if (REPORTS / "quality.csv").exists():
        st.dataframe(pd.read_csv(REPORTS / "quality.csv").head(30), hide_index=True)
    if (REPORTS / "embedding_review.csv").exists():
        st.download_button(
            "Download embedding review queue",
            (REPORTS / "embedding_review.csv").read_bytes(),
            "embedding-review.csv",
            "text/csv",
        )
with about:
    st.markdown("""**Pipeline:** pinned TrashCan mirror → source-video split → annotation checks → two detector experiments → held-out evaluation → ONNX + INT8 experiment → local review app.

**Scope:** all `trash_*` annotations become one marine-debris class. No material classification, object tracking, depth estimation, or robot control.

**Limits:** small third-party dataset subset, possible location overlap across videos, short training, and no physical edge-device test. Performance on a Mac does not establish performance on a Jetson or Raspberry Pi.

**Data:** [TrashCan / University of Minnesota](https://irvlab.cs.umn.edu/resources/trashcan), based on JAMSTEC imagery. This app is an independent portfolio prototype, not a DeepSense product.""")
