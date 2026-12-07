# OceanSight Edge

OceanSight Edge detects candidate marine debris in underwater images and short videos, with versioned evaluation and CPU model exports.

The project includes two trained detectors, video-disjoint data preparation, pretrained image-embedding analysis, a diagnosed and corrected quantization experiment, a Streamlit review app, a FastAPI prediction service, and a tested Linux inference container. Read [the measured results](docs/RESULTS.md) before quoting any performance claim.

## System architecture

```mermaid
flowchart LR
  Source[Pinned images and annotation tables] --> Split[Video-disjoint split and box checks]
  Split --> Train[Training set]
  Split --> Val[Validation set]
  Split --> Test[Reference test set]
  Train --> Detectors[YOLO11n and YOLOv8n]
  Detectors --> Val
  Val --> Selected[Selected checkpoint]
  Train --> Features[HSV quality features and ResNet18 embeddings]
  Features --> Review[PCA, KMeans, Isolation Forest review queue]
  Selected --> FP32[FP32 ONNX]
  Train --> Calibration[128 distinct-video calibration images]
  FP32 --> INT8[Conv-only INT8 with floating-point output]
  Calibration --> INT8
  INT8 --> Gate[Validation quality gate]
  FP32 --> Test
  Gate --> Test
  FP32 --> App[Streamlit and FastAPI]
  Gate --> App
  Test --> Evidence[AP, failures and video-bootstrap intervals]
```

## Quick start for reviewers

Requires Python 3.13. Clone this repository, install the demo dependencies, and download the evaluated ONNX models from [release v1.0.0](https://github.com/beaprogram/OceanSight/releases/tag/v1.0.0):

```sh
git clone https://github.com/beaprogram/OceanSight.git
cd OceanSight
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
mkdir -p models
curl -fL https://github.com/beaprogram/OceanSight/releases/download/v1.0.0/best.onnx -o models/best.onnx
curl -fL https://github.com/beaprogram/OceanSight/releases/download/v1.0.0/best_int8.onnx -o models/best_int8.onnx
streamlit run app.py --server.address 127.0.0.1
```

Upload an underwater image or short video. Dataset images are not included. The reference-image picker becomes available after data preparation. No training or PyTorch installation is needed for this demo. The release also contains a portable source/model ZIP and SHA-256 checksums. Models are derived from Ultralytics checkpoints and supplied under AGPL-3.0. Source dataset rights remain separate.

## Live demo

The [Streamlit deployment](https://oceansight-edge.streamlit.app/) runs both evaluated ONNX profiles on CPU and may require sign-in. Use the local commands or the [recorded portfolio demo](https://beaprogram.github.io/#project-oceansight-edge) for review.

## Try it on the original Mac

```sh
cd /Volumes/PortableSSD/Projects/OceanSight-Edge
./start-demo.command
```

Open [the review app](http://127.0.0.1:8501). Choose a reference-holdout image or upload a JPEG, PNG, MP4 or MOV. Image results include boxes, confidence, pipeline latency, annotated images and JSON. Video results include an annotated MP4 and per-frame count CSV. Video counts are not unique tracked objects. The browser demo processes at most 150 frames and keeps uploaded video results in session memory so both downloads remain available.

## Run the prediction API

```sh
source .venv/bin/activate
uvicorn oceansight.api:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/ready
curl -F 'file=@your-underwater-image.jpg' 'http://127.0.0.1:8000/predict?confidence=0.25'
```

Interactive API documentation is at `/docs`. `/health` reports process health. `/ready` loads and validates model availability. `/predict` returns bounding boxes, image dimensions, runtime and a model SHA-256 fingerprint. Invalid images and thresholds are rejected. Image input is bounded to 10 MB, 20 megapixels and 6000 pixels per side. The local service has no authentication and is intended to stay on localhost.

## Run without the training framework

The inference container uses ONNX Runtime, OpenCV and FastAPI. It does not install PyTorch or Ultralytics. The model is supplied separately so the source repository does not silently distribute pretrained weights.

```sh
docker build -t oceansight-edge:local .
docker create --name oceansight-api -p 127.0.0.1:8000:8000 \
  -e OCEANSIGHT_MODEL=/tmp/model.onnx oceansight-edge:local
docker cp models/best.onnx oceansight-api:/tmp/model.onnx
docker start oceansight-api
curl http://127.0.0.1:8000/ready
# Stop it when finished:
docker stop oceansight-api
```

Copying the model also works when the external SSD is not shared with the Docker VM. An existing container name must be reused with `docker start` or replaced with a new name. The container runs as a non-root user. See [deployment and verification](docs/DEPLOYMENT.md).

## Reproduce the experiment

The tested training machine is an Apple M4 MacBook Air with 16 GB memory and Python 3.13. The environment is isolated in `.venv`. The pinned mirror requires no account or API key. Downloads and initial pretrained weights require network access.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m oceansight.data --limit 2400 --frames-per-video 20 \
  --preserve-holdouts reports/baseline_v1/manifest.json
python -m oceansight.audit
python -m oceansight.embeddings
python -m oceansight.train --epochs 30 --imgsz 416 --device mps --tag v2
python -m oceansight.model_compare
python -m oceansight.edge
python -m oceansight.failures
python -m oceansight.statistics
python -m oceansight.report
python -m oceansight.plots
python -m pytest -q
ruff check oceansight app.py tests
```

Use `--device cpu` where MPS is unavailable. The direct dependency list is in `requirements.txt`. The full Mac environment is pinned in `requirements-lock.txt`. `requirements-inference.txt` is the lean container environment. Training uses fresh suffixed run directories and then promotes the validation winner. Keep the reports before starting a new experiment. This repository preserves the initial short experiment under `reports/baseline_v1/`.

Run batch inference without opening the app:

```sh
python -m oceansight.cli your-image.jpg --output local-result
python -m oceansight.cli your-clip.mp4 --max-frames 300 --output clip-result
```

Choose a new output directory for each CLI run. It refuses to overwrite an existing directory.

## Evaluation results

The matched-input reference test reports **0.2742** mAP50-95 for ONNX FP32 and **0.2677** for ONNX INT8. The exported files are **12.14** MB and **3.35** MB, respectively. The FP32 deployment was also evaluated on **87 images from 9 previously unused videos**. See the [results and limits](docs/RESULTS.md) for the separate datasets and model-selection protocol.

## Data protocol

[TrashCan](https://irvlab.cs.umn.edu/resources/trashcan) originates from JAMSTEC J-EDI underwater footage. The original archive returned HTTP 403 during this build, so preparation uses [a public CSV/image mirror](https://huggingface.co/datasets/anyaeross/trashcan1), pinned at `52a49e9cb66002def6777e99d47e04301988f211`.

All `trash_*` labels map to one `marine_debris` class. Animal, plant and ROV objects are background for this task. The project detects debris. It does not predict its material.

The pipeline assigns whole source-video IDs to train/validation/test with seed 42 and samples temporally spread frames. The expanded run has **1,680 training images from 213 videos**, **108 validation images from 44 videos**, and **108 test images from 45 videos**. Validation and test image identities are preserved from the first experiment. Neither is added to training. Exact duplicate hashes and video overlap are checked. Normalized boxes are generated from validated, clipped coordinates.

The test set is a **reused reference holdout**: its first-version results and failure images were inspected before this expansion. Model selection and quantization gating use validation, but we do not describe this small reused set as a fresh, unbiased final benchmark. Different videos could share a location or expedition. The mirror conversion has not been checked against the original archive, and its annotation-derived inventory may omit fully unannotated negative frames. This is not the official TrashCan evaluation protocol.

An additional **87-image / 9-video audit** was reserved from source groups absent from both experiments. It is evaluated only after model/export selection. It is a small supplementary check, not a replacement for the reference set or a location-disjoint benchmark.

Restore its frozen image set with `python -m oceansight.final_audit prepare`. The first evaluation uses `python -m oceansight.final_audit evaluate`. A deliberate repeat requires `--recheck` and writes a separate report so the original audit is not silently overwritten.

## Design decisions

**Evaluation before claims.** Both compact detectors receive the same epoch budget, image size, data and seed. Validation mAP50–95 chooses the checkpoint/model. They are related YOLO architectures, so this is not a comparison against RT-DETR or Faster R-CNN. AP is not classification accuracy.

**Unsupervised review, not automatic deletion.** One analysis uses interpretable image-quality features. Another extracts frozen 512-dimensional ResNet18 features and applies StandardScaler, PCA, KMeans and Isolation Forest. All fitting uses training data. Clusters have no asserted material labels. Outliers remain in training. A video-diverse contact sheet helps prioritize manual review.

**Quantization debugging.** The initial broad INT8 graph quantized a combined coordinate/confidence output at a scale of about 2.04. All confidence values in ten checked validation images became zero. The corrected experiment quantizes convolution layers while keeping the final box/confidence computations floating point. INT8 must retain validation mAP50–95 within 0.02 absolute of FP32 to pass its quality gate. See the actual gate result rather than assuming success.

**Fair timing.** CPU comparison uses the same square tensors, batch one and four threads, with warmups and rotating backend order. Forward-only latency excludes decode, resizing and NMS. The app/API separately report preprocessing + inference + postprocessing time. Container verification demonstrates portability, not a new speed benchmark. No physical Jetson/Pi or power measurements have been performed.

**Evidence includes failures and uncertainty.** Fixed-threshold predictions are matched one-to-one to labels. Failure contact sheets show the largest error counts. Whole-video bootstrap intervals quantify uncertainty in the fixed model's precision and recall. They do not replace multi-seed training or location-disjoint evaluation.

![Training comparison](reports/training_comparison.png)

![Deployment tradeoffs](reports/deployment_tradeoff.png)

## Scope and limits

This is a complete local portfolio implementation, not a deployed robot or a claim of broad ocean reliability. Small, partially hidden and low-contrast debris remain challenging. Confidence is not calibrated. There is no tracking, material classifier, depth estimate or navigation/control. Follow-up research should use original annotations, more locations, multiple seeds, a genuinely different detector family, and a new final holdout.

This independent project has no affiliation with DeepSense. See the [model and data card](docs/DATA_AND_MODEL_CARD.md), [workflow walkthrough](docs/WALKTHROUGH.md), and [deployment guide](docs/DEPLOYMENT.md).

## Stack

Python, PyTorch, Ultralytics YOLO, ONNX Runtime, Streamlit, FastAPI, Docker.

## Evidence map

| Artifact | Purpose |
|---|---|
| `reports/dataset.json`, `reports/manifest.json` | Provenance, source labels, hashes and split membership |
| `reports/comparison.json`, `reports/selection.json` | Validation comparison and model selection |
| `reports/test_metrics.json` | Matched-input PyTorch/ONNX/INT8 AP |
| `reports/architecture_benchmark.json` | Equal-input CPU timing and parameter counts for both detectors |
| `reports/benchmark.json` | CPU methodology, latency and numerical parity |
| `reports/quantization_diagnosis.json` | Measured original failure mechanism |
| `reports/quantization_gate.json` | Validation acceptance of the revised INT8 experiment |
| `reports/embeddings.json`, `reports/embedding_review.csv` | Deep-feature review protocol and ranking |
| `reports/failure_cases.json`, `reports/uncertainty.json` | Error counts and video-bootstrap intervals |
| `reports/training/`, `runs/`, `logs/` | Curves, configurations and execution evidence |

## Attribution

TrashCan: Jungseok Hong, Michael Fulton and Junaed Sattar, [*TrashCan: A Semantically-Segmented Dataset towards Visual Detection of Marine Debris*](https://arxiv.org/abs/2007.08097). Images originate from JAMSTEC. Dataset images and pretrained weights have separate rights and are not relicensed by this repository. Local image contact sheets are excluded from Git.

Project source is AGPL-3.0. See LICENSE and [Ultralytics licensing](https://www.ultralytics.com/license). Verify original dataset/weight terms before public redistribution or commercial deployment. Technical references: [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html), [ResNet18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), and [Ultralytics training](https://docs.ultralytics.com/modes/train/).