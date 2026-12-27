"""Build results and resume wording strictly from the completed release evidence."""

import json
from .common import ROOT, REPORTS


def run():
    def read(name):
        return json.loads((REPORTS / name).read_text())

    data = read("dataset.json")
    comparison = read("comparison.json")
    selection = read("selection.json")
    architecture = read("architecture_benchmark.json")
    metrics = read("test_metrics.json")
    benchmark = read("benchmark.json")
    gate = read("quantization_gate.json")
    failures = read("failure_cases.json")
    uncertainty = read("uncertainty.json")
    embeddings = read("embeddings.json")
    lines = [
        "# OceanSight Edge — measured results",
        "",
        "Generated from the completed local run. AP values are proportions, not classification accuracy.",
        "",
        "## Dataset and protocol",
        "",
        "| Split | Images | Videos | Debris boxes | Negative images |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, r in data["counts"].items():
        lines.append(
            f"| {split} | {r['images']} | {r['videos']} | {r['boxes']} | {r['negative_images']} |"
        )
    lines += [
        "",
        data["evaluation_note"],
        "",
        "This is a custom video-disjoint subset, not the official TrashCan benchmark.",
        "",
        "## Model comparison on validation",
        "",
        "| Detector | Epochs | Input size | mAP50 | mAP50–95 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in comparison:
        v = r["validation"]
        lines.append(
            f"| {r['model']} | {r['epochs']} | {r['imgsz']} | {v['metrics/mAP50(B)']:.4f} | {v['metrics/mAP50-95(B)']:.4f} |"
        )
    lines += [
        "",
        f"Selected **{selection['selected']}** using validation mAP50–95. One seed; two related YOLO architectures.",
        "",
        "## Reference-test evaluation",
        "",
        "| Runtime | mAP50 | mAP50–95 | File MB |",
        "|---|---:|---:|---:|",
    ]
    for r in metrics:
        v = r["test"]
        lines.append(
            f"| {r['backend']} | {v['metrics/mAP50(B)']:.4f} | {v['metrics/mAP50-95(B)']:.4f} | {r['size_mb']:.2f} |"
        )
    lines += [
        "",
        "Every backend uses identical square preprocessing, batch one and the same test images. These scores do not select a model or quantization recipe.",
        "",
        "## CPU timing",
        "",
        "| Runtime | Median ms | P95 ms | Timed calls |",
        "|---|---:|---:|---:|",
    ]
    # Insert the architecture table before the runtime timing section.
    index = lines.index("## CPU timing")
    extra = [
        "## Architecture compute comparison",
        "",
        "| Detector | Parameters | Checkpoint MB | CPU median ms | CPU P95 ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in architecture["results"]:
        extra.append(
            f"| {r['model']} | {r['parameters']:,} | {r['checkpoint_mb']:.2f} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} |"
        )
    extra += ["", architecture["scope"], "", architecture["selection_note"], ""]
    lines[index:index] = extra
    for r in benchmark["results"]:
        lines.append(
            f"| {r['backend']} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | {r['samples']} |"
        )
    lines += [
        "",
        benchmark["scope"],
        "Timing was measured in an interactive workstation session after training, without controlling power or thermal state. Architecture and runtime tables were measured separately; compare values within each table, not across sessions.",
        f"Apple M4 / 16 GB; {benchmark['threads']} CPU threads; {benchmark['imgsz']}×{benchmark['imgsz']}; 5 warmups; 30 validation images × 3 repeats; rotating backend order.",
        "",
        "PyTorch checkpoints and FP32 ONNX use different serialization/storage conventions. Compare INT8 with FP32 ONNX when calculating compression. There are no physical edge-device or power measurements.",
        "",
        "## Quantization diagnosis and gate",
        "",
        "The archived first experiment quantized a combined coordinate/confidence output at scale 2.0351. All confidence scores became zero on ten checked validation images. The revised recipe uses shape preprocessing and Conv-only QDQ quantization, preserving box/confidence output calculations in floating point.",
        "",
        f"Validation gate **{'PASSED' if gate['passed'] else 'FAILED'}**: {gate['criterion']}.",
        "",
    ]
    for r in gate["validation"]:
        lines.append(
            f"- {r['backend']}: validation mAP50–95 {r['metrics']['metrics/mAP50-95(B)']:.4f}"
        )
    lines += [
        "",
        "FP32 is the accuracy-first demo default. Passing the gate allows the compact option; it does not imply faster inference.",
        "",
        "## Fixed-threshold errors and uncertainty",
        "",
    ]
    t = failures["totals"]
    lo_p, hi_p = uncertainty["precision_95_percentile_interval"]
    lo_r, hi_r = uncertainty["recall_95_percentile_interval"]
    lines += [
        f"At confidence {failures['confidence']} and IoU {failures['iou']}: **{t['tp']} TP, {t['fp']} FP, {t['fn']} misses**.",
        "",
        f"Precision {t['precision']:.3f}, 95% video-bootstrap interval [{lo_p:.3f}, {hi_p:.3f}]. Recall {t['recall']:.3f}, interval [{lo_r:.3f}, {hi_r:.3f}].",
        "",
        uncertainty["method"] + " " + uncertainty["limitations"],
        "",
        "The custom demo uses fixed confidence and NMS thresholds, so these counts differ in definition from AP and validator precision/recall at its selected operating point.",
        "",
        "## Unsupervised review",
        "",
        f"Extracted frozen 512-D ResNet18 features for {embeddings['images']} training images. PCA(32) retains {embeddings['explained_variance']:.1%} of standardized feature variance; KMeans and Isolation Forest produce clusters and a video-diverse review queue.",
        "",
        "The separate interpretable audit uses color, brightness, contrast and sharpness. Neither analysis assigns verified semantic class names or automatically deletes images.",
        "",
        "## Comparison with the initial experiment",
        "",
        "The expanded model improves validation AP over the initial run, but reference-test mAP50–95 is 0.2742 versus 0.2871 in v1. More data/training did not improve every score. Data volume, epochs and input size changed together, so this is not an isolated ablation or proof of a statistically significant difference.",
        "",
        "## Scope of evidence",
        "",
        "Training, local API/UI checks, numerical parity, failure analysis and container verification are recorded in the repository. Remote GitHub Actions execution, full original archive verification, additional detector families, multiple training seeds, physical edge hardware, calibrated confidence and unique-object tracking are not claimed.",
        "",
    ]
    audit_path = REPORTS / "final_audit_results.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        fp_record = next(r for r in metrics if r["backend"] == "onnx_fp32")
        if audit["model_sha256"] == fp_record["sha256"]:
            lines += [
                "## Additional fresh audit",
                "",
                f"After model/export selection, the FP32 deployment was evaluated on {audit['images']} images from {audit['videos']} previously unused videos: mAP50 **{audit['metrics']['metrics/mAP50(B)']:.4f}**, mAP50–95 **{audit['metrics']['metrics/mAP50-95(B)']:.4f}**.",
                "",
                audit["protocol"]["limitations"],
                "The large gap from reference-test AP shows how strongly results depend on these small video samples. Do not present the higher audit score alone as general ocean performance.",
                "",
            ]
        else:
            lines += [
                "## Historical fresh audit",
                "",
                "The saved fresh-audit report belongs to a different model fingerprint; do not treat it as the current model result.",
                "",
            ]
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    run()
