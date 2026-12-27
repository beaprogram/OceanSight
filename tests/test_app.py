import pytest
from oceansight.common import MODELS, ROOT, DATA


def test_app_load_and_threshold_change():
    if not (MODELS / "best.onnx").exists() or not (DATA / "manifest.json").exists():
        pytest.skip("Export model before integration test")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
    assert not app.exception
    assert len(app.metric) == 3
    app.slider[0].set_value(0.9).run(timeout=30)
    assert not app.exception


def test_custom_onnx_matches_reference_on_real_images():
    if not (MODELS / "best.onnx").exists() or not (DATA / "manifest.json").exists():
        pytest.skip("Export model before integration test")
    import json
    import cv2
    from ultralytics import YOLO
    from oceansight.inference import Detector

    reference = YOLO(MODELS / "best.onnx", task="detect")
    custom = Detector(MODELS / "best.onnx")
    rows = [r for r in json.loads((DATA / "manifest.json").read_text()) if r["split"] == "test"][
        :10
    ]
    for r in rows:
        im = cv2.imread(str(DATA / "images" / "test" / r["file_name"]))
        expected = reference.predict(
            im, imgsz=custom.size, rect=False, conf=0.25, iou=0.45, device="cpu", verbose=False
        )[0].boxes
        actual, _ = custom.predict(im, 0.25)
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected.xyxy.tolist()):
            assert a["box"] == pytest.approx(b, abs=1.0)


def test_public_demo_offers_no_dataset_images(tmp_path, monkeypatch):
    import json

    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    from oceansight import common, inference, public_demo, samples

    manifest = json.loads((common.REPORTS / "manifest.json").read_text())
    name = next(r["file_name"] for r in manifest if r["split"] == "test")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "best.onnx").write_bytes(b"stub model")
    (tmp_path / "data" / "images" / "test").mkdir(parents=True)
    (tmp_path / "data" / "images" / "test" / name).write_bytes(b"stub image")
    monkeypatch.setattr(common, "MODELS", tmp_path / "models")
    monkeypatch.setattr(common, "DATA", tmp_path / "data")
    monkeypatch.setattr(
        inference, "Detector", lambda path: type("Stub", (), {"predict": lambda *a: ([], 1.0)})()
    )
    monkeypatch.setattr(public_demo, "prepare", lambda: None)

    def sample_pickers():
        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
        assert not app.exception
        return [list(box.options) for box in app.selectbox]

    monkeypatch.delenv("OCEANSIGHT_PUBLIC_DEMO", raising=False)
    titles = [s["title"] for s in samples.load()]
    assert sample_pickers() == [[*titles, name]]
    monkeypatch.setenv("OCEANSIGHT_PUBLIC_DEMO", "1")
    assert sample_pickers() == [titles]


def png(width):
    import cv2
    import numpy as np

    return cv2.imencode(".png", np.zeros((8, width, 3), np.uint8))[1].tobytes()


def damaged_png():
    raw = bytearray(png(8))
    raw[raw.index(b"IDAT") + 6] ^= 0xFF
    return bytes(raw)


def wide_png():
    return png(6001)


@pytest.mark.parametrize(
    "raw,message",
    [
        (b"this is not an image", "This file is not a readable JPEG or PNG image."),
        (damaged_png(), "This file is not a readable JPEG or PNG image."),
        (
            wide_png(),
            "This image is too large. Use at most 6000 pixels per side and 20 megapixels.",
        ),
        (b"0" * (10 * 1024 * 1024 + 1), "This image is too large. Images can be up to 10 MB."),
        (
            b"0" * (20 * 1024 * 1024 + 1),
            "This file is too large. Images can be up to 10 MB and videos up to 20 MB.",
        ),
    ],
    ids=["unreadable", "damaged", "too wide", "over image limit", "over upload limit"],
)
def test_rejected_upload_shows_a_plain_message(tmp_path, monkeypatch, raw, message):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    import streamlit as st
    from oceansight import common, inference, public_demo

    upload = type("Upload", (), {"name": "photo.png", "size": len(raw), "getvalue": lambda s: raw})
    (tmp_path / "best.onnx").write_bytes(b"stub model")
    monkeypatch.setattr(common, "MODELS", tmp_path)
    monkeypatch.setattr(inference, "Detector", lambda path: None)
    monkeypatch.setattr(public_demo, "prepare", lambda: None)
    monkeypatch.setenv("OCEANSIGHT_PUBLIC_DEMO", "1")
    shown = []
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: shown.append((a, k)) or upload())
    st.cache_resource.clear()

    app = AppTest.from_file(str(common.ROOT / "app.py")).run(timeout=30)
    assert not app.exception
    assert [e.value for e in app.error] == [message]
    assert "(up to 10 MB)" in shown[0][0][0] and "(up to 20 MB)" in shown[0][0][0]
    assert shown[0][1]["max_upload_size"] == 20
