import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from oceansight.api import app, decode_image, gate
from oceansight.common import MODELS

TINY_MODEL = Path(__file__).parent / "fixtures" / "tiny_detector.onnx"


@pytest.fixture
def client(monkeypatch):
    """The API with a committed stand-in model, so the whole request path runs without the release."""
    monkeypatch.setenv("OCEANSIGHT_MODEL", str(TINY_MODEL))
    return TestClient(app)


def upload(brightness, extension=".png"):
    ok, encoded = cv2.imencode(extension, np.full((100, 200, 3), brightness, np.uint8))
    assert ok
    return {"file": ("frame" + extension, encoded.tobytes(), "application/octet-stream")}


def test_predict_runs_from_pixels_to_boxes(client):
    digest = hashlib.sha256(TINY_MODEL.read_bytes()).hexdigest()
    assert client.get("/ready").json()["model_sha256"] == digest

    bright = client.post("/predict", files=upload(255)).json()
    # Two overlapping proposals become one box, mapped from the letterbox back to 200 by 100 pixels.
    assert len(bright["detections"]) == 1
    assert bright["detections"][0]["box"] == pytest.approx([20, 10, 120, 60], abs=1.5)
    assert (bright["width"], bright["height"]) == (200, 100)
    assert bright["model_sha256"] == digest

    score = bright["detections"][0]["confidence"]
    assert 0.5 < score < 0.95
    assert client.post("/predict?confidence=0.95", files=upload(255)).json()["detections"] == []


def test_busy_service_refuses_then_recovers(client):
    assert gate.acquire(blocking=False) and gate.acquire(blocking=False)
    try:
        assert client.post("/predict", files=upload(255)).status_code == 503
    finally:
        gate.release()
        gate.release()
    # A rejected upload must give its slot back too, or the service would lock up after two of them.
    for _ in range(3):
        bad = {"file": ("bad.jpg", b"not an image", "image/jpeg")}
        assert client.post("/predict", files=bad).status_code == 422
    assert client.post("/predict", files=upload(255)).status_code == 200


def test_only_bounded_jpeg_and_png_are_decoded(client):
    assert client.post("/predict", files=upload(255, ".jpg")).status_code == 200
    assert client.post("/predict", files=upload(255, ".bmp")).status_code == 422
    _, wide = cv2.imencode(".png", np.zeros((2, 6001, 3), np.uint8))
    files = {"file": ("wide.png", wide.tobytes(), "image/png")}
    assert client.post("/predict", files=files).status_code == 422


def test_api_validation_and_missing_model(monkeypatch):
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert (
        client.post(
            "/predict", files={"file": ("bad.jpg", b"not an image", "image/jpeg")}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/predict?confidence=2", files={"file": ("bad.jpg", b"x", "image/jpeg")}
        ).status_code
        == 422
    )
    monkeypatch.setenv("OCEANSIGHT_MODEL", "/nonexistent/oceansight.onnx")
    assert client.get("/ready").status_code == 503


def test_image_size_guard():
    with pytest.raises(ValueError):
        decode_image(b"")
    with pytest.raises(ValueError):
        decode_image(b"x" * (10 * 1024 * 1024 + 1))


def test_api_real_model():
    if not (MODELS / "best.onnx").exists():
        pytest.skip("Requires exported local model")
    client = TestClient(app)
    assert client.get("/ready").status_code == 200
    _, encoded = cv2.imencode(".png", np.zeros((100, 200, 3), np.uint8))
    response = client.post("/predict", files={"file": ("test.png", encoded.tobytes(), "image/png")})
    assert response.status_code == 200
    result = response.json()
    assert result["width"] == 200 and result["height"] == 100
    assert len(result["model_sha256"]) == 64
    assert result["pipeline_ms"] > 0


def test_other_formats_never_reach_their_decoder():
    """A TIFF renamed to .jpg is refused before Pillow parses it."""
    import io

    from PIL import Image

    for name in ("TIFF", "GIF", "BMP"):
        raw = io.BytesIO()
        Image.new("RGB", (32, 32)).save(raw, name)
        with pytest.raises(ValueError, match="Invalid JPEG or PNG"):
            decode_image(raw.getvalue())
