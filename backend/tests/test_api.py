from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

import model_registry
from main import app

client = TestClient(app)
MODALITIES = {"mammography", "ultrasound", "mri", "histopathology"}


def make_png(size=(32, 32)):
    buf = BytesIO()
    Image.new("RGB", size, "gray").save(buf, format="PNG")
    return buf.getvalue()


def post(modality, content, name="x.png", ctype="image/png"):
    return client.post("/predict", data={"modality": modality}, files={"file": (name, content, ctype)})


def test_home():
    r = client.get("/")
    assert r.status_code == 200 and r.json()["message"] == "EdgeMed API is running"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_model_status():
    r = client.get("/models/status")
    assert r.status_code == 200
    assert set(r.json()["models"].keys()) == MODALITIES


def test_invalid_modality():
    assert post("xray", make_png()).status_code == 400


def test_invalid_image():
    assert post("mri", b"not an image").status_code == 400


def test_empty_file():
    assert post("mri", b"").status_code == 400


def test_oversized_file():
    assert post("mri", b"0" * (10 * 1024 * 1024 + 1)).status_code == 413


def test_model_unavailable():
    assert post("mri", make_png()).status_code == 503


def test_valid_prediction_with_ready_model(monkeypatch):
    model = model_registry.REGISTRY["mri"]
    monkeypatch.setattr(model, "ready", True)
    monkeypatch.setattr(model, "predict", lambda img: {"predicted_class": "Benign", "confidence": 0.9, "heatmap": "example"})
    r = post("mri", make_png())
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] == "Benign" and body["modality"] == "mri"
    assert body["explanation_available"] and body["heatmap"] == "example"
