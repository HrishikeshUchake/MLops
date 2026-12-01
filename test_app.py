import io
from fastapi.testclient import TestClient
from PIL import Image

from app import app

client = TestClient(app)


def _png_bytes(size=(28, 28), mode="L"):
    buf = io.BytesIO()
    Image.new(mode, size, color=128).save(buf, format="PNG")
    return buf.getvalue()


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_predict_valid_image():
    res = client.post("/predict/", files={"file": ("digit.png", _png_bytes((64, 64), "RGB"), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert 0 <= body["prediction"] <= 9
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_invalid_image():
    res = client.post("/predict/", files={"file": ("bad.txt", b"not an image", "text/plain")})
    assert res.status_code == 400


def test_predict_empty_file():
    res = client.post("/predict/", files={"file": ("empty.png", b"", "image/png")})
    assert res.status_code == 400
