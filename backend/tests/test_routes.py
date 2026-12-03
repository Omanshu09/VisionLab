import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


def test_health_route():
    client = TestClient(app)
    assert client.get("/api/health").json() == {"status": "ok"}


def test_unsupported_upload_is_rejected():
    client = TestClient(app)
    response = client.post("/api/segment", files={"file": ("image.gif", b"GIF89a", "image/gif")})
    assert response.status_code == 415


def test_bad_image_is_rejected():
    client = TestClient(app)
    response = client.post("/api/segment", files={"file": ("image.png", b"not an image", "image/png")})
    assert response.status_code == 422


def test_oversized_upload_is_rejected():
    client = TestClient(app)
    response = client.post("/api/segment", files={"file": ("image.png", b"0" * (10 * 1024 * 1024 + 1), "image/png")})
    assert response.status_code == 413


def test_image_over_pixel_limit_is_rejected():
    buffer = io.BytesIO()
    Image.new("1", (4900, 4900), 0).save(buffer, format="PNG")
    client = TestClient(app)
    response = client.post("/api/segment", files={"file": ("large.png", buffer.getvalue(), "image/png")})
    assert response.status_code == 422
    assert "24 megapixel" in response.json()["detail"]


def test_cors_allows_only_configured_origins():
    client = TestClient(app)
    allowed = client.options("/api/segment", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    blocked = client.options("/api/segment", headers={"Origin": "https://example.invalid", "Access-Control-Request-Method": "POST"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-origin" not in blocked.headers
