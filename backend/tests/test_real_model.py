import base64
import io
import os
import urllib.request

import psutil
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.integration
def test_pretrained_coco_model_segments_official_sample():
    request = urllib.request.Request("https://ultralytics.com/images/bus.jpg", headers={"User-Agent": "VisionLab/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        content = response.read(10 * 1024 * 1024 + 1)
    assert len(content) <= 10 * 1024 * 1024
    with TestClient(app) as client:
        ready = client.get("/api/ready")
        assert ready.status_code == 200
        model = app.state.model
        assert model.names[0] == "person"
        assert model.names[5] == "bus"
        assert len(model.names) == 80
        process = psutil.Process(os.getpid())
        memory_before = process.memory_info().rss
        timings = []
        memory_readings = []
        for _ in range(3):
            response = client.post("/api/segment", files={"file": ("bus.jpg", content, "image/jpeg")})
            assert response.status_code == 200
            payload = response.json()
            assert payload["image"]["width"] > 0
            assert payload["image"]["height"] > 0
            assert payload["model"] == "yolo11n-seg.pt"
            objects = payload["objects"]
            assert len(objects) >= 2
            assert {item["label"] for item in objects}.issuperset({"person", "bus"})
            assert all(item["label"] == model.names[item["class_id"]] for item in objects)
            assert all(0 < item["confidence"] <= 1 for item in objects)
            for item in objects:
                box = item["bbox"]
                assert 0 <= box["x"] < payload["image"]["width"]
                assert 0 <= box["y"] < payload["image"]["height"]
                assert 0 < box["width"] <= payload["image"]["width"]
                assert 0 < box["height"] <= payload["image"]["height"]
                mask = Image.open(io.BytesIO(base64.b64decode(item["mask"])))
                assert mask.format == "PNG"
                assert "transparency" in mask.info
                assert mask.size == (payload["image"]["width"], payload["image"]["height"])
                alpha = mask.convert("RGBA").getchannel("A")
                assert alpha.getbbox()
                left, top, right, bottom = alpha.getbbox()
                assert left >= box["x"]
                assert top >= box["y"]
                assert right <= box["x"] + box["width"]
                assert bottom <= box["y"] + box["height"]
            assert payload["inference_ms"] > 0
            timings.append(payload["inference_ms"])
            memory_readings.append(process.memory_info().rss)
    assert max(memory_readings[1:]) - memory_readings[0] < 96 * 1024 * 1024
    memory_after = memory_readings[-1]
    print(f"Three API inferences: {timings}; process RSS before inference: {memory_before / 1024 / 1024:.1f} MiB; after: {memory_after / 1024 / 1024:.1f} MiB")
