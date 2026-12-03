import base64
import io

import numpy as np
from PIL import Image

from app.inference import run_inference


class TensorValue:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class ModelStub:
    names = {0: "person", 2: "car"}

    def predict(self, source):
        boxes = type("Boxes", (), {
            "xyxy": TensorValue(np.array([[1, 2, 7, 8], [2, 1, 8, 9]], dtype=float)),
            "cls": TensorValue(np.array([0, 2], dtype=float)),
            "conf": TensorValue(np.array([0.91, 0.82], dtype=float)),
        })()
        masks = type("Masks", (), {"data": TensorValue(np.array([[[1, 0], [1, 0]], [[0, 1], [0, 1]]], dtype=float))})()
        return [type("Prediction", (), {"boxes": boxes, "masks": masks})()]


def test_instance_fields_and_masks_stay_aligned():
    objects, _ = run_inference(ModelStub(), np.zeros((10, 10, 3), dtype=np.uint8), 10, 10)
    assert [item["label"] for item in objects] == ["person", "car"]
    assert [item["class_id"] for item in objects] == [0, 2]
    assert [item["confidence"] for item in objects] == [0.91, 0.82]
    first_mask = Image.open(io.BytesIO(base64.b64decode(objects[0]["mask"])))
    second_mask = Image.open(io.BytesIO(base64.b64decode(objects[1]["mask"])))
    assert first_mask.size == (10, 10)
    assert second_mask.size == (10, 10)
    assert first_mask.getbbox() != second_mask.getbbox()


def test_missing_masks_return_no_detections():
    model = type("EmptyModel", (), {"predict": lambda self, source: [type("Prediction", (), {"boxes": None, "masks": None})()]})()
    objects, elapsed_ms = run_inference(model, np.zeros((4, 4, 3), dtype=np.uint8), 4, 4)
    assert objects == []
    assert elapsed_ms >= 0
