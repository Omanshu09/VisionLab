import time

import numpy as np

from app.config import MAX_OBJECTS
from app.imaging import encode_mask
from app.model import SegmentationModel


def run_inference(model: SegmentationModel, image, width: int, height: int) -> tuple[list[dict], float]:
    started = time.perf_counter()
    prediction = model.predict(image)[0]
    elapsed_ms = (time.perf_counter() - started) * 1000
    if prediction.boxes is None or prediction.masks is None or prediction.boxes.cls is None:
        return [], elapsed_ms
    source_height, source_width = image.shape[:2]
    scale_x = width / source_width
    scale_y = height / source_height
    boxes = prediction.boxes.xyxy.cpu().numpy()
    classes = prediction.boxes.cls.cpu().numpy().astype(np.int64)
    confidences = prediction.boxes.conf.cpu().numpy()
    masks = prediction.masks.data.cpu().numpy()
    objects = []
    for index in range(min(len(boxes), len(masks), MAX_OBJECTS)):
        class_id = int(classes[index])
        if class_id not in model.names:
            continue
        x1, y1, x2, y2 = boxes[index]
        left = max(0, min(width, round(float(x1) * scale_x)))
        top = max(0, min(height, round(float(y1) * scale_y)))
        right = max(left, min(width, round(float(x2) * scale_x)))
        bottom = max(top, min(height, round(float(y2) * scale_y)))
        mask = masks[index] > 0.5
        objects.append({
            "id": len(objects),
            "class_id": class_id,
            "label": model.names[class_id],
            "confidence": round(float(confidences[index]), 5),
            "bbox": {"x": left, "y": top, "width": right - left, "height": bottom - top},
            "mask": encode_mask(mask, width, height, (left, top, right, bottom)),
        })
    return objects, elapsed_ms
