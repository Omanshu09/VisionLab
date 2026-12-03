from app.config import COCO_NAMES, MODEL_NAME


class SegmentationModel:
    def __init__(self) -> None:
        self.model = None
        self.names: dict[int, str] = {}

    def load(self) -> None:
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(1)
        model = YOLO(MODEL_NAME, task="segment")
        names = {int(class_id): str(label) for class_id, label in model.names.items()}
        expected_names = dict(enumerate(COCO_NAMES))
        if names != expected_names:
            raise RuntimeError("The selected weights do not contain the official 80-class COCO mapping.")
        self.model = model
        self.names = names

    @property
    def ready(self) -> bool:
        return self.model is not None

    def predict(self, image):
        if self.model is None:
            raise RuntimeError("The segmentation model is not loaded.")
        return self.model.predict(source=image, imgsz=512, conf=0.25, iou=0.7, max_det=16, device="cpu", verbose=False, retina_masks=True)
