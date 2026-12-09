"""Component 1: YOLOv3 object detector using Ultralytics (PyTorch) on GPU."""

from ultralytics import YOLO


class YOLOv3Detector:
    def __init__(
        self,
        weights_path="yolov3u.pt",
        conf_thresh=0.5,
        nms_thresh=0.4,
        target_classes=None,
        device=0,
    ):
        self.model = YOLO(weights_path)
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.target_classes = (
            target_classes if target_classes is not None else {0, 2, 3, 5, 7}
        )
        self.device = device

    def detect(self, frame):
        """Return detections with bounding box (x, y, w, h) and center (u_t, v_t)."""
        results = self.model(
            frame,
            conf=self.conf_thresh,
            iou=self.nms_thresh,
            device=self.device,
            verbose=False,
        )[0]

        detections = []
        if results.boxes is None:
            return detections

        for box in results.boxes:
            class_id = int(box.cls[0])
            if class_id not in self.target_classes:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x = int(round(x1))
            y = int(round(y1))
            w = int(round(x2 - x1))
            h = int(round(y2 - y1))
            confidence = float(box.conf[0])

            detections.append(
                {
                    "bbox": (x, y, w, h),
                    "center": (x + w / 2.0, y + h / 2.0),  # Measurement y_t = [u_t, v_t]
                    "confidence": confidence,
                    "class_id": class_id,
                    "label": self.model.names[class_id],
                }
            )

        return detections