"""Component 1: YOLOv3 object detector using OpenCV DNN and NMS."""

import cv2
import numpy as np


class YOLOv3Detector:
    def __init__(
        self,
        cfg_path,
        weights_path,
        names_path,
        conf_thresh=0.5,
        nms_thresh=0.4,
        input_size=(416, 416),
        target_classes=None,
    ):
        # Load pretrained YOLOv3 network via OpenCV DNN (Slide 5 & 16)
        self.net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
        self.backend = self._configure_backend()

        with open(names_path, "r", encoding="utf-8") as f:
            self.classes = [line.strip() for line in f.readlines()]

        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]

        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.input_size = input_size
        self.target_classes = target_classes if target_classes is not None else {0, 2, 3, 5, 7}

    def _configure_backend(self):
        """Enable CUDA DNN backend if available, falling back cleanly to CPU."""
        has_cuda = False
        if hasattr(cv2, "cuda"):
            try:
                has_cuda = cv2.cuda.getCudaEnabledDeviceCount() > 0
            except cv2.error:
                has_cuda = False

        if has_cuda:
            for target, label in (
                (cv2.dnn.DNN_TARGET_CUDA_FP16, "CUDA_FP16"),
                (cv2.dnn.DNN_TARGET_CUDA, "CUDA_FP32"),
            ):
                try:
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    self.net.setPreferableTarget(target)
                    return label
                except cv2.error:
                    continue

        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return "CPU"

    def detect(self, frame):
        """Return detections with bounding box (x, y, w, h) and center (u_t, v_t)."""
        img_h, img_w = frame.shape[:2]

        # Single forward pass over the full frame (Slide 5)
        blob = cv2.dnn.blobFromImage(
            frame, scalefactor=1.0 / 255.0, size=self.input_size, swapRB=True, crop=False
        )
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)

        boxes = []
        confidences = []
        class_ids = []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])

                if class_id in self.target_classes and confidence >= self.conf_thresh:
                    cx, cy, w, h = (
                        detection[0:4] * np.array([img_w, img_h, img_w, img_h])
                    ).astype("int")
                    x = int(cx - w / 2)
                    y = int(cy - h / 2)
                    boxes.append([x, y, int(w), int(h)])
                    confidences.append(confidence)
                    class_ids.append(class_id)

        # Suppress overlapping duplicate boxes via NMS
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_thresh, self.nms_thresh)

        detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                detections.append(
                    {
                        "bbox": (x, y, w, h),
                        "center": (x + w / 2.0, y + h / 2.0),  # Measurement y_t = [u_t, v_t]
                        "confidence": confidences[i],
                        "class_id": class_ids[i],
                        "label": self.classes[class_ids[i]],
                    }
                )

        return detections