"""Entry point: runs frame-by-frame YOLOv3 + Particle Filter + Hungarian tracking."""

import os
import time
import cv2
import config
from src.detector import YOLOv3Detector
from src.tracker import MultiObjectTracker


def get_dt(cap):
    if config.USE_VIDEO_FPS:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps and fps > 0:
            return 1.0 / fps
    return config.DT


def main():
    weights_path = getattr(config, "WEIGHTS_PATH", "yolov3u.pt")
    if str(weights_path).endswith(".weights"):
        weights_path = "yolov3u.pt"

    detector = YOLOv3Detector(
        weights_path=weights_path,
        conf_thresh=config.CONF_THRESH,
        nms_thresh=config.NMS_THRESH,
        target_classes=config.TARGET_CLASSES,
        device=0,
    )

    tracker = MultiObjectTracker(
        num_particles=config.NUM_PARTICLES,
        process_noise=config.PROCESS_NOISE,
        meas_noise=config.MEAS_NOISE,
        dist_threshold=config.DIST_THRESHOLD,
        max_strikes=config.MAX_STRIKES,
    )

    cap = cv2.VideoCapture(config.VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {config.VIDEO_SOURCE}")

    dt = get_dt(cap)
    writer = None

    if config.SAVE_VIDEO:
        os.makedirs(os.path.dirname(config.OUTPUT_VIDEO_PATH), exist_ok=True)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_fps = cap.get(cv2.CAP_PROP_FPS)
        if not out_fps or out_fps <= 0:
            out_fps = 20.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(config.OUTPUT_VIDEO_PATH, fourcc, out_fps, (width, height))

    prev_time = time.perf_counter()
    smoothed_fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect -> Predict -> Match -> Weight/Resample/Life-Cycle (Slide 4 & 16)
        detections = detector.detect(frame)
        tracks = tracker.step(detections, dt=dt)

        # Draw raw YOLOv3 boxes
        for det in detections:
            x, y, w, h = det["bbox"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (180, 180, 180), 1)

        # Draw particle clouds, track IDs, and trajectory trails (Slide 16)
        for track in tracks:
            if track.hits < config.MIN_HITS_TO_DISPLAY and track.missed_frames > 0:
                continue

            if config.SHOW_PARTICLES:
                for p in track.particles[::5]:
                    px, py = int(round(p[0])), int(round(p[2]))
                    cv2.circle(frame, (px, py), 1, (0, 255, 255), -1)

            cx, cy = track.get_position()
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(
                frame,
                f"ID {track.id} ({track.last_label})",
                (cx + 8, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

            trail = list(track.trajectory)[-config.TRAIL_LENGTH :]
            for i in range(1, len(trail)):
                cv2.line(frame, trail[i - 1], trail[i], (255, 120, 0), 2)

        now = time.perf_counter()
        inst_fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        smoothed_fps = inst_fps if smoothed_fps == 0.0 else (0.9 * smoothed_fps + 0.1 * inst_fps)

        cv2.putText(
            frame,
            f"FPS: {smoothed_fps:.1f} | Active Tracks: {len(tracks)}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
        )

        if writer is not None:
            writer.write(frame)

        if config.SHOW_WINDOW:
            cv2.imshow("Particle Filter MOT", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()