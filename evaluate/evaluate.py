"""Evaluation script: measures FPS, center distance, IoU, ID switches, and param sweeps."""

"""Evaluation script: measures FPS, center distance, IoU, ID switches, and param sweeps."""

import csv
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
from src.detector import YOLOv3Detector
from src.particle_filter import ParticleTrack
from src.tracker import MultiObjectTracker


def compute_iou(box_a, box_b):
    """Compute Intersection-over-Union between two (x, y, w, h) boxes (Slide 17)."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    union_area = (aw * ah) + (bw * bh) - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def load_mot_ground_truth(gt_path):
    """Load MOT-style ground truth: frame,id,x,y,w,h,... -> {frame: [(gt_id, (x,y,w,h)), ...]}."""
    gt_by_frame = {}
    if not gt_path or not os.path.exists(gt_path):
        return gt_by_frame

    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame_idx = int(float(parts[0]))
            gt_id = int(float(parts[1]))
            x, y, w, h = map(float, parts[2:6])
            gt_by_frame.setdefault(frame_idx, []).append((gt_id, (x, y, w, h)))
    return gt_by_frame


def evaluate_run(
    detector,
    video_path,
    gt_by_frame,
    num_particles=200,
    process_noise=5.0,
    meas_noise=15.0,
    dist_threshold=85.0,
    max_strikes=10,
    frame_offset=0,  # set to -1 if gt frame_idx is 0-based while video starts at 1
):
    """Run tracker on video and compute accuracy (distance, IoU), ID switches, and FPS."""
    ParticleTrack._next_id = 1
    tracker = MultiObjectTracker(
        num_particles=num_particles,
        process_noise=process_noise,
        meas_noise=meas_noise,
        dist_threshold=dist_threshold,
        max_strikes=max_strikes,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_count = 0
    total_time = 0.0
    distances = []
    ious = []
    id_switches = 0
    gt_to_last_pred_id = {}
    unique_pred_ids = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        t0 = time.perf_counter()
        detections = detector.detect(frame)
        tracks = tracker.step(detections, dt=config.DT)
        total_time += time.perf_counter() - t0

        for tr in tracks:
            unique_pred_ids.add(tr.id)

        gt_objs = gt_by_frame.get(frame_count + frame_offset, [])
        if gt_objs and tracks:
            used_track_ids = set()
            for gt_id, gt_box in gt_objs:
                gtx = gt_box[0] + gt_box[2] / 2.0
                gty = gt_box[1] + gt_box[3] / 2.0

                best_track = None
                best_dist = float("inf")
                for tr in tracks:
                    if tr.id in used_track_ids:
                        continue
                    px, py = tr.state_estimate[0], tr.state_estimate[2]
                    d = np.hypot(px - gtx, py - gty)
                    if d < best_dist:
                        best_dist = d
                        best_track = tr

                if best_track is not None and best_dist <= dist_threshold:
                    used_track_ids.add(best_track.id)
                    distances.append(best_dist)
                    ious.append(compute_iou(best_track.get_bbox(), gt_box))

                    prev_pred_id = gt_to_last_pred_id.get(gt_id)
                    if prev_pred_id is not None and prev_pred_id != best_track.id:
                        id_switches += 1
                    gt_to_last_pred_id[gt_id] = best_track.id

    cap.release()

    fps = frame_count / total_time if total_time > 0 else 0.0
    avg_ms = (total_time / frame_count) * 1000.0 if frame_count > 0 else 0.0

    return {
        "num_particles": num_particles,
        "process_noise": process_noise,
        "meas_noise": meas_noise,
        "dist_threshold": dist_threshold,
        "max_strikes": max_strikes,
        "frames": frame_count,
        "fps": round(fps, 2),
        "ms_per_frame": round(avg_ms, 2),
        "mean_center_dist_px": round(float(np.mean(distances)), 2) if distances else None,
        "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
        "id_switches": id_switches,
        "unique_track_ids": len(unique_pred_ids),
    }


def main():
    log_dir = os.path.dirname(config.METRICS_LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    os.makedirs(os.path.dirname(config.METRICS_LOG_PATH), exist_ok=True)
    gt_by_frame = load_mot_ground_truth(config.GT_PATH)

    detector = YOLOv3Detector(
        cfg_path=config.CFG_PATH,
        weights_path=config.WEIGHTS_PATH,
        names_path=config.NAMES_PATH,
        conf_thresh=config.CONF_THRESH,
        nms_thresh=config.NMS_THRESH,
        input_size=config.INPUT_SIZE,
        target_classes=config.TARGET_CLASSES,
    )

    # Sweep particle count, noise, and distance threshold as outlined on Slide 17
    experiments = [
        (100, config.PROCESS_NOISE, config.MEAS_NOISE, config.DIST_THRESHOLD),
        (200, config.PROCESS_NOISE, config.MEAS_NOISE, config.DIST_THRESHOLD),
        (500, config.PROCESS_NOISE, config.MEAS_NOISE, config.DIST_THRESHOLD),
        (200, 10.0, 20.0, 100.0),
    ]

    results = []
    for n_part, q_noise, r_noise, d_thresh in experiments:
        res = evaluate_run(
            detector=detector,
            video_path=config.VIDEO_SOURCE,
            gt_by_frame=gt_by_frame,
            num_particles=n_part,
            process_noise=q_noise,
            meas_noise=r_noise,
            dist_threshold=d_thresh,
            max_strikes=config.MAX_STRIKES,
        )
        results.append(res)
        print(res)

    if results:
        with open(config.METRICS_LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"Saved evaluation results to {config.METRICS_LOG_PATH}")


if __name__ == "__main__":
    main()