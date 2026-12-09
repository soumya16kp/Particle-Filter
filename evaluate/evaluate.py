"""Evaluation script: measures FPS, center distance, IoU, ID switches, MOTA, IDF1, and param sweeps."""

import csv
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)

try:
    import motmetrics as mm
except ImportError:
    mm = None

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
from src.detector import YOLOv3Detector
from src.particle_filter import ParticleTrack
from src.tracker import MultiObjectTracker


def compute_iou(box_a, box_b):
    """Compute Intersection-over-Union between two (x, y, w, h) boxes."""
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
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            try:
                frame_idx = int(float(parts[0]))
                gt_id = int(float(parts[1]))
                x, y, w, h = map(float, parts[2:6])
            except ValueError:
                continue
            gt_by_frame.setdefault(frame_idx, []).append((gt_id, (x, y, w, h)))
    return gt_by_frame


def compute_mot_summary(acc):
    """Compute MOTA, IDF1, precision, recall, FP, FN, and ID switches from MOTAccumulator."""
    empty_summary = {
        "mota": None,
        "idf1": None,
        "precision": None,
        "recall": None,
        "fp": None,
        "fn": None,
        "mot_switches": None,
    }
    if mm is None or acc is None or len(acc._events) == 0:
        return empty_summary

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=[
            "mota",
            "idf1",
            "precision",
            "recall",
            "num_false_positives",
            "num_misses",
            "num_switches",
        ],
        name="run",
    )
    row = summary.iloc[0]

    def _clean_float(val, digits=4):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return round(float(val), digits)

    def _clean_int(val):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return int(val)

    return {
        "mota": _clean_float(row.get("mota"), 4),
        "idf1": _clean_float(row.get("idf1"), 4),
        "precision": _clean_float(row.get("precision"), 4),
        "recall": _clean_float(row.get("recall"), 4),
        "fp": _clean_int(row.get("num_false_positives")),
        "fn": _clean_int(row.get("num_misses")),
        "mot_switches": _clean_int(row.get("num_switches")),
    }


def evaluate_run(
    detector,
    video_path,
    gt_by_frame,
    num_particles=200,
    process_noise=5.0,
    meas_noise=15.0,
    dist_threshold=85.0,
    max_strikes=10,
    frame_offset=0,  # Set to -1 if GT frame IDs start at 0 while video frames start at 1
    iou_threshold=0.5,
):
    """Run tracker on video and compute accuracy (distance, IoU), MOT metrics, ID switches, and FPS."""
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

    acc = mm.MOTAccumulator(auto_id=True) if mm is not None else None

    frame_count = 0
    total_time = 0.0
    distances = []
    ious = []
    gt_frames_matched = 0
    min_seen_dist = float("inf")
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

        # Update MOT accumulator on every frame that has ground truth or predictions
        if acc is not None and (gt_objs or tracks):
            gt_ids = [gt_id for gt_id, _ in gt_objs]
            pred_ids = [tr.id for tr in tracks]
            gt_boxes = [gt_box for _, gt_box in gt_objs]
            pred_boxes = [tr.get_bbox() for tr in tracks]

            # IoU distance = 1 - IoU; entries > (1 - iou_threshold) are disallowed as matches
            iou_dist = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=iou_threshold)
            acc.update(gt_ids, pred_ids, iou_dist)

        if gt_objs and tracks:
            gt_frames_matched += 1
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
                    d = float(np.hypot(px - gtx, py - gty))
                    if d < best_dist:
                        best_dist = d
                        best_track = tr

                if best_dist < min_seen_dist:
                    min_seen_dist = best_dist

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
    mot_stats = compute_mot_summary(acc)

    print(
        f"[diag] particles={num_particles} | gt_frames_with_tracks={gt_frames_matched} | "
        f"matched_pairs={len(distances)} | min_dist={min_seen_dist if min_seen_dist != float('inf') else None}"
    )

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
        **mot_stats,
    }


def main():
    if mm is None:
        print(
            "[warn] 'motmetrics' is not installed; MOTA/IDF1/FP/FN columns will be None. "
            "Install with: py -3.12 -m pip install motmetrics"
        )

    log_dir = os.path.dirname(config.METRICS_LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    gt_path = getattr(config, "GT_PATH", "")
    gt_exists = bool(gt_path and os.path.exists(gt_path))
    gt_by_frame = load_mot_ground_truth(gt_path)

    sorted_keys = sorted(gt_by_frame.keys())
    print(
        f"[gt] path={gt_path!r} | exists={gt_exists} | loaded_frames={len(gt_by_frame)} | "
        f"key_range={f'{sorted_keys[0]}..{sorted_keys[-1]}' if sorted_keys else 'none'}"
    )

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
            frame_offset=0,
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