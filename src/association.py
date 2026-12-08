"""Component 3: Euclidean distance cost matrix and Hungarian one-to-one assignment."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def associate_detections_to_tracks(tracks, detections, dist_threshold=85.0):
    """
    Solve min sum_i sum_j C_ij * a_ij for one-to-one pairing (Slide 14).
    C_ij is Euclidean distance from predicted track i to detection j.
    """
    if len(tracks) == 0 or len(detections) == 0:
        return [], list(range(len(tracks))), list(range(len(detections)))

    cost_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float64)
    for i, track in enumerate(tracks):
        tx, ty = track.get_position()
        for j, det in enumerate(detections):
            dx, dy = det["center"]
            cost_matrix[i, j] = np.hypot(tx - dx, ty - dy)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches = []
    matched_tracks = set()
    matched_dets = set()

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= dist_threshold:
            matches.append((r, c))
            matched_tracks.add(r)
            matched_dets.add(c)

    unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_tracks]
    unmatched_dets = [j for j in range(len(detections)) if j not in matched_dets]

    return matches, unmatched_tracks, unmatched_dets