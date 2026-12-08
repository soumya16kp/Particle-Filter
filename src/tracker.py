"""Component 4: Multi-object track life-cycle management."""

from src.association import associate_detections_to_tracks
from src.particle_filter import ParticleTrack


class MultiObjectTracker:
    def __init__(
        self,
        num_particles=200,
        process_noise=5.0,
        meas_noise=15.0,
        dist_threshold=85.0,
        max_strikes=10,
    ):
        self.num_particles = num_particles
        self.process_noise = process_noise
        self.meas_noise = meas_noise
        self.dist_threshold = dist_threshold
        self.max_strikes = max_strikes
        self.tracks = []

    def step(self, detections, dt=1.0):
        """Advance all tracks by one frame: predict -> match -> update/life-cycle."""
        # 1. Predict next state for each existing track
        for track in self.tracks:
            track.predict(dt=dt)

        # 2. Match predicted tracks to detections via Hungarian algorithm
        matches, unmatched_tracks, unmatched_dets = associate_detections_to_tracks(
            self.tracks, detections, dist_threshold=self.dist_threshold
        )

        # 3. Update matched tracks with their assigned measurement
        for t_idx, d_idx in matches:
            det = detections[d_idx]
            track = self.tracks[t_idx]
            track.last_bbox = det["bbox"]
            track.last_label = det.get("label", "object")
            track.update(det["center"])

        # 4. Increment strikes for unmatched tracks (coast on prediction during occlusion)
        for t_idx in unmatched_tracks:
            track = self.tracks[t_idx]
            track.missed_frames += 1
            track.trajectory.append(track.get_position())

        # 5. Delete tracks that exceed the strike limit to avoid lingering ghosts (Slide 15)
        self.tracks = [t for t in self.tracks if t.missed_frames <= self.max_strikes]

        # 6. Start a new track with a unique ID for each unmatched detection (Slide 15)
        for d_idx in unmatched_dets:
            det = detections[d_idx]
            new_track = ParticleTrack(
                initial_pos=det["center"],
                num_particles=self.num_particles,
                process_noise=self.process_noise,
                meas_noise=self.meas_noise,
            )
            new_track.last_bbox = det["bbox"]
            new_track.last_label = det.get("label", "object")
            self.tracks.append(new_track)

        return self.tracks