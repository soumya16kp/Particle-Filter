"""Kalman filter baseline track matching ParticleTrack's interface."""

from collections import deque
import numpy as np


class KalmanTrack:
    _next_id = 1

    def __init__(self, initial_pos, process_noise=5.0, meas_noise=15.0):
        self.id = KalmanTrack._next_id
        KalmanTrack._next_id += 1

        self.missed_frames = 0
        self.hits = 1
        self.last_bbox = None
        self.last_label = "object"
        self.trajectory = deque(maxlen=30)

        cx, cy = initial_pos
        # 4D state: [c_x, c_x_dot, c_y, c_y_dot] matching ParticleTrack
        self.state_estimate = np.array([cx, 0.0, cy, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 10.0, 25.0, 10.0])

        q_pos = float(process_noise) ** 2
        q_vel = (float(process_noise) * 0.5) ** 2
        self.Q = np.diag([q_pos, q_vel, q_pos, q_vel])

        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        r = float(meas_noise) ** 2
        self.R = np.diag([r, r])

        self.trajectory.append((int(round(cx)), int(round(cy))))

    def predict(self, dt=1.0):
        F = np.array(
            [
                [1.0, dt,  0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, dt ],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.state_estimate = F @ self.state_estimate
        self.P = F @ self.P @ F.T + self.Q
        return self.get_position()

    def update(self, measurement):
        z = np.asarray(measurement, dtype=np.float64)
        y = z - (self.H @ self.state_estimate)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.state_estimate = self.state_estimate + (K @ y)
        eye4 = np.eye(4, dtype=np.float64)
        self.P = (eye4 - K @ self.H) @ self.P

        self.missed_frames = 0
        self.hits += 1
        self.trajectory.append(self.get_position())

    def get_position(self):
        return (int(round(self.state_estimate[0])), int(round(self.state_estimate[2])))

    def get_bbox(self):
        cx, cy = self.state_estimate[0], self.state_estimate[2]
        if self.last_bbox is not None:
            _, _, w, h = self.last_bbox
        else:
            w, h = 40, 40
        return (int(round(cx - w / 2.0)), int(round(cy - h / 2.0)), int(w), int(h))