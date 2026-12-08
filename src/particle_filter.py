"""Component 2: 4D constant-velocity bootstrap particle filter, ESS, and Ls-split resampling."""

from collections import deque
import numpy as np


class ParticleTrack:
    _next_id = 1

    def __init__(
        self,
        initial_pos,
        num_particles=200,
        process_noise=5.0,
        meas_noise=15.0,
        ls_count=None,
        ls_half_span=None,
    ):
        self.id = ParticleTrack._next_id
        ParticleTrack._next_id += 1

        self.N = num_particles
        self.R = float(meas_noise) ** 2  # Measurement variance sigma^2 (Slide 12 & 13)
        self.missed_frames = 0
        self.hits = 1
        self.last_bbox = None
        self.last_label = "object"
        self.trajectory = deque(maxlen=30)

        # Ls-split parameters: default Ls = N // 2 and half-span tied to process_noise
        self.ls_count = int(ls_count) if ls_count is not None else max(1, self.N // 2)
        if ls_half_span is not None:
            self.ls_half_span = np.asarray(ls_half_span, dtype=np.float64)
        else:
            self.ls_half_span = np.array(
                [process_noise, process_noise * 0.5, process_noise, process_noise * 0.5],
                dtype=np.float64,
            )

        # 4D state per object: [c_x, c_x_dot, c_y, c_y_dot] (Slide 13 & 16)
        cx, cy = initial_pos
        self.particles = np.zeros((self.N, 4), dtype=np.float64)
        self.particles[:, 0] = cx + np.random.normal(0.0, 5.0, size=self.N)
        self.particles[:, 1] = np.random.normal(0.0, 2.0, size=self.N)
        self.particles[:, 2] = cy + np.random.normal(0.0, 5.0, size=self.N)
        self.particles[:, 3] = np.random.normal(0.0, 2.0, size=self.N)

        # Initial uniform weights sum(w) = 1 (Slide 9 & 11)
        self.weights = np.full(self.N, 1.0 / self.N, dtype=np.float64)

        # Process noise std dev for [c_x, c_x_dot, c_y, c_y_dot] (Slide 12 & 13)
        self.process_std = np.array(
            [process_noise, process_noise * 0.5, process_noise, process_noise * 0.5],
            dtype=np.float64,
        )

        self.state_estimate = np.array([cx, 0.0, cy, 0.0], dtype=np.float64)
        self.trajectory.append((int(round(cx)), int(round(cy))))

    def predict(self, dt=1.0):
        """Propagate particles using constant-velocity model: x_t = F * x_{t-1} + eps_t."""
        # Block-diagonal constant-velocity transition matrix F (Slide 12 & 13)
        F = np.array(
            [
                [1.0, dt,  0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, dt ],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        eps = np.random.normal(0.0, self.process_std, size=(self.N, 4))
        self.particles = (self.particles @ F.T) + eps

        # Weighted mean estimate x_hat_t = sum(w_t^(i) * x_t^(i)) (Slide 9 & 11)
        self.state_estimate = np.sum(self.weights[:, None] * self.particles, axis=0)
        return self.get_position()

    def update(self, measurement):
        """Weight particles by 2D Gaussian likelihood, normalize, and resample if N_eff < N/2."""
        u_t, v_t = measurement  # Detector box center (Slide 13)
        cx_i = self.particles[:, 0]
        cy_i = self.particles[:, 2]

        # 2D Gaussian likelihood p(y_t | x_t^(i)) (Slide 13)
        sq_dist = (u_t - cx_i) ** 2 + (v_t - cy_i) ** 2
        likelihood = np.exp(-sq_dist / (2.0 * self.R)) + 1e-300

        # Bootstrap update: w_tilde_t^(i) = w_{t-1}^(i) * p(y_t | x_t^(i)), then normalize (Slide 10)
        self.weights *= likelihood
        weight_sum = np.sum(self.weights)
        if weight_sum <= 0.0 or not np.isfinite(weight_sum):
            self.weights.fill(1.0 / self.N)
        else:
            self.weights /= weight_sum

        # Posterior state estimate before resampling resets weights (Slide 9 & 11)
        self.state_estimate = np.sum(self.weights[:, None] * self.particles, axis=0)
        self.trajectory.append(self.get_position())
        self.missed_frames = 0
        self.hits += 1

        # Effective Sample Size N_eff = 1 / sum((w_t^(i))^2); resample if N_eff < N / 2 (Slide 11)
        n_eff = 1.0 / np.sum(self.weights ** 2)
        if n_eff < (self.N / 2.0):
            self._resample_ls_split()

    def _resample_ls_split(self):
        """Ls-split resampling (Steps 5, 6.1, 6.2(i)-(ii), and 7)."""
        ls = int(np.clip(self.ls_count, 1, self.N))
        n_uniform = self.N - ls

        # Step 5: Pick top Ls samples in decreasing order of weight, normalize, compute E(x_t)
        order_desc = np.argsort(self.weights)[::-1]
        top_ls_idx = order_desc[:ls]
        top_ls_weights = self.weights[top_ls_idx]
        top_sum = np.sum(top_ls_weights)
        if top_sum > 0.0 and np.isfinite(top_sum):
            w_bar = top_ls_weights / top_sum
        else:
            w_bar = np.full(ls, 1.0 / ls, dtype=np.float64)

        mean_state = np.sum(w_bar[:, None] * self.particles[top_ls_idx], axis=0)
        self.state_estimate = mean_state
        self.trajectory[-1] = self.get_position()

        x_bar = np.empty((self.N, 4), dtype=np.float64)

        # Step 6.1: (N - Ls) samples uniformly around mean_state
        if n_uniform > 0:
            x_bar[:n_uniform] = mean_state + np.random.uniform(
                low=-self.ls_half_span,
                high=self.ls_half_span,
                size=(n_uniform, 4),
            )

        # Step 6.2(i): Cumulative weights c_t^0 = 0, c_t^i = c_t^{i-1} + w_tilde_t^i
        cdf = np.cumsum(self.weights)
        cdf[-1] = 1.0

        # Step 6.2(ii): Draw r ~ U(0, 1), find smallest j with c_t^j > r, assign x_bar_t^i = x_t^j
        if ls > 0:
            r = np.random.uniform(0.0, 1.0, size=ls)
            ancestors = np.searchsorted(cdf, r, side="right")
            ancestors = np.clip(ancestors, 0, self.N - 1)
            x_bar[n_uniform:] = self.particles[ancestors]

        # Step 7: Assign x_t^i = x_bar_t^i and reset weights to 1/N for next step
        self.particles = x_bar
        self.weights.fill(1.0 / self.N)

    def get_position(self):
        """Return estimated image center (c_x, c_y) as integer pixels."""
        return (int(round(self.state_estimate[0])), int(round(self.state_estimate[2])))

    def get_bbox(self):
        """Return estimated bounding box if a recent detection box is available."""
        cx, cy = self.state_estimate[0], self.state_estimate[2]
        if self.last_bbox is not None:
            _, _, w, h = self.last_bbox
        else:
            w, h = 40, 40
        return (int(round(cx - w / 2.0)), int(round(cy - h / 2.0)), int(w), int(h))