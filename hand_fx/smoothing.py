"""and now two tiny smoothing helpers used by the tracker and the effects."""
import math

import numpy as np


class OneEuro:
    """One Euro filter: steady when your hand is still, quick when it moves.

    min_cutoff  lower = smoother, but a bit laggier
    beta        higher = less lag on fast movements
    """

    def __init__(self, min_cutoff=2.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    def __call__(self, x, t):
        x = np.asarray(x, np.float32)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x

        dt = max(t - self.t, 1e-3)
        speed_now = (x - self.x) / dt
        a_d = 1.0 / (1.0 + (1.0 / (2 * math.pi * self.d_cutoff)) / dt)
        self.dx = a_d * speed_now + (1 - a_d) * self.dx

        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        a = 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()

    def reset(self):
        self.x = self.dx = self.t = None


class Ease:
    """A value that eases toward a target. Separate speeds for going up and down (in seconds),
    so the circles can bloom fast and fade out a little slower."""

    def __init__(self, time_up, time_down):
        self.value = 0.0
        self.time_up = time_up
        self.time_down = time_down

    def step(self, target, dt):
        tau = self.time_up if target > self.value else self.time_down
        self.value += (target - self.value) * (1 - math.exp(-dt / tau))
        return self.value
