"""The straight path that own ship follows."""
import numpy as np


def wrap(angle):
    """Wrap an angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


class StraightPath:
    """A straight path of `length` metres from the origin, sampled every metre.

    Positions are in the NED frame (x north, y east). `heading` is the direction
    of the path.
    """

    def __init__(self, heading, length=1200.0):
        self.heading = wrap(heading)
        n_samples = int(round(length)) + 1
        self.s = np.arange(n_samples) * 1.0  # arc length of each sample [m]
        self.xy = np.zeros((n_samples, 2))
        step = np.array([np.cos(heading), np.sin(heading)])
        for k in range(1, n_samples):
            self.xy[k] = self.xy[k - 1] + step

    @property
    def length(self):
        return float(self.s[-1])

    def closest_sample(self, position):
        """Index of the path sample closest to `position`."""
        squared_distances = np.sum((self.xy - position) ** 2, axis=1)
        return int(np.argmin(squared_distances))

    def cross_track_error(self, position, i):
        """Signed distance from the path at sample i, positive to starboard."""
        tangent = np.array([np.cos(self.heading), np.sin(self.heading)])
        d = position - self.xy[i]
        return float(tangent[0] * d[1] - tangent[1] * d[0])

    def point_at(self, s):
        """Position on the path at arc length s."""
        i = int(np.clip(round(s), 0, len(self.s) - 1))
        return self.xy[i]
