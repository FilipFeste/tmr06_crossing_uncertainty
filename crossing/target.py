"""The target vessel: a kinematic point with a hidden intention.

The intention is drawn at the start of an episode and never observed by the agent:
  "none":   keep course and speed,
  "course": change course by `course_change` [rad] at time `manoeuvre_time`,
            turning at most 3 deg/s,
  "speed":  multiply the speed by `speed_factor` at time `manoeuvre_time`.
"""
from dataclasses import dataclass

import numpy as np

from crossing.path import wrap


@dataclass
class Intention:
    kind: str = "none"
    manoeuvre_time: float = 0.0  # [s] from the start of the episode
    course_change: float = 0.0  # [rad], signed
    speed_factor: float = 1.0


class TargetShip:
    MAX_TURN_RATE = np.deg2rad(3.0)  # [rad/s]

    def __init__(self, position, course, speed, intention):
        self.position = np.asarray(position, dtype=float).copy()
        self.course = float(course)
        self.speed = float(speed)
        self.intention = intention
        self.desired_course = self.course
        self.t = 0.0
        self.manoeuvred = False

    @property
    def velocity(self):
        """Velocity in the NED frame [m/s]."""
        return self.speed * np.array([np.cos(self.course), np.sin(self.course)])

    def step(self, dt):
        self.t += dt
        intention = self.intention
        if not self.manoeuvred and intention.kind != "none" and self.t >= intention.manoeuvre_time:
            self.manoeuvred = True
            if intention.kind == "course":
                self.desired_course = wrap(self.course + intention.course_change)
            elif intention.kind == "speed":
                self.speed *= intention.speed_factor
        course_error = wrap(self.desired_course - self.course)
        max_change = self.MAX_TURN_RATE * dt
        self.course = wrap(self.course + np.clip(course_error, -max_change, max_change))
        self.position = self.position + dt * self.velocity

    def replace_intention(self, intention):
        """Give the target a new hidden intention for the rest of the episode.

        Used by the calibration test, which restarts rollouts from a saved state.
        """
        assert intention.kind == "none" or intention.manoeuvre_time >= self.t - 1e-6, "the manoeuvre must lie in the future"
        self.intention = intention
        self.manoeuvred = False
