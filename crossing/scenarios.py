"""Scenario distributions: the random parts of an episode.

The target crosses the path from starboard at 90 degrees, at 550 m along the path.
Its start position is chosen so that, without a manoeuvre, both ships reach the
crossing point at the same time, apart from a random timing offset.

Random in every episode: the path direction, own ship's initial heading offset,
whether a target exists, the target speed, the timing offset and the hidden
intention. Some ranges hold a single value (for example the crossing angle); they
are still drawn, so that the sequence of random numbers, and therefore the
scenarios, are the same as in the experiments of the paper.
"""
from dataclasses import dataclass

import numpy as np

from crossing.target import Intention

OWN_SPEED = 5.15  # steady speed of own ship with the fixed surge force [m/s]


@dataclass
class Scenario:
    path_heading: float  # [rad]
    initial_heading_offset: float  # own ship's heading relative to the path at the start [rad]
    has_target: bool
    side: int  # -1: the target comes from starboard
    crossing_distance: float  # distance along the path to the crossing point [m]
    crossing_angle: float  # [rad]
    target_speed: float  # [m/s]
    timing_offset: float  # [s]
    intention: Intention

    @property
    def time_to_crossing(self):
        """Time at which the target reaches the crossing point [s]."""
        return self.crossing_distance / OWN_SPEED + self.timing_offset


@dataclass
class ScenarioDistribution:
    target_probability: float = 0.8
    target_speed: tuple = (2.0, 5.0)  # [m/s]
    crossing_angle_deg: tuple = (90.0, 90.0)
    crossing_distance: tuple = (550.0, 550.0)  # [m]
    timing_offset: tuple = (-15.0, 15.0)  # [s]
    manoeuvre_probability: float = 0.5
    course_change_probability: float = 0.7  # given a manoeuvre; otherwise a speed change
    course_change_deg: tuple = (30.0, 60.0)
    speed_factors: tuple = (0.5, 1.5)
    manoeuvre_time_fraction: tuple = (0.3, 0.8)  # fraction of the time to the crossing
    initial_heading_offset_deg: tuple = (-20.0, 20.0)
    sides: tuple = (-1,)  # starboard only

    def sample_intention(self, rng, time_to_crossing):
        if rng.uniform() >= self.manoeuvre_probability:
            return Intention("none")
        manoeuvre_time = rng.uniform(*self.manoeuvre_time_fraction) * time_to_crossing
        if rng.uniform() < self.course_change_probability:
            change = np.deg2rad(rng.uniform(*self.course_change_deg)) * rng.choice([-1.0, 1.0])
            return Intention("course", manoeuvre_time, course_change=float(change))
        return Intention("speed", manoeuvre_time, speed_factor=float(rng.choice(self.speed_factors)))

    def sample(self, rng):
        crossing_distance = float(rng.uniform(*self.crossing_distance))
        timing_offset = float(rng.uniform(*self.timing_offset))
        time_to_crossing = crossing_distance / OWN_SPEED + timing_offset
        rng.integers(0, 2**31 - 1)  # was the seed of a curved path in earlier versions; kept for the same random sequence
        path_heading = float(rng.uniform(-np.pi, np.pi))
        initial_heading_offset = float(np.deg2rad(rng.uniform(*self.initial_heading_offset_deg)))
        has_target = bool(rng.uniform() < self.target_probability)
        side = int(rng.choice(self.sides))
        crossing_angle = float(np.deg2rad(rng.uniform(*self.crossing_angle_deg)))
        target_speed = float(rng.uniform(*self.target_speed))
        intention = self.sample_intention(rng, time_to_crossing)
        return Scenario(path_heading, initial_heading_offset, has_target, side, crossing_distance,
                        crossing_angle, target_speed, timing_offset, intention)


# Training: a target in 80 % of the episodes, speed 2-5 m/s, hidden intention.
TRAINING = ScenarioDistribution()

# Test sets
HIDDEN_INTENTION = ScenarioDistribution(target_probability=1.0)
NO_TARGET = ScenarioDistribution(target_probability=0.0)
# Epistemic test: fixed target speed, intention fixed to "no manoeuvre". 2-5 m/s is the training range.
TEST_SPEEDS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
FIXED_INTENTION = {
    speed: ScenarioDistribution(target_probability=1.0, target_speed=(speed, speed), manoeuvre_probability=0.0)
    for speed in TEST_SPEEDS
}
