"""Gymnasium environment for the crossing encounter.

Own ship is the 3DOF manoeuvring model of R/V Gunnerus in mcsimpy, driven by a
fixed surge force. It follows a straight 1200 m path. A kinematic target vessel
crosses the path from starboard and may change course or speed (hidden intention).

Every 5 s the agent changes the heading offset by -30, -15, 0, +15 or +30 degrees,
limited to +-60 degrees. An autopilot holds the commanded course: offset 0 means
line-of-sight (LOS) guidance back to the path, any other offset means the course
"path direction + offset". A PD heading controller turns the desired heading into
a yaw moment, rounded to one of seven levels.

The simulation advances in 1 s steps of 10 RK4 steps (dt = 0.1 s). The reward of one
decision is the sum over its five 1 s steps.

Episode ends:
  collision (distance < 72 m) or leaving the corridor (|cross-track error| > 200 m)
      -> terminated,
  end of the path or 360 s elapsed -> truncated (the agent does not observe how much
      path is left, so reaching the end is not a terminal state).
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from mcsimpy.simulator.gunnerus import GunnerusManeuvering3DoF

from crossing.path import StraightPath, wrap
from crossing.scenarios import TRAINING
from crossing.target import TargetShip


class CrossingEnv(gym.Env):
    # Simulation
    DT = 0.1  # mcsimpy integration step [s]
    STEPS_PER_SECOND = 10
    SECONDS_PER_DECISION = 5
    MAX_SECONDS = 360  # time limit, 1.5 x the nominal time to follow the path
    END_OF_PATH = 1190.0  # progress at which the episode is truncated [m]

    # Own ship and autopilot
    SURGE_FORCE = 5.0e4  # [N], gives about 5.15 m/s
    MAX_YAW_MOMENT = 1.5e6  # [Nm]
    YAW_MOMENT_LEVELS = np.array([-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0])  # fractions of MAX_YAW_MOMENT
    LOS_LOOKAHEAD = 60.0  # [m]
    KP = 4.0e6  # PD heading controller, proportional gain
    KD = 1.0e7  # PD heading controller, derivative gain
    SPEED_SCALE = 5.0  # [m/s]

    # Actions: change of the heading offset
    OFFSET_CHANGES_DEG = np.array([-30.0, -15.0, 0.0, 15.0, 30.0])
    MAX_OFFSET_DEG = 60.0

    # Target and collision
    SHIP_LENGTH = 36.0  # Gunnerus, length overall [m]
    COLLISION_DISTANCE = 2 * SHIP_LENGTH  # 72 m
    PROXIMITY_DISTANCE = 3 * COLLISION_DISTANCE  # 216 m, the proximity penalty starts here
    VISIBLE_DISTANCE = 1500.0  # beyond this the target is reported as absent [m]

    # Reward
    PATH_REWARD_DECAY = 1.0 / 50.0  # path reward ~ exp(-|e| / 50 m)
    YAW_MOMENT_CHANGE_PENALTY = 0.05
    MAX_CROSS_TRACK_ERROR = 200.0  # [m]
    CORRIDOR_PENALTY = -10.0
    PROXIMITY_PENALTY = 1.0
    COLLISION_PENALTY = -200.0

    def __init__(self, scenarios=TRAINING):
        super().__init__()
        self.scenarios = scenarios
        self.action_space = spaces.Discrete(len(self.OFFSET_CHANGES_DEG))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(17,), dtype=np.float32)
        self.vessel = GunnerusManeuvering3DoF(self.DT)
        self.scenario = None
        self.path = None
        self.target = None

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.scenario = options.get("scenario") or self.scenarios.sample(self.np_random)
        scenario = self.scenario

        self.path = StraightPath(scenario.path_heading)
        self.vessel.reset()
        start_heading = wrap(scenario.path_heading + scenario.initial_heading_offset)
        self.vessel.set_eta(np.array([self.path.xy[0, 0], self.path.xy[0, 1], start_heading]))
        self.vessel.set_nu(np.array([self.SPEED_SCALE, 0.0, 0.0]))

        self.offset = 0.0  # heading offset [rad]
        self.yaw_moment_level = 0.0  # previous yaw moment, fraction of MAX_YAW_MOMENT
        self.t = 0.0
        self.seconds = 0
        self.min_dist = np.inf

        self.target = None
        if scenario.has_target:
            crossing_point = self.path.point_at(scenario.crossing_distance)
            course = self.path.heading + scenario.side * scenario.crossing_angle
            direction = np.array([np.cos(course), np.sin(course)])
            start = crossing_point - scenario.target_speed * scenario.time_to_crossing * direction
            self.target = TargetShip(start, course, scenario.target_speed, scenario.intention)
        return self._observe()

    # ------------------------------------------------------------------ step
    def step(self, action):
        """One decision: change the heading offset, then simulate 5 s with the autopilot."""
        offset_deg = np.clip(np.rad2deg(self.offset) + self.OFFSET_CHANGES_DEG[int(action)],
                             -self.MAX_OFFSET_DEG, self.MAX_OFFSET_DEG)
        self.offset = float(np.deg2rad(offset_deg))
        obs, info = self._observe()
        total_reward = 0.0
        for _ in range(self.SECONDS_PER_DECISION):
            level_index = self._autopilot(info)
            obs, reward, terminated, truncated, info = self._simulate_one_second(level_index)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, float(total_reward), terminated, truncated, info

    def _autopilot(self, info):
        """Desired heading -> PD yaw moment -> index of the nearest yaw moment level."""
        if self.offset == 0.0:
            desired_heading = wrap(self.path.heading - np.arctan2(info["cross_track"], self.LOS_LOOKAHEAD))
        else:
            desired_heading = wrap(self.path.heading + self.offset)
        heading_error = wrap(desired_heading - info["heading"])
        yaw_moment = self.KP * heading_error - self.KD * info["yaw_rate"]
        level = np.clip(yaw_moment / self.MAX_YAW_MOMENT, -1.0, 1.0)
        return int(np.argmin(np.abs(self.YAW_MOMENT_LEVELS - level)))

    def _simulate_one_second(self, level_index):
        level = float(self.YAW_MOMENT_LEVELS[level_index])
        tau = np.array([self.SURGE_FORCE, 0.0, level * self.MAX_YAW_MOMENT])
        for _ in range(self.STEPS_PER_SECOND):
            self.vessel.integrate(0.0, 0.0, tau)  # no current: speed 0, direction 0
        self.t += 1.0
        self.seconds += 1
        obs, info = self._observe()

        # Path following (Meyer et al.): about +1 on the path at full speed, falling off with |e|
        e = info["cross_track"]
        u = self.vessel.get_nu()[0]
        reward = (u * np.cos(info["heading_error"]) / self.SPEED_SCALE + 1.0) * np.exp(-self.PATH_REWARD_DECAY * abs(e)) - 1.0
        reward -= self.YAW_MOMENT_CHANGE_PENALTY * abs(level - self.yaw_moment_level)
        self.yaw_moment_level = level

        outcome = None
        if abs(e) > self.MAX_CROSS_TRACK_ERROR:
            reward += self.CORRIDOR_PENALTY
            outcome = "fail"
        elif info["progress"] >= self.END_OF_PATH:
            outcome = "success"
        elif self.seconds >= self.MAX_SECONDS:
            outcome = "timeout"

        if self.target is not None:
            for _ in range(self.STEPS_PER_SECOND):
                self.target.step(self.DT)
            # Observe again now that the target has moved. Note: this observation contains the
            # yaw moment level just applied, while the observation above (used when there is no
            # target) contains the level of the previous second. The agents in the paper were
            # trained with exactly this, so it is kept.
            obs, info = self._observe()
            d = info["target_dist"]
            self.min_dist = min(self.min_dist, d)
            if d < self.PROXIMITY_DISTANCE:
                reward -= self.PROXIMITY_PENALTY * (self.PROXIMITY_DISTANCE - d) / self.COLLISION_DISTANCE
            if d < self.COLLISION_DISTANCE:
                reward += self.COLLISION_PENALTY
                outcome = "collision"

        if outcome is not None:
            info["outcome"] = outcome
        info["min_dist"] = self.min_dist
        terminated = outcome in ("fail", "collision")
        truncated = outcome in ("success", "timeout")
        return obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ observation
    def own_velocity_ned(self):
        heading, (u, v, _) = self.vessel.get_eta()[2], self.vessel.get_nu()
        c, s = np.cos(heading), np.sin(heading)
        return np.array([c * u - s * v, s * u + c * v])

    def closest_point_of_approach(self):
        """(d_CPA [m], t_CPA [s]) if both ships keep course and speed, or None if no target
        is visible. If the ships are moving apart, d_CPA is the current distance and t_CPA = 0."""
        if self.target is None:
            return None
        dp = self.target.position - self.vessel.get_eta()[:2]
        if np.hypot(*dp) > self.VISIBLE_DISTANCE:
            return None
        dv = self.target.velocity - self.own_velocity_ned()
        vv = float(dv @ dv)
        t_cpa = -float(dp @ dv) / vv if vv > 1e-9 else 0.0
        if t_cpa <= 0.0:
            return float(np.hypot(*dp)), 0.0
        return float(np.linalg.norm(dp + dv * t_cpa)), t_cpa

    def _observe(self):
        """17 features: own ship and path (10), target relative position and velocity (4),
        d_CPA and t_CPA (2), and the current heading offset (1)."""
        eta, nu = self.vessel.get_eta(), self.vessel.get_nu()
        position, heading = eta[:2], eta[2]
        i = self.path.closest_sample(position)
        e = self.path.cross_track_error(position, i)
        heading_error = wrap(self.path.heading - heading)
        course_over_ground = heading + np.arctan2(nu[1], nu[0])
        course_error = wrap(self.path.heading - course_over_ground)
        own_ship = [
            nu[0] / self.SPEED_SCALE,
            nu[1],
            nu[2] / 0.05,
            np.clip(e / 50.0, -3, 3),
            np.sin(heading_error),
            np.cos(heading_error),
            course_error / np.pi,
            # Look-ahead heading errors at 50 m and 150 m. On a straight path both equal
            # the heading error; they are kept because the trained networks expect them.
            heading_error / np.pi,
            heading_error / np.pi,
            self.yaw_moment_level,
        ]

        target = [3.0, 0.0, 0.0, 0.0]  # "far away", used when there is no visible target
        target_dist = np.inf
        if self.target is not None:
            dp = self.target.position - position
            target_dist = float(np.hypot(*dp))
            if target_dist <= self.VISIBLE_DISTANCE:
                c, s = np.cos(heading), np.sin(heading)
                ned_to_body = np.array([[c, s], [-s, c]])
                dp_body = ned_to_body @ dp
                dv_body = ned_to_body @ (self.target.velocity - self.own_velocity_ned())
                target = [dp_body[0] / 500.0, dp_body[1] / 500.0, dv_body[0] / 5.0, dv_body[1] / 5.0]

        cpa = self.closest_point_of_approach()
        if cpa is None:
            risk = [3.0, 0.0]
            d_cpa, t_cpa = np.inf, 0.0
        else:
            d_cpa, t_cpa = cpa
            risk = [min(d_cpa / 500.0, 3.0), min(t_cpa / 120.0, 3.0)]

        offset = [self.offset / np.deg2rad(self.MAX_OFFSET_DEG)]
        obs = np.array(own_ship + target + risk + offset, dtype=np.float32)
        info = {
            "t": self.t,
            "progress": self.path.s[i],
            "cross_track": e,
            "heading": heading,
            "heading_error": heading_error,
            "yaw_rate": nu[2],
            "target_dist": target_dist,
            "d_cpa": d_cpa,
            "t_cpa": t_cpa,
        }
        return obs, info
