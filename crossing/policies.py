"""Scripted reference policies (no learning)."""
import numpy as np

STARBOARD_ACTION = 4  # +30 degrees heading offset


def los_action(env):
    """Steer the heading offset back to 0 and keep it there.

    With offset 0 the autopilot is LOS guidance with a PD heading controller,
    so this is path following without any avoidance."""
    offset_deg = np.rad2deg(env.offset)
    return int(np.argmin(np.abs(offset_deg + env.OFFSET_CHANGES_DEG)))


def cpa_rule_action(env):
    """LOS path following, plus a turn of 30 degrees to starboard per decision while
    0 < t_CPA < 80 s and d_CPA < 1.5 x 72 m = 108 m. A simple reference for what plain
    avoidance achieves; not a tuned collision avoidance controller."""
    action = los_action(env)
    if env.target is not None:
        dp = env.target.position - env.vessel.get_eta()[:2]
        dv = env.target.velocity - env.own_velocity_ned()
        t_cpa = -dp @ dv / max(dv @ dv, 1e-6)
        d_cpa = float(np.linalg.norm(dp + dv * max(t_cpa, 0.0)))
        if 0 < t_cpa < 80.0 and d_cpa < 1.5 * env.COLLISION_DISTANCE:
            action = STARBOARD_ACTION
    return action
