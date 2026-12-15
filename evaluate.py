"""Evaluate an ensemble of trained agents: the tests in Section 4.4 of the paper.

The ensemble consists of the agents given by --seeds, loaded from <models>/seed<seed>/.
  K = 5, main ensemble:        --seeds 0 1 2 3 4
  K = 5, replication:          --seeds 5 6 7 8 9
  K = 10, both:                --seeds 0 1 2 3 4 5 6 7 8 9

Outputs in --out:
  performance.csv    test 4: collision and success rates, return, cross-track error and mean
                     uncertainty for LOS, the CPA rule, the ensemble and (on three sets) each member;
                     the sigma columns also give the epistemic test (sets speed_2 ... speed_10)
  encounter.json     test 1: uncertainty against time relative to the closest point of approach
  calibration.csv    test 3: predicted sigma_ale against the empirical spread of the return
  collisions.json    largest uncertainty in episodes with and without a collision

All scenarios and seeds are fixed, so the results do not depend on when the script is run.
"""
import argparse
import copy
import csv
import json
import pathlib

import numpy as np

from crossing.ensemble import Ensemble, load_members
from crossing.env import CrossingEnv
from crossing.policies import cpa_rule_action, los_action
from crossing.scenarios import FIXED_INTENTION, HIDDEN_INTENTION, NO_TARGET, TRAINING

GAMMA = 0.99

# The position of a set in this list selects its fixed random scenarios.
TEST_SETS = {
    "train": TRAINING,
    "hidden_intention": HIDDEN_INTENTION,
    "no_target": NO_TARGET,
    **{f"speed_{speed:.0f}": scenarios for speed, scenarios in FIXED_INTENTION.items()},
}
MEMBER_SETS = ("hidden_intention", "no_target", "speed_10")  # sets where each member is also evaluated


# ---------------------------------------------------------------------- policies
# A policy is a function (env, obs) -> (action, uncertainty or None).
def los_policy(env, obs):
    return los_action(env), None


def cpa_rule_policy(env, obs):
    return cpa_rule_action(env), None


def member_policy(member):
    def policy(env, obs):
        return int(member.predict(obs, deterministic=True)[0]), None
    return policy


def ensemble_policy(ensemble):
    def policy(env, obs):
        uncertainty = ensemble.act(obs)
        return uncertainty["action"], uncertainty
    return policy


# ---------------------------------------------------------------------- episodes
def run_episode(env, policy, obs):
    """Run until the episode ends, from the current state of env, and log it."""
    log = dict(ret=0.0, discounted_ret=0.0, t=[], abs_e=[], dist=[], sigma_ale=[], sigma_epi=[], sigma_epi_eqn=[])
    k = 0
    done = False
    while not done:
        action, uncertainty = policy(env, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        log["ret"] += reward
        log["discounted_ret"] += GAMMA**k * reward
        k += 1
        log["t"].append(info["t"])
        log["abs_e"].append(abs(info["cross_track"]))
        log["dist"].append(info["target_dist"])
        if uncertainty is not None:
            for key in ("sigma_ale", "sigma_epi", "sigma_epi_eqn"):
                log[key].append(uncertainty[key])
        done = terminated or truncated
    log["outcome"] = info.get("outcome", "timeout")
    log["min_dist"] = env.min_dist
    return log


def evaluate_set(scenarios, policy, set_index, n_episodes):
    """n_episodes fixed scenarios of one test set; the same for every policy."""
    env = CrossingEnv(scenarios)
    rng = np.random.default_rng(2_000_000 + set_index)
    scenario_list = [scenarios.sample(rng) for _ in range(n_episodes)]
    logs = []
    for k, scenario in enumerate(scenario_list):
        obs, info = env.reset(seed=60_000 + set_index * 1000 + k, options={"scenario": scenario})
        logs.append(run_episode(env, policy, obs))
    return logs


def summarise(logs):
    row = dict(
        collision=float(np.mean([log["outcome"] == "collision" for log in logs])),
        success=float(np.mean([log["outcome"] == "success" for log in logs])),
        mean_return=float(np.mean([log["ret"] for log in logs])),
        mean_abs_e=float(np.mean([np.mean(log["abs_e"]) for log in logs])),
        mean_min_dist=float(np.mean([log["min_dist"] for log in logs if np.isfinite(log["min_dist"])] or [np.nan])),
    )
    if logs[0]["sigma_ale"]:
        for key in ("sigma_ale", "sigma_epi", "sigma_epi_eqn"):
            row[key] = float(np.mean([np.mean(log[key]) for log in logs]))  # mean over the episode, then over episodes
            row[key + "_max"] = float(np.mean([np.max(log[key]) for log in logs]))
    return row


# ---------------------------------------------------------------------- tests
def test_performance(ensemble, members, member_seeds, n_episodes):
    """Test 4 (and the data for tests 1 and 2): every policy on every test set."""
    rows, ensemble_logs = [], {}
    for set_index, (set_name, scenarios) in enumerate(TEST_SETS.items()):
        rows.append(dict(set=set_name, policy="LOS", **summarise(evaluate_set(scenarios, los_policy, set_index, n_episodes))))
        rows.append(dict(set=set_name, policy="CPA rule", **summarise(evaluate_set(scenarios, cpa_rule_policy, set_index, n_episodes))))
        logs = evaluate_set(scenarios, ensemble_policy(ensemble), set_index, n_episodes)
        ensemble_logs[set_name] = logs
        row = dict(set=set_name, policy="ensemble", **summarise(logs))
        rows.append(row)
        if set_name in MEMBER_SETS:
            for member, seed in zip(members, member_seeds):
                logs_member = evaluate_set(scenarios, member_policy(member), set_index, n_episodes)
                rows.append(dict(set=set_name, policy=f"seed {seed}", **summarise(logs_member)))
        print(f"  {set_name:16s} ensemble: collision {row['collision']:.2f}, success {row['success']:.2f}, "
              f"return {row['mean_return']:6.1f}, sigma_ale {row['sigma_ale']:.1f}, sigma_epi {row['sigma_epi']:.1f}", flush=True)
    return rows, ensemble_logs


def test_encounter(ensemble_logs):
    """Test 1: uncertainty in 10 s bins of time relative to the closest point of approach
    (episodes with hidden intention), and the mean without a target as reference."""
    bin_edges = np.arange(-120, 125, 10)
    values = {key: [[] for _ in range(len(bin_edges) - 1)] for key in ("sigma_ale", "sigma_epi")}
    for log in ensemble_logs["hidden_intention"]:
        t, dist = np.array(log["t"]), np.array(log["dist"])
        t_cpa = t[int(np.argmin(dist))]
        bin_index = np.digitize(t - t_cpa, bin_edges) - 1
        for key in values:
            sigma = np.array(log[key])
            for b in range(len(bin_edges) - 1):
                values[key][b] += sigma[bin_index == b].tolist()
    result = dict(bin_centers=(0.5 * (bin_edges[:-1] + bin_edges[1:])).tolist())
    for key, bins in values.items():
        result[key + "_mean"] = [float(np.mean(v)) if v else None for v in bins]
        result[key + "_sd"] = [float(np.std(v)) if v else None for v in bins]  # spread over the decisions in a bin
        result[key + "_n"] = [len(v) for v in bins]
        result[key + "_no_target"] = float(np.mean([np.mean(log[key]) for log in ensemble_logs["no_target"]]))
    return result


def test_calibration(ensemble, n_states, n_rollouts):
    """Test 3: from states in the middle of an episode, run rollouts with a new hidden
    intention and compare the spread of the discounted return with the predicted sigma_ale.

    The new intention is drawn from the training distribution, given what the agent has
    seen: no manoeuvre before the current time. If the target has already manoeuvred,
    its intention is known and kept."""
    env = CrossingEnv(HIDDEN_INTENTION)
    policy = ensemble_policy(ensemble)
    rng = np.random.default_rng(31337)
    rows = []
    for i in range(n_states):
        scenario = HIDDEN_INTENTION.sample(rng)
        obs, info = env.reset(seed=70_000 + i, options={"scenario": scenario})
        stop_time = rng.uniform(0.2, 0.9) * scenario.time_to_crossing
        done = False
        while info["t"] < stop_time and not done:
            action, _ = policy(env, obs)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        if done:
            continue
        prediction = ensemble.act(obs)
        returns = []
        for _ in range(n_rollouts):
            rollout_env = copy.deepcopy(env)
            if not rollout_env.target.manoeuvred:
                while True:  # draw until the manoeuvre (if any) lies in the future
                    intention = HIDDEN_INTENTION.sample_intention(rng, scenario.time_to_crossing)
                    if intention.kind == "none" or intention.manoeuvre_time >= info["t"]:
                        break
                rollout_env.target.replace_intention(intention)
            returns.append(run_episode(rollout_env, policy, obs.copy())["discounted_ret"])
        rows.append(dict(time=info["t"], time_to_crossing=scenario.time_to_crossing, target_dist=info["target_dist"],
                         q=prediction["q"], empirical_mean=float(np.mean(returns)), empirical_std=float(np.std(returns)),
                         sigma_ale=prediction["sigma_ale"], sigma_epi=prediction["sigma_epi"],
                         sigma_epi_eqn=prediction["sigma_epi_eqn"]))
        print(f"  state {i}: t = {info['t']:.0f} s, empirical std {np.std(returns):.1f}, predicted sigma_ale {prediction['sigma_ale']:.1f}", flush=True)
    return rows


def test_collisions(ensemble_logs):
    """Largest uncertainty in an episode, for episodes with and without a collision
    (hidden intention and all target speeds)."""
    largest = {True: {"sigma_ale": [], "sigma_epi": []}, False: {"sigma_ale": [], "sigma_epi": []}}
    for set_name in ["hidden_intention"] + [name for name in TEST_SETS if name.startswith("speed_")]:
        for log in ensemble_logs[set_name]:
            for key in ("sigma_ale", "sigma_epi"):
                largest[log["outcome"] == "collision"][key].append(np.max(log[key]))
    return {key: dict(n_collision=len(largest[True][key]),
                      mean_largest_collision=float(np.mean(largest[True][key])) if largest[True][key] else None,
                      n_no_collision=len(largest[False][key]),
                      mean_largest_no_collision=float(np.mean(largest[False][key])))
            for key in ("sigma_ale", "sigma_epi")}


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", required=True, help="folder with seed<seed>/ subfolders, e.g. models/150k")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="ensemble members")
    parser.add_argument("--final", action="store_true", help="use final_model.zip instead of best_model.zip")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--episodes", type=int, default=50, help="episodes per test set")
    parser.add_argument("--calibration-states", type=int, default=40)
    parser.add_argument("--calibration-rollouts", type=int, default=25)
    args = parser.parse_args()

    seeds = sorted(args.seeds)  # fixed member order: the ensemble mean is then independent of how --seeds is typed
    model_file = "final_model.zip" if args.final else "best_model.zip"
    members = load_members([pathlib.Path(args.models) / f"seed{seed}" / model_file for seed in seeds])
    ensemble = Ensemble(members)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"ensemble of K = {len(members)}: seeds {seeds}, {model_file} from {args.models}", flush=True)

    print("test 4: performance (also tests 1 and 2)", flush=True)
    rows, ensemble_logs = test_performance(ensemble, members, seeds, args.episodes)
    fields = ["set", "policy", "collision", "success", "mean_return", "mean_abs_e", "mean_min_dist",
              "sigma_ale", "sigma_epi", "sigma_epi_eqn", "sigma_ale_max", "sigma_epi_max", "sigma_epi_eqn_max"]
    write_csv(out / "performance.csv", rows, fields)
    json.dump(test_encounter(ensemble_logs), open(out / "encounter.json", "w"), indent=1)
    json.dump(test_collisions(ensemble_logs), open(out / "collisions.json", "w"), indent=1)

    print("test 3: calibration", flush=True)
    calibration = test_calibration(ensemble, args.calibration_states, args.calibration_rollouts)
    write_csv(out / "calibration.csv", calibration, list(calibration[0].keys()))
    print(f"done, results in {out}")


if __name__ == "__main__":
    main()
