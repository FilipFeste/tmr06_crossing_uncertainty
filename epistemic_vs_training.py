"""Epistemic uncertainty against training length (test 2, second part, in the paper).

All members are taken from the same checkpoint (50 000, 100 000 and 150 000 decisions),
and sigma_epi and sigma_ale are averaged over a fixed set of states. The states are
collected once with the LOS policy, so they do not depend on the agents:
  train       the training distribution (target in 80 % of the episodes)
  no_target   no target vessel
  speed_10    target at 10 m/s, intention fixed

Example (main ensemble):
  python epistemic_vs_training.py --models models/150k --seeds 0 1 2 3 4 --out results/main
Output: <out>/epistemic_vs_training.csv
"""
import argparse
import csv
import pathlib

import numpy as np

from crossing.ensemble import Ensemble, load_members
from crossing.env import CrossingEnv
from crossing.policies import los_action
from crossing.scenarios import FIXED_INTENTION, NO_TARGET, TRAINING

STATE_SETS = {"train": TRAINING, "no_target": NO_TARGET, "speed_10": FIXED_INTENTION[10.0]}


def collect_states(scenarios, n_episodes=10):
    env = CrossingEnv(scenarios)
    rng = np.random.default_rng(0)
    states = []
    for k in range(n_episodes):
        obs, info = env.reset(seed=k, options={"scenario": scenarios.sample(rng)})
        done = False
        while not done:
            states.append(obs)
            obs, _, terminated, truncated, info = env.step(los_action(env))
            done = terminated or truncated
    return np.array(states)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[50_000, 100_000, 150_000])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    states = {name: collect_states(scenarios) for name, scenarios in STATE_SETS.items()}
    rows = []
    for checkpoint in args.checkpoints:
        paths = [pathlib.Path(args.models) / f"seed{seed}" / f"checkpoint_{checkpoint}_steps.zip" for seed in sorted(args.seeds)]
        ensemble = Ensemble(load_members(paths))
        row = {"checkpoint": checkpoint}
        for name, X in states.items():
            subset = X[:: max(1, len(X) // 400)]  # about 400 states per set
            estimates = [ensemble.act(x) for x in subset]
            row[f"sigma_epi_{name}"] = float(np.mean([u["sigma_epi"] for u in estimates]))
            row[f"sigma_ale_{name}"] = float(np.mean([u["sigma_ale"] for u in estimates]))
        rows.append(row)
        print(row, flush=True)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "epistemic_vs_training.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
