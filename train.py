"""Train QR-DQN agents on the crossing encounter, one independent agent per seed.

Each seed is trained in its own process. For every seed the following is written to
<out>/seed<seed>/:
  best_model.zip      the checkpoint with the highest evaluation return (used by default)
  final_model.zip     the model after the last decision
  evaluations.npz     evaluation return every 10 000 decisions (10 episodes each)
  checkpoint_<n>_steps.zip   a checkpoint every 50 000 decisions (used by epistemic_vs_training.py)

Examples:
  python train.py --seeds 0 1 2 3 4 5 6 7 8 9 --steps 150000 --out models_retrained/150k
  python train.py --seeds 0 1 2 3 4 --steps 375000 --out models_retrained/375k
"""
import argparse
import multiprocessing
import pathlib
import time

import torch as th
from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from crossing.env import CrossingEnv
from crossing.scenarios import TRAINING

EXPLORATION_DECISIONS = 45_000  # epsilon falls from 1 to 0.05 over the first 45 000 decisions

HYPERPARAMETERS = dict(
    learning_rate=5e-4,
    buffer_size=100_000,
    learning_starts=2_000,
    batch_size=64,
    gamma=0.99,  # per decision (5 s)
    train_freq=4,
    gradient_steps=1,
    target_update_interval=1_000,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    max_grad_norm=10.0,
    policy_kwargs=dict(net_arch=[64, 64], n_quantiles=32),
)


def train_one_seed(seed, steps, out_dir):
    th.set_num_threads(1)
    seed_dir = pathlib.Path(out_dir) / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    env = Monitor(CrossingEnv(TRAINING))
    env.reset(seed=seed)
    eval_env = Monitor(CrossingEnv(TRAINING))
    eval_env.reset(seed=10_000 + seed)

    evaluation = EvalCallback(eval_env, n_eval_episodes=10, eval_freq=10_000, deterministic=True,
                              log_path=str(seed_dir), best_model_save_path=str(seed_dir), verbose=0)
    checkpoints = CheckpointCallback(save_freq=50_000, save_path=str(seed_dir), name_prefix="checkpoint", verbose=0)

    model = QRDQN("MlpPolicy", env, seed=seed, verbose=0, device="cpu",
                  exploration_fraction=EXPLORATION_DECISIONS / steps, **HYPERPARAMETERS)
    start = time.time()
    model.learn(total_timesteps=steps, callback=[evaluation, checkpoints])
    model.save(seed_dir / "final_model")
    minutes = (time.time() - start) / 60
    print(f"seed {seed}: {steps} decisions in {minutes:.0f} min, best evaluation return {evaluation.best_mean_reward:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="one agent is trained per seed")
    parser.add_argument("--steps", type=int, default=150_000, help="number of decisions per agent")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--workers", type=int, default=5, help="number of agents trained at the same time")
    args = parser.parse_args()

    jobs = [(seed, args.steps, args.out) for seed in args.seeds]
    # maxtasksperchild=1: every seed is trained in a fresh process
    with multiprocessing.Pool(processes=min(args.workers, len(jobs)), maxtasksperchild=1) as pool:
        pool.starmap(train_one_seed, jobs)


if __name__ == "__main__":
    main()
