# Separating aleatoric and epistemic uncertainty in DRL for ship collision avoidance

Code to reproduce the simulation results of the TMR06 paper (NTNU, autumn 2026): an ensemble of
QR-DQN agents steers the 3DOF model of R/V Gunnerus (mcsimpy) through a crossing encounter with a
target vessel of hidden intention, and the aleatoric and epistemic uncertainty are estimated
following Clements et al.

The trained agents are included in `models/`, so all tables and figures can be reproduced without
training.

## Installation

Python 3.10 (the results were produced with 3.10.11 on Windows, CPU only).

```
python -m venv .venv
.venv\Scripts\activate          (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

`mcsimpy` is installed from GitHub at commit `3348bf1` (branch `preprocessor-integration`) and is
used unmodified.

## Files

| File | Content |
|---|---|
| `crossing/env.py` | The environment: own ship, autopilot, target, observation and reward |
| `crossing/scenarios.py` | The random scenarios: training distribution and test sets |
| `crossing/target.py`, `crossing/path.py` | Target vessel with hidden intention; straight path |
| `crossing/policies.py` | LOS without avoidance, and the simple CPA rule |
| `crossing/ensemble.py` | Ensemble of agents and the estimates sigma_ale, sigma_epi (Eqs. 4-5) and the EQN measure |
| `train.py` | Trains one agent per seed |
| `evaluate.py` | Tests 1-4 for an ensemble chosen with `--seeds` |
| `epistemic_vs_training.py` | sigma_epi at the checkpoints 50 000, 100 000 and 150 000 |
| `make_figures.py` | Figures 2 and 3 |
| `paper_numbers.py` | All numbers in Tables 2 and 3 and in the text of Section 5 |
| `models/150k/seed0-9/` | Agents trained for 150 000 decisions (seeds 0-4: main ensemble, 5-9: replication) |
| `models/375k/seed0-4/` | The main ensemble trained for 375 000 decisions |

## Ensemble size and seeds

Every agent is trained independently and identified by its seed. All agents of one training length
are stored in the same folder, and the ensemble is chosen when evaluating, with `--seeds`:

| Ensemble | Command |
|---|---|
| Main, K = 5 | `--models models/150k --seeds 0 1 2 3 4` |
| Replication, K = 5 | `--models models/150k --seeds 5 6 7 8 9` |
| Both, K = 10 | `--models models/150k --seeds 0 1 2 3 4 5 6 7 8 9` |
| Longer training, K = 5 | `--models models/375k --seeds 0 1 2 3 4` (add `--final` for the final models) |

Any other subset of the trained seeds can be given in the same way. By default the best checkpoint
of each agent (`best_model.zip`) is used.

The seed of an agent sets its initial network weights, its exploration and the sequence of training
scenarios. The test scenarios are fixed and independent of the seeds, so every ensemble is evaluated
on the same episodes.

## Reproducing the paper

Run from the repository root. Each evaluation takes about 45 minutes on one CPU core (K = 10
somewhat longer); they can run in parallel in separate terminals. All five took about one hour in
parallel on a four-core laptop.

```
python evaluate.py --models models/150k --seeds 0 1 2 3 4 --out results/main
python evaluate.py --models models/150k --seeds 5 6 7 8 9 --out results/replication
python evaluate.py --models models/150k --seeds 0 1 2 3 4 5 6 7 8 9 --out results/k10
python evaluate.py --models models/375k --seeds 0 1 2 3 4 --final --out results/375k_final
python evaluate.py --models models/375k --seeds 0 1 2 3 4 --out results/375k_best
python epistemic_vs_training.py --models models/150k --seeds 0 1 2 3 4 --out results/main
python make_figures.py
python paper_numbers.py
```

| Paper | Produced by |
|---|---|
| Table 2, Sections 5.2-5.4 | `results/main`, `results/replication` -> `paper_numbers.py` |
| Fig. 2 and Fig. 3 | `make_figures.py` -> `results/figures/` |
| Training length (Section 5.4) | `epistemic_vs_training.py` -> `paper_numbers.py` |
| Table 3 and Section 5.5 | all five evaluations -> `paper_numbers.py` |

`results/375k_best` is only used for one number in Section 5.5 (sigma_epi without a target when the
best checkpoints of the 375 000 run are used).

## Training from scratch

```
python train.py --seeds 0 1 2 3 4 5 6 7 8 9 --steps 150000 --out models_retrained/150k
python train.py --seeds 0 1 2 3 4 --steps 375000 --out models_retrained/375k
```

Then use `--models models_retrained/150k` (or `375k`) in the commands above. Five agents of
150 000 decisions take about one hour when trained in parallel on a four-core laptop
(`--workers` sets how many are trained at the same time). The exploration schedule is fixed in
decisions (epsilon from 1 to 0.05 over the first 45 000), so a longer run is a continuation of a
shorter one: the 375 000 run is identical to the 150 000 run for its first 150 000 decisions.

Training is deterministic for a given seed on the same machine and package versions. On another
machine (other CPU or library builds) the networks, and therefore the numbers, can differ slightly.

## Not included

The preliminary study with ocean current (Section 5.1), the constructed illustration in Fig. 1, and
the observations from the development of the setup (for example the test with collision penalties
of -50, -200 and -500) are not part of this repository.
