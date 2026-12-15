"""Print the numbers in Tables 2 and 3 and in the text of Section 5 of the paper.

Reads the output of evaluate.py and epistemic_vs_training.py (see README.md):
  results/main          seeds 0-4, 150 000 decisions, best checkpoints
  results/replication   seeds 5-9
  results/k10           seeds 0-9
  results/375k_final    seeds 0-4, 375 000 decisions, final models
  results/375k_best     seeds 0-4, 375 000 decisions, best checkpoints
and the evaluation curves in models/ (to find which checkpoint was best).
"""
import csv
import json
import math
import pathlib

import numpy as np
from scipy.stats import spearmanr

RESULTS = pathlib.Path("results")
MODELS = pathlib.Path("models")
SPEEDS = [2, 3, 4, 5, 6, 8, 10]


# ---------------------------------------------------------------------- reading
def read_performance(name):
    with open(RESULTS / name / "performance.csv") as f:
        rows = list(csv.DictReader(f))
    table = {}
    for row in rows:
        table[(row["set"], row["policy"])] = {key: (float(value) if value not in ("", None) else None)
                                              for key, value in row.items() if key not in ("set", "policy")}
    return table


def read_calibration(name):
    with open(RESULTS / name / "calibration.csv") as f:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]


def read_json(name, file):
    return json.load(open(RESULTS / name / file))


def best_checkpoint(models_folder, seed):
    """Number of decisions at which the evaluation return was highest (the saved best model)."""
    curve = np.load(MODELS / models_folder / f"seed{seed}" / "evaluations.npz")
    return int(curve["timesteps"][np.argmax(curve["results"].mean(axis=1))])


# ---------------------------------------------------------------------- helpers
def wilson_interval(rate, n, z=1.96):
    """95 % Wilson confidence interval of a rate observed in n episodes."""
    centre = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    half_width = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def mean_over_bins(encounter, key, first, last):
    """Mean of the binned values with bin centre in [first, last] seconds relative to CPA."""
    values = [v for t, v in zip(encounter["bin_centers"], encounter[key + "_mean"]) if first <= t <= last and v is not None]
    return float(np.mean(values))


def binned(encounter, key, first, last):
    return [(t, v) for t, v in zip(encounter["bin_centers"], encounter[key + "_mean"]) if first <= t <= last and v is not None]


def criteria(name):
    """The five quantities of Table 3 for one ensemble."""
    performance, encounter = read_performance(name), read_json(name, "encounter.json")
    calibration = read_calibration(name)
    before = mean_over_bins(encounter, "sigma_ale", -115, -5)
    after = mean_over_bins(encounter, "sigma_ale", 45, 115)
    rho = spearmanr([c["empirical_std"] for c in calibration], [c["sigma_ale"] for c in calibration]).statistic
    epi_in_range = np.mean([performance[(f"speed_{v}", "ensemble")]["sigma_epi"] for v in (2, 3, 4, 5)])
    epi_ratio = performance[("speed_10", "ensemble")]["sigma_epi"] / epi_in_range
    ale_change = performance[("speed_10", "ensemble")]["sigma_ale"] / performance[("speed_2", "ensemble")]["sigma_ale"] - 1
    collision = performance[("hidden_intention", "ensemble")]["collision"]
    return before / after, rho, epi_ratio, ale_change, collision


def heading(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


# ---------------------------------------------------------------------- sections
def table_2():
    heading("Table 2: collision rate [95 % Wilson CI], success rate, mean |e| [m]; 50 episodes per set")
    main, replication = read_performance("main"), read_performance("replication")
    rows = [
        ("Hidden intention", "LOS, no avoidance", main[("hidden_intention", "LOS")]),
        ("", "Rule", main[("hidden_intention", "CPA rule")]),
        ("", "QR-DQN ensemble", main[("hidden_intention", "ensemble")]),
        ("", "Replication", replication[("hidden_intention", "ensemble")]),
        ("No target", "LOS, no avoidance", main[("no_target", "LOS")]),
        ("", "QR-DQN ensemble", main[("no_target", "ensemble")]),
        ("Target 10 m/s", "LOS, no avoidance", main[("speed_10", "LOS")]),
        ("", "Rule", main[("speed_10", "CPA rule")]),
        ("", "QR-DQN ensemble", main[("speed_10", "ensemble")]),
    ]
    for test_set, policy, row in rows:
        low, high = wilson_interval(row["collision"], 50)
        print(f"{test_set:17s} {policy:18s} {row['collision']:.2f} [{low:.2f}, {high:.2f}]   {row['success']:.2f}   {row['mean_abs_e']:5.1f}")


def section_performance():
    heading("Section 5.2: performance")
    main = read_performance("main")
    ensemble, rule, los = (main[("hidden_intention", p)] for p in ("ensemble", "CPA rule", "LOS"))
    print(f"Hidden intention, mean return: ensemble {ensemble['mean_return']:+.1f}, rule {rule['mean_return']:+.1f}, LOS {los['mean_return']:+.1f}")
    collisions_in_range = sum(main[(f"speed_{v}", "ensemble")]["collision"] * 50 for v in (2, 3, 4, 5))
    print(f"Collisions with fixed intention and target speed 2-5 m/s: {collisions_in_range:.0f} of 200 episodes")
    collisions = read_json("main", "collisions.json")
    for key in ("sigma_ale", "sigma_epi"):
        c = collisions[key]
        print(f"Largest {key} in an episode: {c['mean_largest_collision']:.0f} with collision (n = {c['n_collision']}), "
              f"{c['mean_largest_no_collision']:.0f} without (n = {c['n_no_collision']})")


def section_encounter_and_calibration():
    heading("Section 5.3: uncertainty along the encounter (Fig. 2) and calibration")
    encounter = read_json("main", "encounter.json")
    start = binned(encounter, "sigma_ale", -115, -115)[0][1]
    last_45 = [v for _, v in binned(encounter, "sigma_ale", -45, -5)]
    print(f"sigma_ale: {start:.1f} at -115 s, {min(last_45):.1f}-{max(last_45):.1f} in the last 45 s before CPA, "
          f"{binned(encounter, 'sigma_ale', 45, 45)[0][1]:.1f} at +45 s, {encounter['sigma_ale_no_target']:.1f} without a target")
    epi_before = [v for _, v in binned(encounter, "sigma_epi", -115, -5)]
    print(f"sigma_epi: {min(epi_before):.1f}-{max(epi_before):.1f} before CPA, "
          f"{binned(encounter, 'sigma_epi', 115, 115)[0][1]:.1f} at +115 s, {encounter['sigma_epi_no_target']:.1f} without a target")

    calibration = read_calibration("main")
    empirical = np.array([c["empirical_std"] for c in calibration])
    sigma_ale = np.array([c["sigma_ale"] for c in calibration])
    sigma_epi = np.array([c["sigma_epi"] for c in calibration])
    rho_ale, p_ale = spearmanr(empirical, sigma_ale)
    rho_epi, _ = spearmanr(empirical, sigma_epi)
    print(f"Calibration, {len(calibration)} states: predicted / empirical = {sigma_ale.mean():.1f} / {empirical.mean():.1f} "
          f"= {sigma_ale.mean() / empirical.mean():.2f}; Spearman sigma_ale {rho_ale:.2f} (p = {p_ale:.3f}), sigma_epi {rho_epi:.2f}")
    decided = empirical < 1e-6  # all rollouts gave the same return
    late = np.array([c["time"] > 0.8 * c["time_to_crossing"] for c in calibration])
    print(f"Outcome already decided in {decided.sum()} states ({(decided & late).sum()} after the manoeuvre window, "
          f"t > 0.8 t_cross); predicted sigma_ale there {sigma_ale[decided].mean():.1f}")
    rho_rest, p_rest = spearmanr(empirical[~decided], sigma_ale[~decided])
    print(f"Remaining {(~decided).sum()} states: Spearman {rho_rest:.2f} (p = {p_rest:.3f}), "
          f"predicted {sigma_ale[~decided].mean():.1f} vs empirical {empirical[~decided].mean():.1f}")


def section_speed():
    heading("Section 5.4: target speed with fixed intention (Fig. 3) and training length")
    main = read_performance("main")
    print("speed [m/s]   sigma_epi   EQN   sigma_ale   collision   mean return")
    for v in SPEEDS:
        row = main[(f"speed_{v}", "ensemble")]
        print(f"{v:6d}       {row['sigma_epi']:7.1f} {row['sigma_epi_eqn']:7.1f} {row['sigma_ale']:9.1f} {row['collision']:10.2f} {row['mean_return']:12.1f}")
    largest_difference = max(1 - main[(f"speed_{v}", "ensemble")]["sigma_epi_eqn"] / main[(f"speed_{v}", "ensemble")]["sigma_epi"] for v in SPEEDS)
    print(f"Largest difference between the two epistemic measures: {100 * largest_difference:.1f} %")
    for seed in range(5):
        row = main[("speed_10", f"seed {seed}")]
        print(f"Member seed {seed} at 10 m/s: success {row['success']:.2f}, collision {row['collision']:.2f}")
    print(f"Ensemble at 10 m/s: success {main[('speed_10', 'ensemble')]['success']:.2f}")

    print("\nAll members from the same checkpoint (epistemic_vs_training.py):")
    with open(RESULTS / "main" / "epistemic_vs_training.csv") as f:
        for row in csv.DictReader(f):
            print(f"  {int(row['checkpoint']):6d} decisions: sigma_epi without target {float(row['sigma_epi_no_target']):.1f}, "
                  f"on training states {float(row['sigma_epi_train']):.1f}")


def section_robustness():
    heading("Section 5.5: replication with new seeds and longer training")
    main, replication = read_performance("main"), read_performance("replication")
    for name, table, seeds in (("main", main, range(5)), ("replication", replication, range(5, 10))):
        rates = ", ".join(f"{table[('hidden_intention', f'seed {s}')]['collision']:.2f}" for s in seeds)
        print(f"Member collision rates, hidden intention, {name}: {rates}")
    print("Best checkpoints [decisions], 150 000 run: " + ", ".join(f"seed {s} {best_checkpoint('150k', s)}" for s in range(10)))
    print("Replication, collision rate against target speed: " +
          ", ".join(f"{v} m/s {replication[(f'speed_{v}', 'ensemble')]['collision']:.2f}" for v in SPEEDS))
    print(f"Replication, sigma_ale at 2 and 10 m/s: {replication[('speed_2', 'ensemble')]['sigma_ale']:.1f} and "
          f"{replication[('speed_10', 'ensemble')]['sigma_ale']:.1f}")

    heading("Table 3: criteria for a replicated result (bold in the paper = not met)")
    print("criterion                                     threshold     main   replic.     K=10   375k final")
    values = {name: criteria(name) for name in ("main", "replication", "k10", "375k_final")}
    labels = [("sigma_ale before CPA / after passing", ">= 2", "{:.1f}"),
              ("Spearman(sigma_ale, empirical)", "> 0", "{:.2f}"),
              ("sigma_epi(10 m/s) / mean over 2-5 m/s", ">= 1.3", "{:.2f}"),
              ("sigma_ale change from 2 to 10 m/s", "< 20 %", "{:+.0%}"),
              ("collision rate, hidden intention", "<= 0.10", "{:.2f}")]
    for i, (label, threshold, fmt) in enumerate(labels):
        cells = "".join(f"{fmt.format(values[name][i]):>10s}" for name in values)
        print(f"{label:45s} {threshold:8s} {cells}")

    final, best = read_performance("375k_final"), read_performance("375k_best")
    encounter = read_json("375k_final", "encounter.json")
    print(f"\n375 000 decisions, final models: return with hidden intention {final[('hidden_intention', 'ensemble')]['mean_return']:+.1f} "
          f"(main {main[('hidden_intention', 'ensemble')]['mean_return']:+.1f}), cross-track error without target "
          f"{final[('no_target', 'ensemble')]['mean_abs_e']:.1f} m (main {main[('no_target', 'ensemble')]['mean_abs_e']:.1f} m)")
    print("  sigma_ale after passing: " + ", ".join(f"{t:+.0f} s {v:.0f}" for t, v in binned(encounter, "sigma_ale", 15, 115)))
    print(f"  collisions at 8 and 10 m/s: {final[('speed_8', 'ensemble')]['collision']:.2f} and {final[('speed_10', 'ensemble')]['collision']:.2f}")
    print(f"  sigma_epi without target: final models {final[('no_target', 'ensemble')]['sigma_epi']:.1f}, "
          f"best checkpoints {best[('no_target', 'ensemble')]['sigma_epi']:.1f}")
    print("  best checkpoints [decisions]: " + ", ".join(f"seed {s} {best_checkpoint('375k', s)}" for s in range(5)))


def section_limitations():
    heading("Section 5.6: baseline of the epistemic estimate")
    main, replication = read_performance("main"), read_performance("replication")
    print(f"Main: sigma_epi without target {main[('no_target', 'ensemble')]['sigma_epi']:.1f}, with target "
          f"{main[('train', 'ensemble')]['sigma_epi']:.1f} (training distribution) and "
          f"{main[('hidden_intention', 'ensemble')]['sigma_epi']:.1f} (hidden intention)")
    print(f"Replication: sigma_epi without target {replication[('no_target', 'ensemble')]['sigma_epi']:.1f}")
    collisions = read_json("replication", "collisions.json")["sigma_epi"]
    print(f"Replication, largest sigma_epi in an episode: {collisions['mean_largest_collision']:.1f} with collision, "
          f"{collisions['mean_largest_no_collision']:.1f} without")


if __name__ == "__main__":
    table_2()
    section_performance()
    section_encounter_and_calibration()
    section_speed()
    section_robustness()
    section_limitations()
