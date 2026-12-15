"""Figures 2 and 3 of the paper, from the output of evaluate.py (no new simulation).

Needs results/main (seeds 0-4) and results/replication (seeds 5-9).
Writes results/figures/fig2_encounter.pdf/.png and results/figures/fig3_speed.pdf/.png.

Colour = uncertainty measure, line style = ensemble (solid main, dashed replication).
"""
import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MAIN = pathlib.Path("results/main")
REPLICATION = pathlib.Path("results/replication")
OUT = pathlib.Path("results/figures")
SPEEDS = [2, 3, 4, 5, 6, 8, 10]

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"  # sigma_epi, EQN measure, sigma_ale
DARK, GREY = "#333333", "#8a8a8a"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                     "legend.frameon": False, "legend.fontsize": 6})


def read_performance(folder):
    with open(folder / "performance.csv") as f:
        return {(row["set"], row["policy"]): row for row in csv.DictReader(f)}


def speed_curve(performance, key, policy="ensemble"):
    return [float(performance[(f"speed_{speed}", policy)][key]) for speed in SPEEDS]


def as_array(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def figure_encounter():
    main = json.load(open(MAIN / "encounter.json"))
    replication = json.load(open(REPLICATION / "encounter.json"))
    t = np.array(main["bin_centers"])
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.7), sharey=True)
    panels = [("sigma_ale", GREEN, r"(a) aleatoric $\sigma_\mathrm{ale}$"),
              ("sigma_epi", BLUE, r"(b) epistemic $\sigma_\mathrm{epi}$")]
    for ax, (key, colour, title) in zip(axes, panels):
        mean, sd = as_array(main[key + "_mean"]), as_array(main[key + "_sd"])
        ax.fill_between(t, mean - sd, mean + sd, color=colour, alpha=0.18, lw=0)
        ax.plot(t, mean, color=colour, marker="o", ms=2.2, label="main (seeds 0-4)")
        ax.plot(t, as_array(replication[key + "_mean"]), color=colour, ls="--", label="replication (5-9)")
        ax.axhline(main[key + "_no_target"], color=GREY, ls=":", lw=1.0, label="main, no target")
        ax.axvline(0, color=DARK, lw=0.4)
        ax.set_title(title, fontsize=7, pad=2)
        ax.set_xlabel("time relative to CPA [s]")
        ax.set_xlim(-120, 120)
        ax.set_ylim(0, 80)
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].set_ylabel("std of return")
    axes[0].legend(loc="upper right", handlelength=2.2)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / "fig2_encounter.pdf")
    fig.savefig(OUT / "fig2_encounter.png", dpi=300)


def figure_speed():
    main, replication = read_performance(MAIN), read_performance(REPLICATION)
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.7))

    ax = axes[0]
    ax.axvspan(2, 5, color=GREY, alpha=0.15, lw=0)  # training range
    ax.plot(SPEEDS, speed_curve(main, "sigma_epi"), color=BLUE, marker="s", ms=2.5, label=r"$\sigma_\mathrm{epi}$ (5)")
    ax.plot(SPEEDS, speed_curve(main, "sigma_epi_eqn"), color=ORANGE, marker="D", ms=2.2, label="EQN measure")
    ax.plot(SPEEDS, speed_curve(main, "sigma_ale"), color=GREEN, marker="o", ms=2.5, label=r"$\sigma_\mathrm{ale}$ (4)")
    ax.plot(SPEEDS, speed_curve(replication, "sigma_epi"), color=BLUE, ls="--")
    ax.plot(SPEEDS, speed_curve(replication, "sigma_ale"), color=GREEN, ls="--")
    ax.set_ylim(0, 80)
    ax.set_ylabel("std of return, episode mean")
    ax.set_title("(a) uncertainty", fontsize=7, pad=2)
    ax.legend(loc="upper left", handlelength=1.8)

    ax = axes[1]
    ax.axvspan(2, 5, color=GREY, alpha=0.15, lw=0)
    ax.plot(SPEEDS, speed_curve(main, "collision"), color=DARK, marker="x", ms=3, label="main")
    ax.plot(SPEEDS, speed_curve(replication, "collision"), color=DARK, ls="--", label="replication")
    ax.plot(SPEEDS, speed_curve(main, "collision", policy="LOS"), color=GREY, ls=":", marker="x", ms=3, label="LOS, no avoidance")
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("collision rate")
    ax.set_title("(b) collisions", fontsize=7, pad=2)
    ax.legend(loc="center right", handlelength=2.2)

    for ax in axes:
        ax.set_xlabel("target speed [m/s]")
        ax.set_xticks(SPEEDS)
        ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / "fig3_speed.pdf")
    fig.savefig(OUT / "fig3_speed.png", dpi=300)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure_encounter()
    figure_speed()
    print("figures written to", OUT)
