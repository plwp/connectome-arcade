"""Score the run as pre-registered and draw the charts.

Reads findings/data/episodes.jsonl (one row per episode) and findings/data/probe.json; writes
findings/data/summary.json and findings/charts/*.png. The statistic for every comparison is the mean
over seeds of (first arm - second arm) with a 95% interval from 10,000 bootstrap resamples of the seeds.

Run: uv run --extra fly python -m dives.fly_doom.analyse dives/2026-fly-connectome-doom
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("still", "random", "cl_random", "fly_shuffled", "fly_lateral", "fly_mirror", "fly", "fly_steer4", "reflex")
LABELS = {
    "still": "Never moves", "random": "Random steps", "cl_random": "Cortical Labs random source",
    "fly_shuffled": "Fly model, wiring shuffled",
    "fly_lateral": "Fly model, sides scrambled (exploratory)", "fly_mirror": "Fly model, left and right swapped",
    "fly": "Fly model", "fly_steer4": "Fly model, four-type read-out", "reflex": "Software reflex, no neurons",
}
COMPARISONS = (("H1", "fly", "random"), ("H2", "fly", "fly_shuffled"), ("H3", "fly", "fly_mirror"),
               ("secondary", "fly_steer4", "random"), ("reference", "reflex", "random"),
               ("reference", "cl_random", "random"), ("reference", "fly", "reflex"),
               ("reference", "fly", "cl_random"),
               # added after the run and the review; not pre-registered
               ("exploratory", "fly", "still"), ("exploratory", "fly_mirror", "still"),
               ("exploratory", "fly_mirror", "random"), ("exploratory", "fly", "fly_lateral"),
               ("exploratory", "fly_lateral", "random"), ("exploratory", "fly_lateral", "still"),
               ("exploratory", "fly_mirror", "cl_random"), ("exploratory", "cl_random", "still"),
               ("exploratory", "fly_steer4", "fly"))
BOOTSTRAPS, BOOT_SEED = 10_000, 1809
BG, INK, INK2, GRID = "#f8f6f4", "#181513", "#66625f", "#e3e0dc"
BLUE, ORANGE, GREY = "#0072B2", "#C46A00", "#8a8580"


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean paired difference and its bootstrap interval; the verdict word the README defines."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, len(d), size=(BOOTSTRAPS, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    verdict = "higher" if lo > 0 else "lower" if hi < 0 else "no difference shown"
    return dict(mean_difference=round(float(d.mean()), 1), ci_low=round(float(lo), 1), ci_high=round(float(hi), 1),
                verdict=verdict, n=len(d), seeds_first_higher=int((d > 0).sum()), seeds_equal=int((d == 0).sum()))


def load(path: Path) -> dict[str, dict[int, dict]]:
    arms: dict[str, dict[int, dict]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["seed"] in arms.setdefault(row["arm"], {}):
            raise ValueError(f"duplicate episode {row['arm']} {row['seed']}")
        arms[row["arm"]][row["seed"]] = row
    return arms


def summarise(arms: dict[str, dict[int, dict]]) -> dict:
    seeds = sorted(next(iter(arms.values())))
    for name, rows in arms.items():
        if sorted(rows) != seeds:
            raise ValueError(f"{name}: seeds differ from the first arm's")
    out: dict = {"seeds": [seeds[0], seeds[-1]], "episodes_per_arm": len(seeds), "arms": {}, "comparisons": []}
    for name in ARMS:
        if name not in arms:
            continue
        rows = [arms[name][s] for s in seeds]
        surv = np.array([r["survived"] for r in rows])
        tics = sum(r["left"] + r["stay"] + r["right"] for r in rows)
        out["arms"][name] = dict(
            mean=round(float(surv.mean()), 1), median=float(np.median(surv)), min=int(surv.min()), max=int(surv.max()),
            share_left=round(sum(r["left"] for r in rows) / tics, 3),
            share_stay=round(sum(r["stay"] for r in rows) / tics, 3),
            share_right=round(sum(r["right"] for r in rows) / tics, 3),
            pulses=sum(r.get("pulses", 0) for r in rows),
            spikes_left=sum(r.get("spikes_left", 0) for r in rows),
            spikes_right=sum(r.get("spikes_right", 0) for r in rows),
            episodes_with_readout_spikes=sum(1 for r in rows if r.get("spikes_left", 0) + r.get("spikes_right", 0) > 0),
        )
    for label, a, b in COMPARISONS:
        if a in arms and b in arms:
            res = paired([arms[a][s]["survived"] for s in seeds], [arms[b][s]["survived"] for s in seeds])
            out["comparisons"].append(dict(test=label, first=a, second=b, **res))
    return out


def _style(ax):
    ax.set_facecolor(BG)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=11)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def charts(arms: dict[str, dict[int, dict]], summary: dict, probe: dict | None, out: Path,
           ran: str | None = None) -> None:
    ran = ran or "4 December 2026"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(next(iter(arms.values())))
    names = [a for a in ARMS if a in arms]
    controls = ("fly_shuffled", "fly_mirror", "fly_lateral")
    colour = {a: ORANGE if a in controls else BLUE if a.startswith("fly") else GREY for a in names}
    n = len(seeds)

    fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=BG)
    _style(ax)
    rng = np.random.default_rng(0)
    for i, a in enumerate(names):
        surv = np.array([arms[a][s]["survived"] for s in seeds], float)
        ax.scatter(surv, i + rng.uniform(-0.18, 0.18, n), s=14, color=colour[a], alpha=0.3, linewidths=0)
        boot = surv[np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOTSTRAPS, n))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        ax.plot([lo, hi], [i, i], color=INK, linewidth=2, solid_capstyle="round")
        ax.scatter([surv.mean()], [i], s=70, color=colour[a], edgecolors=BG, linewidths=2, zorder=3)
        ax.text(max(surv.max(), hi) + 18, i, f"{surv.mean():.0f}", va="center", color=INK, fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(names)), [LABELS[a] for a in names], color=INK, fontsize=12)
    ax.set_xlim(0, None)
    ax.set_xlabel("Tics survived in one episode (35 tics = 1 second)", color=INK2, fontsize=11)
    fig.suptitle("How long each player survives Doom's take_cover", x=0.02, ha="left", color=INK, fontsize=17)
    fig.text(0.02, 0.875, f"Each faint dot is one of {n} episodes; the large dot is the mean (also printed), the bar its 95% interval.\n"
             "Blue: fly model. Orange: its controls. Grey: no fly model.", color=INK2, fontsize=10.5, va="top")
    fig.text(0.02, 0.01, f"Source: Deeper Than Data run, {ran}. FlyWire v783 via Shiu et al. 2024; ViZDoom 1.3.3 with Freedoom; "
             "cl-sdk 1.0.0. No living neurons.", color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.86))
    fig.savefig(out / "survival_by_arm.png", dpi=160, facecolor=BG)
    plt.close(fig)

    tests = [c for c in summary["comparisons"] if c["test"] in ("H1", "H2", "H3")]
    if tests:
        fig, ax = plt.subplots(figsize=(10, 3.4), facecolor=BG)
        _style(ax)
        ax.axvline(0, color=INK2, linewidth=1)
        for i, c in enumerate(reversed(tests)):
            ax.plot([c["ci_low"], c["ci_high"]], [i, i], color=INK, linewidth=2, solid_capstyle="round")
            ax.scatter([c["mean_difference"]], [i], s=80, color=BLUE, edgecolors=BG, linewidths=2, zorder=3)
            ax.text(c["ci_high"] + 6, i, f"{c['mean_difference']:+.0f} tics ({c['ci_low']:+.0f} to {c['ci_high']:+.0f})",
                    va="center", color=INK, fontsize=11)
        ax.set_yticks(range(len(tests)), [f"{c['test']}: fly model minus\n{LABELS[c['second']].lower()}" for c in reversed(tests)],
                      color=INK, fontsize=11)
        ax.set_ylim(-0.6, len(tests) - 0.4)
        lo = min(c["ci_low"] for c in tests)
        hi = max(c["ci_high"] for c in tests)
        ax.set_xlim(min(lo - 20, -20), hi + (hi - min(lo, 0)) * 0.55 + 40)
        ax.set_xlabel("Mean difference in tics survived, same game seeds", color=INK2, fontsize=11)
        fig.suptitle("The three pre-registered tests", x=0.02, ha="left", color=INK, fontsize=17)
        fig.text(0.02, 0.86, f"Dot: mean paired difference over {n} seeds. Bar: 95% bootstrap interval. Right of zero favours the fly model.",
                 color=INK2, fontsize=10.5, va="top")
        fig.tight_layout(rect=(0, 0, 1, 0.84))
        fig.savefig(out / "tests.png", dpi=160, facecolor=BG)
        plt.close(fig)

    if probe:
        pairs = (("DNa02", "steer_left_dna02", "steer_right_dna02"), ("DNa01", "steer_left_dna01", "steer_right_dna01"),
                 ("DNb05", "steer_left_dnb05", "steer_right_dnb05"), ("DNg13", "steer_left_dng13", "steer_right_dng13"),
                 ("Giant fibre", "giant_fibre_left", "giant_fibre_right"))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), facecolor=BG, sharex=True)
        for ax, side in zip(axes, ("left", "right")):
            _style(ax)
            ch = probe["conditions"][f"fly:{side}"]["channels"]
            y = np.arange(len(pairs))[::-1]
            lefts, rights = [ch[p[1]] for p in pairs], [ch[p[2]] for p in pairs]
            ax.barh(y + 0.19, lefts, height=0.34, color=BLUE, label="left-side neuron")
            ax.barh(y - 0.19, rights, height=0.34, color=ORANGE, label="right-side neuron")
            for yy, lv, rv in zip(y, lefts, rights):
                ax.text(lv + 2, yy + 0.19, str(lv), va="center", fontsize=10, color=INK)
                ax.text(rv + 2, yy - 0.19, str(rv), va="center", fontsize=10, color=INK)
            ax.set_yticks(y, [p[0] for p in pairs], color=INK, fontsize=11)
            ax.set_title(f"Pulses to the {side} eye's looming detectors", loc="left", color=INK, fontsize=12)
            ax.set_xlabel("Spikes in 600 ms", color=INK2, fontsize=11)
        axes[1].legend(frameon=False, fontsize=10, loc="center right", labelcolor=INK)
        fig.suptitle("Which steering neurons answer a looming signal on one side", x=0.02, ha="left", color=INK, fontsize=17)
        fig.text(0.02, 0.01, "Fly model, 500 ms of pulses at 143 Hz, spikes counted for 600 ms. With shuffled wiring every bar is zero. "
                 "A model's prediction, not a recording.", color=INK2, fontsize=8.5)
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        fig.savefig(out / "probe_steering_neurons.png", dpi=160, facecolor=BG)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    tag = ""                                   # `--tag published`: amendment 6's rerun, in files of its own
    if "--tag" in args:
        i = args.index("--tag")
        tag = "_" + args[i + 1]
        del args[i:i + 2]
    ran = None                                 # `--ran "8 December 2026"`: the date printed under the charts
    if "--ran" in args:
        i = args.index("--ran")
        ran = args[i + 1]
        del args[i:i + 2]
    dive = Path(args[0])
    data = dive / "findings" / "data"
    arms = load(data / f"episodes{tag}.jsonl")
    summary = summarise(arms)
    (data / f"summary{tag}.json").write_text(json.dumps(summary, indent=1) + "\n")
    probe = json.loads((data / f"probe{tag}.json").read_text()) if (data / f"probe{tag}.json").exists() else None
    out = dive / "findings" / "charts" / tag[1:] if tag else dive / "findings" / "charts"
    out.mkdir(parents=True, exist_ok=True)
    charts(arms, summary, probe, out, ran=ran)
    for c in summary["comparisons"]:
        print(c)
    for a, v in summary["arms"].items():
        print(a, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
