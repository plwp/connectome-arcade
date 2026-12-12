"""What the third learning pass's read-out reports beside its registered tests (README A8.3, last
paragraph, and amendment 9). Written after the pass was scored: nothing here is a test.

Run: uv run --extra fly python -m dives.fly_doom.pass3_beside <rows.jsonl> <weights root> <out.json> [chart.png]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SCORED = ("test", "relog")


def per_replicate(rows: list[dict]) -> dict:
    """Mean tics survived on the scored games, each replicate (or draw) on its own."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["phase"] in SCORED:
            by[r["arm"]][r["rep"]].append(r["survived"])
    return {arm: {str(rep): round(float(np.mean(v)), 1) for rep, v in sorted(reps.items())}
            for arm, reps in sorted(by.items())}


def stepped(rows: list[dict]) -> dict:
    """Share of the tics survived on the scored games on which the brain stepped, and the steps each way,
    for the arm and for each replicate."""
    tics = defaultdict(int)
    n = defaultdict(lambda: defaultdict(lambda: dict(left=0, right=0)))
    for r in rows:
        if r["phase"] in SCORED and "left" in r:
            tics[r["arm"]] += r["survived"]
            for side in ("left", "right"):
                n[r["arm"]][str(r["rep"])][side] += r[side]
    out = {}
    for arm in sorted(tics):
        left, right = (sum(v[side] for v in n[arm].values()) for side in ("left", "right"))
        out[arm] = dict(share=round((left + right) / tics[arm], 4), left=left, right=right,
                        each={rep: dict(v) for rep, v in sorted(n[arm].items())})
    return out


def each_replicate(rows: list[dict]) -> dict:
    """The registered comparisons taken one trained brain at a time: L1 on its own training games, L2
    against the untrained brain of the same replicate (or the only one), L3 against each scrambled twin.
    The registered tests pool replicates; these show whether a pooled verdict holds in each brain."""
    from .analyse import paired
    from .analyse_learning import rise
    from .learn import PASS3, frozen_arm

    scored = defaultdict(dict)
    train, matched = defaultdict(list), defaultdict(list)
    for r in rows:
        key = (r["arm"], r["rep"])
        if r["phase"] in SCORED:
            scored[key][r["seed"]] = r["survived"]
        elif r["phase"] in ("train", "matched"):
            (train if r["phase"] == "train" else matched)[key].append(r)

    def against(a, b):
        seeds = sorted(scored[a])
        return paired(np.array([scored[a][s] for s in seeds], float), np.array([scored[b][s] for s in seeds], float))

    out = {}
    for arm in PASS3:
        reps = sorted(rep for a, rep in scored if a == arm)
        for rep in reps:
            o = out.setdefault(arm, {}).setdefault(str(rep), {})
            if train[(arm, rep)] and matched[(arm, rep)]:
                o["L1"] = rise(train[(arm, rep)], matched[(arm, rep)])
            if "lateral" in arm:
                continue
            frozen = frozen_arm(arm)
            o["L2"] = against((arm, rep), (frozen, rep if (frozen, rep) in scored else 0))
            brain, _, way = arm.partition("_")
            twins = sorted(r for a, r in scored if a == f"{brain}_lateral_{way}")
            if twins:
                o["L3"] = {str(t): against((arm, rep), (f"{brain}_lateral_{way}", t)) for t in twins}
    return out


def away(traces: Path) -> dict:
    """From the per-tic record of the scored games: on the tics where the eye gave a warning (where the
    software reflex would step), how often the brain stepped the reflex's way and how often the other way.
    `aim` is the share of its warned steps that went the reflex's way: one measure, whatever the brain's
    appetite for stepping. For the arm and for each replicate."""
    import gzip

    from .play import STAY, reflex

    n = defaultdict(lambda: defaultdict(lambda: dict(warned=0, away=0, toward=0, unwarned=0, stepped_unwarned=0)))
    for path in sorted(traces.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                game = json.loads(line)
                c = n[game["arm"]][str(game["rep"])]
                for tic in game["tics"]:
                    want = reflex(tic[1], tic[2])
                    if want == STAY:
                        c["unwarned"] += 1
                        c["stepped_unwarned"] += tic[0] != STAY
                    else:
                        c["warned"] += 1
                        c["away"] += tic[0] == want
                        c["toward"] += tic[0] not in (want, STAY)

    def figures(c):
        steps = c["away"] + c["toward"]
        return dict(warned=c["warned"], away=c["away"], toward=c["toward"],
                    away_share=round(c["away"] / c["warned"], 3) if c["warned"] else None,
                    toward_share=round(c["toward"] / c["warned"], 3) if c["warned"] else None,
                    aim=round(c["away"] / steps, 3) if steps else None,
                    unwarned=c["unwarned"], stepped_unwarned=c["stepped_unwarned"])

    out = {}
    for arm, reps in sorted(n.items()):
        total = {k: sum(c[k] for c in reps.values()) for k in next(iter(reps.values()))}
        out[arm] = dict(figures(total), each={rep: figures(c) for rep, c in sorted(reps.items())})
    return out


def chart(rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .analyse import BG, BOOT_SEED, BOOTSTRAPS, INK, _style

    hue = {"fly": "#b4532a", "worm": "#2a7a6b", "culture": "#3d5a99", "generic": "#7a6f8a"}
    name = {"frozen": "learning off", "reward3": "reward trained", "dish3": "DishBrain trained",
            "lateral_reward3": "sides scrambled, reward trained", "lateral_dish3": "sides scrambled, DishBrain trained"}
    brain = {"fly": "Fly", "worm": "Worm", "culture": "Culture", "generic": "Random network"}
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["phase"] in SCORED:
            per[r["arm"]][r["seed"]].append(r["survived"])
    order = [f"{b}_{k}" for b in brain for k in name if f"{b}_{k}" in per] + ["cl_random", "reflex"]
    labels = {"cl_random": "Cortical Labs random source (five draws)", "reflex": "Software reflex, no neurons"}
    fig, ax = plt.subplots(figsize=(9.2, 0.36 * len(order) + 1.4), facecolor=BG)
    _style(ax)
    jitter = np.random.default_rng(0)
    for i, arm in enumerate(reversed(order)):
        s = np.array([np.mean(per[arm][seed]) for seed in sorted(per[arm])])
        b, _, kind = arm.partition("_")
        c = hue.get(b, "#9a958c")
        ax.scatter(s, i + jitter.uniform(-0.18, 0.18, len(s)), s=10, color=c, alpha=0.25, linewidths=0)
        boot = s[np.random.default_rng(BOOT_SEED).integers(0, len(s), size=(BOOTSTRAPS, len(s)))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        ax.plot([lo, hi], [i, i], color=INK, linewidth=2, solid_capstyle="round")
        ax.scatter([s.mean()], [i], s=46, color=c, edgecolors=INK, linewidths=0.8, zorder=3)
        ax.text(max(s.max(), hi) + 12, i, f"{s.mean():.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(order)), [labels.get(a) or f"{brain[a.partition('_')[0]]}, {name[a.partition('_')[2]]}"
                                      for a in reversed(order)], fontsize=8.5)
    ax.set_xlabel("Tics survived per game (35 tics = 1 second)\ndot = mean of 50 games, bar = 95% interval", fontsize=9)
    ax.set_title("Third learning pass: survival on the 50 registered games, learning off for scoring",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=BG)
    plt.close(fig)


NAMES = {"fly": "Fly", "worm": "Worm", "culture": "Culture", "generic": "Random network",
         "frozen": "learning off", "reward3": "reward", "dish3": "DishBrain",
         "lateral_reward3": "sides scrambled, reward", "lateral_dish3": "sides scrambled, DishBrain"}
ORDER = [f"{b}_{k}" for b in ("fly", "worm", "culture", "generic")
         for k in ("frozen", "reward3", "dish3", "lateral_reward3", "lateral_dish3")]


def name(arm: str) -> str:
    if arm == "cl_random":
        return "Cortical Labs random source"
    if arm == "reflex":
        return "Software reflex, no neurons"
    brain, _, kind = arm.partition("_")
    return f"{NAMES[brain]}, {NAMES[kind]}"


def _pm(x: float) -> str:
    return f"{x:+.1f}".replace("-", "−")


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def tables(summary: dict, beside: dict) -> dict[str, str]:
    """The read-out's tables for this pass, as markdown, from the stored summary and the figures beside it."""
    arms = [a for a in ORDER if a in summary["arms"]] + ["cl_random", "reflex"]
    t = {}
    lines = ["| Arm | Mean tics | Each replicate | Tics stepped | Warned tics: stepped away | stepped toward | Aim |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for a in arms:
        aw = beside["away"][a]
        lines.append(f"| {name(a)} | {summary['arms'][a]['mean']:.1f} | {', '.join(f'{v:.1f}' for v in beside['per_replicate'][a].values())} "
                     f"| {_pct(beside['stepped'][a]['share'])} | {_pct(aw['away_share'])} | {_pct(aw['toward_share'])} "
                     f"| {'none' if aw['aim'] is None else _pct(aw['aim'])} |")
    t["arms"] = "\n".join(lines)
    by = {(x["test"], x["first"]): x for x in summary["tests"]}
    lines = ["| Trained brain | L1: rise over training | L2: against learning off | L3: against sides scrambled | L4: against the random source |",
             "|---|---|---|---|---|"]

    def cell(x, key):
        return "not run" if x is None else f"{_pm(x[key])} ({_pm(x['ci_low'])} to {_pm(x['ci_high'])}), {x['verdict']}"

    for a in summary["said"]:
        lines.append(f"| {name(a)} | {cell(by[('L1', a)], 'change')} | {cell(by[('L2', a)], 'mean_difference')} "
                     f"| {cell(by.get(('L3', a)), 'mean_difference')} | {cell(by[('L4', a)], 'mean_difference')} |")
    t["tests"] = "\n".join(lines)
    lines = ["| Trained brain | Summed strength out of the stimulated neurons, end / start | Plastic connections ended at zero | at the ceiling |",
             "|---|---|---|---|"]
    for a in summary["said"]:
        w = [v for k, v in beside["weights"].items() if k.rsplit(".", 1)[0] == a]
        lines.append(f"| {name(a)} | {', '.join(f'{v['input_strength_left']:.2f}' for v in w)} "
                     f"| {', '.join(f'{100 * v['share_at_zero']:.1f}%' for v in w)} | {', '.join(f'{100 * v['share_at_ceiling']:.1f}%' for v in w)} |")
    t["weights"] = "\n".join(lines)
    lines = ["| Trained brain | Replicate | L1: rise over training | L2: against learning off | L3: against each scrambled twin | Steps left, right | Aim |",
             "|---|---|---|---|---|---|---:|"]
    for a in ORDER:
        for rep, o in beside["each"].get(a, {}).items():
            if len(beside["each"][a]) < 2:
                continue
            st, aw = beside["stepped"][a]["each"][rep], beside["away"][a]["each"][rep]
            l3 = "; ".join(cell(x, "mean_difference") for x in o["L3"].values()) if "L3" in o else "not run"
            lines.append(f"| {name(a)} | {int(rep) + 1} | {cell(o.get('L1'), 'change')} | {cell(o.get('L2'), 'mean_difference')} | {l3} "
                         f"| {st['left']:,}, {st['right']:,} | {'none' if aw['aim'] is None else _pct(aw['aim'])} |")
    t["each"] = "\n".join(lines)
    return t


def main(argv: list[str] | None = None) -> int:
    args = [Path(a) for a in (argv or sys.argv[1:])]
    rows = [json.loads(line) for line in args[0].read_text().splitlines()]
    from .analyse_learning import weight_changes
    from .learn import PASS3

    out = dict(per_replicate=per_replicate(rows), stepped=stepped(rows), each=each_replicate(rows), weights=weight_changes(args[1], list(PASS3)),
               away=away(args[1] / "traces"))
    args[2].write_text(json.dumps(out, indent=1) + "\n")
    if len(args) > 3:
        chart(rows, args[3])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
