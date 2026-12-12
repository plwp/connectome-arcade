"""Score the Pong sessions as registered (dives/2026-dishbrain-pong/README.md, section 7).

Reads findings/data/sessions.jsonl; writes findings/data/summary.json and findings/charts/*.png.

The paper's measures, per session and per window (T1: rallies that ended in minutes 0 to 5; T2: after):
average rally length (hits a rally), aces (share of rallies with no hit) and long rallies (share with three
hits or more). A session's gain is its T2 rally length minus its T1 rally length. Every comparison is a mean
over sessions with a 95% interval from 10,000 bootstrap resamples of the sessions.

Run: uv run --extra fly python -m dives.pong.analyse dives/2026-dishbrain-pong [archive root]
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .game import TICS_PER_SECOND
from .session import SESSION_TICS

T1_END_TIC = 5 * 60 * TICS_PER_SECOND
LONG_RALLY = 3
BOOTSTRAPS, BOOT_SEED = 10_000, 2227
MAX_DROPPED_SHARE = 0.2      # a comparison with more of its sessions unscorable than this is not scored
# The paper's own figures (Table S2), for the comparison of sizes.
PAPER = {"human cells": (0.674, 1.129), "mouse cells": (0.780, 1.020), "media only": (0.900, 0.872),
         "their in-silico control": (0.832, 0.801), "rest": (0.765, 0.815)}


def _window(rallies: list[list[int]]) -> dict:
    hits = [h for _, h in rallies]
    if not hits:
        return dict(rallies=0, rally_length=math.nan, aces=math.nan, long=math.nan)
    return dict(rallies=len(hits), rally_length=float(np.mean(hits)), aces=float(np.mean([h == 0 for h in hits])),
                long=float(np.mean([h >= LONG_RALLY for h in hits])))


def _hit_rate(row: dict, lo: int, hi: int) -> float:
    """Hits as a share of the ball's arrivals at the paddle's wall in (lo, hi], each counted when it happened."""
    hits = sum(lo < t <= hi for t in row["hit_tics"])
    misses = sum(lo < r[0] <= hi for r in row["rallies"])
    return hits / (hits + misses) if hits + misses else math.nan


def measures(row: dict) -> dict:
    t1 = _window([r for r in row["rallies"] if r[0] <= T1_END_TIC])
    t2 = _window([r for r in row["rallies"] if r[0] > T1_END_TIC])
    t1["hit_rate"] = _hit_rate(row, 0, T1_END_TIC)
    t2["hit_rate"] = _hit_rate(row, T1_END_TIC, row["tics"])
    return dict(t1=t1, t2=t2, gain=t2["rally_length"] - t1["rally_length"],
                hit_rate_gain=t2["hit_rate"] - t1["hit_rate"])


def difference(d) -> dict:
    """Mean of per-session values (differences) with a bootstrap interval and the verdict word."""
    d = np.asarray(d, float)
    dropped = int(np.isnan(d).sum())
    d = d[~np.isnan(d)]
    if len(d) < 2 or dropped > MAX_DROPPED_SHARE * (len(d) + dropped):
        return dict(mean=None, ci_low=None, ci_high=None, verdict="not scorable", n=len(d), dropped=dropped)
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, len(d), size=(BOOTSTRAPS, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    verdict = "higher" if lo > 0 else "lower" if hi < 0 else "no difference shown"
    return dict(mean=round(float(d.mean()), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4),
                verdict=verdict, n=len(d), dropped=dropped, sessions_above_zero=int((d > 0).sum()))


def hedges_g(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    sd = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    if sd == 0:
        return math.nan
    return float((a.mean() - b.mean()) / sd * (1 - 3 / (4 * (len(a) + len(b)) - 9)))


# name, first condition, second condition (None: against zero), what is compared
TESTS = (("L1", "stim", None, "gain"), ("L2", "stim", "frozen", "gain"),
         ("L1_hit_rate", "stim", None, "hit_rate_gain"), ("L2_hit_rate", "stim", "frozen", "hit_rate_gain"),
         ("F1_hit_rate", "stim", "silent", "hit_rate_gain"), ("F2_hit_rate", "stim", "nofb", "hit_rate_gain"),
         ("F3_hit_rate", "silent", "nofb", "hit_rate_gain"),
         ("F1", "stim", "silent", "gain"), ("F2", "stim", "nofb", "gain"), ("F3", "silent", "nofb", "gain"),
         ("level_vs_frozen", "stim", "frozen", "t2"), ("level_vs_rest", "stim", "rest", "t2"),
         ("silent_gain", "silent", None, "gain"), ("nofb_gain", "nofb", None, "gain"),
         ("frozen_gain", "frozen", None, "gain"), ("rest_gain", "rest", None, "gain"),
         ("swap_gain", "swap", None, "gain"), ("swap_vs_stim", "swap", "stim", "gain"),
         ("reward_gain", "reward", None, "gain"), ("reward_vs_frozen", "reward", "frozen", "gain"))


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise(rows: list[dict]) -> dict:
    groups: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        cell = groups[f"{r['brain']}.{r['config']}"][r["condition"]]
        if r["seed"] in cell:
            raise ValueError(f"duplicate session {r['brain']} {r['config']} {r['condition']} {r['seed']}")
        cell[r["seed"]] = measures(r)
    out: dict = {"brains": {}}
    for name, conds in sorted(groups.items()):
        seeds = sorted(next(iter(conds.values())))
        for c, cell in conds.items():
            if sorted(cell) != seeds:
                raise ValueError(f"{name} {c}: seeds differ from the group's first condition")

        def values(cond, what):
            if what in ("gain", "hit_rate_gain"):
                return np.array([conds[cond][s][what] for s in seeds])
            return np.array([conds[cond][s][what]["rally_length"] for s in seeds])

        b: dict = {"sessions": len(seeds), "seeds": [seeds[0], seeds[-1]], "conditions": {}, "tests": {}}
        for c in conds:
            cell = [conds[c][s] for s in seeds]
            b["conditions"][c] = {
                **{f"{w}_{k}": _mean([m[w][k] for m in cell]) for w in ("t1", "t2")
                   for k in ("rally_length", "aces", "long", "hit_rate")},
                "rallies_a_session": round(float(np.mean([m["t1"]["rallies"] + m["t2"]["rallies"] for m in cell])), 1),
                "gain": difference(values(c, "gain")), "hit_rate_gain": difference(values(c, "hit_rate_gain"))}
        for test, first, second, what in TESTS:
            if first not in conds or (second and second not in conds):
                continue
            d = values(first, what) - (values(second, what) if second else 0.0)
            b["tests"][test] = difference(d)
            if second and what == "t2":
                b["tests"][test]["hedges_g"] = _round(hedges_g(values(first, what), values(second, what)))
        t = b["tests"]
        if "L1" in t and "L2" in t:
            b["learns"] = all(t[k]["verdict"] == "higher" for k in ("L1", "L2", "L2_hit_rate"))
        if all(k in t for k in ("F1", "F2", "F3")):
            b["ordering_as_paper"] = all(t[k]["verdict"] == "higher" for k in ("F1", "F2", "F3"))
            b["responds_to_feedback"] = all(t[k]["verdict"] == "higher" for k in ("F1", "F1_hit_rate"))
        out["brains"][name] = b
    out["paper"] = {k: dict(t1=a, t2=b, gain=round(b - a, 3)) for k, (a, b) in PAPER.items()}
    return out


def _round(x: float):
    return None if x is None or math.isnan(x) else round(float(x), 4)


def _mean(xs) -> float | None:
    xs = np.asarray(xs, float)
    xs = xs[~np.isnan(xs)]
    return _round(float(xs.mean())) if len(xs) else None


def time_course(row: dict, slices: int = 8) -> list[float]:
    """The hit rate in equal slices of the session (eight slices of a full session are 2.5 minutes each)."""
    edges = np.linspace(0, row["tics"], slices + 1)
    return [_hit_rate(row, lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]


LABEL = {"culture.straight": "Simulated culture", "worm.straight": "Worm model", "worm.swapped": "Worm model, motor sides swapped",
         "fly.straight": "Fly model", "fly.swapped": "Fly model, motor sides swapped", "still.straight": "Paddle never moves",
         "noise.straight": "Paddle moved by noise", "tracker.straight": "Paddle follows the ball",
         "cl_random.straight": "Cortical Labs random source"}
CONDITION = {"stim": "full feedback", "silent": "silent after a miss", "nofb": "no feedback", "rest": "no game input",
             "frozen": "learning off", "swap": "feedback swapped", "reward": "reward rule"}
HUE = {"stim": "#0072B2", "frozen": "#8a8580", "silent": "#C46A00", "nofb": "#009E73", "rest": "#CC79A7",
       "swap": "#56B4E9", "reward": "#7a5fa8"}
TEST_LABEL = {"L1": "L1 rise under full feedback", "L2": "L2 full feedback - learning off", "F1": "F1 full - silent",
              "F2": "F2 full - no feedback", "F3": "F3 silent - no feedback"}


def charts(rows: list[dict], summary: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dives.fly_doom.analyse import BG, INK, INK2, _style

    out.mkdir(parents=True, exist_ok=True)
    brains = summary["brains"]
    with_tests = [g for g in brains if "L2" in brains[g]["tests"]]

    # 1. rally length in the two windows, every brain and condition, beside the paper's table
    lines = [(f"Paper: {k}", v["t1"], v["t2"], INK2) for k, v in summary["paper"].items()]
    for g, b in brains.items():
        for c, v in b["conditions"].items():
            if v["t1_rally_length"] is not None and v["t2_rally_length"] is not None and g != "tracker.straight":
                name = LABEL.get(g, g) + (f": {CONDITION[c]}" if len(b["conditions"]) > 1 else "")
                lines.append((name, v["t1_rally_length"], v["t2_rally_length"], HUE[c] if g in with_tests else INK2))
    fig, ax = plt.subplots(figsize=(9.6, 0.3 * len(lines) + 1.6), facecolor=BG)
    _style(ax)
    for i, (name, t1, t2, colour) in enumerate(reversed(lines)):
        ax.plot([t1, t2], [i, i], color=colour, linewidth=2, solid_capstyle="round")
        ax.scatter([t1], [i], s=42, facecolors=BG, edgecolors=colour, linewidths=1.6, zorder=3)
        ax.scatter([t2], [i], s=42, color=colour, zorder=3)
    ax.set_yticks(range(len(lines)), [n for n, *_ in reversed(lines)], fontsize=8.5)
    ax.set_xlabel("Average hits a rally: open dot = minutes 0 to 5, filled dot = minutes 6 to 20", fontsize=9)
    ax.set_title("Rally length early and late in a session, beside the paper's own table", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "rally_length.png", dpi=160, facecolor=BG)
    plt.close(fig)

    # 2. the registered tests, on the paper's measure and on the hit rate
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.3 * 5 * max(len(with_tests), 1) + 1.8), facecolor=BG, sharey=True)
    for ax, suffix, unit in ((axes[0], "", "hits a rally"), (axes[1], "_hit_rate", "share of balls returned")):
        _style(ax)
        labels, i = [], 0
        for g in reversed(with_tests):
            for t in reversed(list(TEST_LABEL)):
                r = brains[g]["tests"].get(t + suffix)
                if r and r["mean"] is not None:
                    colour = {"higher": "#0072B2", "lower": "#C46A00"}.get(r["verdict"], "#8a8580")
                    ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=INK, linewidth=2, solid_capstyle="round")
                    ax.scatter([r["mean"]], [i], s=46, color=colour, edgecolors=INK, linewidths=0.8, zorder=3)
                labels.append(f"{LABEL.get(g, g)}  {TEST_LABEL[t]}")
                i += 1
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_xlabel(f"Difference in the late-minus-early change, {unit}\n(95% interval; right of the line = as the paper found)",
                      fontsize=9)
    axes[0].set_title("The registered tests: the paper's measure (left) and the hit rate (right)", loc="left", fontsize=11,
                      color=INK)
    fig.tight_layout()
    fig.savefig(out / "tests.png", dpi=160, facecolor=BG)
    plt.close(fig)

    # 3. the hit rate through the session
    groups = with_tests or list(brains)
    fig, axes = plt.subplots(1, len(groups), figsize=(4.4 * len(groups), 3.8), facecolor=BG, sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        _style(ax)
        for c in brains[g]["conditions"]:
            mine = [r for r in rows if f"{r['brain']}.{r['config']}" == g and r["condition"] == c]
            course = np.array([time_course(r) for r in mine])
            keep = ~np.isnan(course).all(axis=0)
            x = (np.arange(course.shape[1]) + 0.5) * mine[0]["tics"] / course.shape[1] / (60 * TICS_PER_SECOND)
            ax.plot(x[keep], np.nanmean(course[:, keep], axis=0), color=HUE[c], linewidth=2, label=CONDITION[c])
        ax.set_title(LABEL.get(g, g), loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("Minutes into the session", fontsize=8.5)
    axes[0][0].set_ylabel("Share of balls returned", fontsize=8.5)
    axes[0][0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("The hit rate through a session, by condition (mean over sessions)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "time_course.png", dpi=160, facecolor=BG)
    plt.close(fig)


def _wiring(brain: str, seed: int):
    """Senders and receivers of a brain's plastic connections, and the neurons at its sensory and motor sites."""
    from dives.spiking import brains

    from .maps import layout_of

    b = brains.build(brain, "real", seed if brain == "culture" else 0, "off", layout="pong")
    lay = layout_of(brain, "straight")
    sites = {c for site in lay.sites for c in (site if isinstance(site, tuple) else (site,))}
    cells = lambda chans: {int(n) for c in chans for n in b.pools.get(c, ())}  # noqa: E731
    return b.net.p_pre, b.net.p_post, cells(sites), cells(lay.up + lay.down)


def weight_changes(root: Path, rows: list[dict], wiring=_wiring) -> dict:
    """For each learning session, its end-of-session connections against the same brain's with learning off:
    mean size of the change, and how much summed strength is left on the connections out of the sensory
    neurons and into the motor neurons (1 = unchanged). The check that feedback does not wear away the
    pathway the game's input arrives on."""
    built, out = {}, defaultdict(lambda: defaultdict(list))
    for r in rows:
        stem = f"{r['brain']}.{r['config']}.{{}}.s{r['seed']}.npy"
        end, start = (root / "weights" / stem.format(c) for c in (r["condition"], "frozen"))
        if r["condition"] == "frozen" or not end.exists() or not start.exists():
            continue
        key = (r["brain"], r["seed"] if r["brain"] == "culture" else 0)
        if key not in built:
            pre, post, sensory, motor = wiring(*key)
            built[key] = (np.isin(pre, list(sensory)), np.isin(post, list(motor)))
        first, last = built[key]
        w, w0 = np.load(end).astype(float), np.load(start).astype(float)
        out[f"{r['brain']}.{r['config']}"][r["condition"]].append(
            (np.abs(w - w0).mean() / w0.mean(), w[first].sum() / w0[first].sum(), w[last].sum() / w0[last].sum()))
    return {g: {c: dict(sessions=len(v), mean_abs_change=round(float(np.mean([x[0] for x in v])), 4),
                        sensory_strength_left=round(float(np.mean([x[1] for x in v])), 4),
                        motor_strength_left=round(float(np.mean([x[2] for x in v])), 4)) for c, v in cs.items()}
            for g, cs in out.items()}


def files_of(dive: Path, which: int) -> tuple[Path, Path, Path]:
    """(sessions, summary, charts folder) for the first pass or the second (README, amendment A1)."""
    if which not in (1, 2):
        raise ValueError(f"no such pass: {which}")
    data, tag = dive / "findings" / "data", "" if which == 1 else "_pass2"
    return data / f"sessions{tag}.jsonl", data / f"summary{tag}.json", dive / "findings" / ("charts" if which == 1 else "charts/pass2")


GAME_CHECK_SEEDS = range(201, 221)
GAME_CHECK_LONG = (0.008, 0.025)


def game_check(rows: list[dict], seeds=GAME_CHECK_SEEDS) -> dict:
    """Amendment A1.5: is the second pass's game the paper's for a player with no brain? Read from the 20
    registered `noise` sessions under `stim`: the share of rallies with five hits or more must lie between
    0.8% and 2.5%, and their gain must be neither higher nor lower than zero."""
    got = {r["seed"]: r for r in rows if r["brain"] == "noise" and r["condition"] == "stim" and r.get("rules", 1) == 2
           and r["seed"] in seeds and r.get("tics", SESSION_TICS) == SESSION_TICS}
    missing = sorted(set(seeds) - set(got))
    if missing:
        return dict(passed=False, why=f"noise sessions not played yet: seeds {missing}")
    hits = [h for r in got.values() for _, h in r["rallies"]]
    long = float(np.mean([h >= 5 for h in hits]))
    gain = difference([measures(r)["gain"] for r in got.values()])
    ok = GAME_CHECK_LONG[0] <= long <= GAME_CHECK_LONG[1] and gain["verdict"] == "no difference shown"
    return dict(passed=bool(ok), rallies=len(hits), five_or_more=round(long, 4), gain=gain,
                why="" if ok else "the noise player does not play as the paper's no-cells control did")


def check_pass(rows: list[dict], which: int) -> None:
    """A pass is scored from sessions played under its own game and nothing else."""
    wrong = sorted({r.get("rules", 1) for r in rows} - {which})
    if wrong:
        raise ValueError(f"pass {which} cannot be scored from sessions played under rules {wrong}")


def main(argv: list[str] | None = None) -> int:
    """`analyse <dive> [<where the saved connections are> [2]]`: a trailing 2 scores the second pass."""
    args = argv or sys.argv[1:]
    dive = Path(args[0])
    which = int(args[2]) if len(args) > 2 else 1
    sessions, out, chart_dir = files_of(dive, which)
    rows = load(sessions)
    check_pass(rows, which)
    summary = summarise(rows)
    summary["pass"] = which
    if which == 2:
        summary["game_check"] = game_check(rows)
    if len(args) > 1:                                    # the archive root, where the saved connections are
        summary["weights"] = weight_changes(Path(args[1]), rows)
    chart_dir.mkdir(parents=True, exist_ok=True)
    charts(rows, summary, chart_dir)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    for name, b in summary["brains"].items():
        print(name, "sessions", b["sessions"], {k: (v["mean"], v["verdict"]) for k, v in b["tests"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
