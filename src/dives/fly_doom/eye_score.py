"""Score the games played through the model's eyes (`eye_play`, `eye_learn`). Exploration; not a registered analysis.

Arms are compared game by game on the seeds they share, with the registered statistic (`analyse.paired`:
mean paired difference, 10,000 bootstrap resamples). Rows without a phase are games played frozen. Frozen
games on the training seeds are the yardstick for the training games.

    uv run --extra fly python -m dives.fly_doom.eye_score --rows a.jsonl b.jsonl --weights w.json --out eye_play.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .analyse import paired
from .eye_learn import ARMS, PUNISH

TRAIN_FROM = 6000             # seeds above this are training games
COMPARISONS = (("eyes", "still"), ("eyes", "eyes_shuffled"), ("eyes", "eyes_swapped"), ("eyes", "random"), ("eyes", "fly"),
               ("eyes", "fly_escape"), ("eyes", "fly_steer4"), ("eyes", "reflex"),
               ("fly_escape", "fly"), ("fly_escape", "fly_escape_swapped"), ("fly_escape", "still"), ("fly_escape", "random"),
               ("fly_escape", "fly_steer4"), ("fly_escape", "reflex"), ("eyes_swapped", "random"),
               ("eyes_rstdp", "eyes"), ("eyes_rstdp_sham", "eyes"), ("eyes_rstdp", "eyes_rstdp_sham"), ("eyes_stdp", "eyes"))
FROZEN = "eyes"


def load(paths, phase: str = "test") -> dict[str, dict[int, dict]]:
    """Rows of one phase by arm and seed. A row with no phase is a frozen game: phase "test"."""
    arms: dict[str, dict[int, dict]] = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if row.get("phase", "test") != phase:
                continue
            if row["seed"] in arms.setdefault(row["arm"], {}):
                raise ValueError(f"{row['arm']} seed {row['seed']} is there twice")
            arms[row["arm"]][row["seed"]] = row
    return arms


def _together(a: dict[int, dict], b: dict[int, dict], what: str):
    if sorted(a) != sorted(b):
        raise ValueError(f"{what}: seeds differ")
    seeds = sorted(a)
    return np.array([a[s]["survived"] for s in seeds]), np.array([b[s]["survived"] for s in seeds])


def score(arms: dict[str, dict[int, dict]], comparisons=COMPARISONS) -> dict:
    out: dict = {"arms": {}, "comparisons": []}
    for name in sorted(arms):
        rows = list(arms[name].values())
        v = np.array([r["survived"] for r in rows])
        out["arms"][name] = dict(games=len(v), mean=round(float(v.mean()), 1), median=float(np.median(v)), least=int(v.min()), most=int(v.max()),
                                 **{k: round(float(np.mean([r[k] for r in rows])), 1) for k in ("left", "stay", "right")})
    for first, second in comparisons:
        if first in arms and second in arms:
            out["comparisons"].append(dict(first=first, second=second, **paired(*_together(arms[first], arms[second], f"{first} and {second}"))))
    return out


def curve(trained: dict[int, dict], frozen: dict[int, dict]) -> dict:
    """Training games in the order played against the frozen brain's games on the same seeds."""
    a, b = _together(trained, frozen, "training and frozen games")
    d = (a - b).astype(float)
    third = len(d) // 3
    rows = [trained[s] for s in sorted(trained)]
    return dict(games=len(d), trained=a.tolist(), frozen=b.tolist(),
                thirds=[round(float(d[:third].mean()), 1), round(float(d[third:len(d) - third].mean()), 1), round(float(d[len(d) - third:].mean()), 1)],
                slope_per_game=round(float(np.polyfit(np.arange(len(d)), d, 1)[0]), 2),
                goods=sum(r["goods"] for r in rows), hits=sum(r["hits"] for r in rows),
                all=paired(a, b), last_third=paired(a[len(d) - third:], b[len(d) - third:]))


def given(name: str, training: dict[str, dict[int, dict]]) -> dict:
    """The pulses an arm was given in training. Its own outcomes, or (the control) those of the NEXT game of
    eyes_rstdp that fell before its own game ended, or none. A hit is PUNISH punishment pulses."""
    teach = ARMS[name]["teach"]
    own = sorted(training[name].values(), key=lambda r: r["game"])
    if [r["seed"] for r in own] != sorted(training[name]):
        raise ValueError(f"{name}: the training games were not played in seed order")
    if teach == "scaling":
        events = []
    elif teach == "own":
        events = [o for r in own for _, o in r["events"]]
    else:
        source = sorted(training["eyes_rstdp"].values(), key=lambda r: r["game"])
        if [r["seed"] for r in source] != [r["seed"] for r in own]:
            raise ValueError(f"{name}: not the games eyes_rstdp trained on")
        events = [o for k, r in enumerate(own) for t, o in source[(k + 1) % len(source)]["events"] if t < r["survived"]]
    return dict(rewards=sum(o > 0 for o in events), hits=sum(o < 0 for o in events), punishments=PUNISH * sum(o < 0 for o in events))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, nargs="+", required=True)
    ap.add_argument("--weights", type=Path, nargs="*", default=[], help="what training changed (eye_learn's .json beside the weights)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    frozen = load(args.rows)
    tested = {name: {s: r for s, r in rows.items() if s <= TRAIN_FROM} for name, rows in frozen.items()}
    tested = {name: rows for name, rows in tested.items() if rows}
    out = score(tested)
    seeds = sorted(tested[FROZEN])
    out = dict(test_seeds=[seeds[0], seeds[-1]], **out)
    yardstick = {s: r for s, r in frozen.get(FROZEN, {}).items() if s > TRAIN_FROM}
    training = load(args.rows, "train")
    if training:
        out["train_seeds"] = [min(yardstick), max(yardstick)]
        out["training"] = {name: dict(curve(rows, yardstick), given=given(name, training)) for name, rows in sorted(training.items())}
    weights = [json.loads(p.read_text()) for p in args.weights]
    if weights:
        out["weights"] = {w["arm"]: {k: v for k, v in w.items() if k != "arm"} for w in weights}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
