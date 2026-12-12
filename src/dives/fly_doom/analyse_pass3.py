"""Score the third learning pass by the rules in README amendment 8 (A8.3). Written before the pass ran.

Reads the job's rows (`train_job --out`): training games, matched learning-off baselines, scored games of
every arm on seeds 1 to 50, five replays of Cortical Labs' random source and one of the reflex.

Run: uv run --extra fly python -m dives.fly_doom.analyse_pass3 <rows.jsonl> <summary.json>
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyse import paired
from .analyse_learning import paired_by_session, rise, scores
from .learn import ARMS, PASS3, frozen_arm, train_seeds
from .train_job import DRAWS

SEEDS = 50
WAYS = (("reward3", "reward, punishment sparing the input"), ("dish3", "DishBrain protocol"))
BRAINS = ("fly", "worm", "culture", "generic")      # generic is reported beside the three, as in amendment 3


def load(path: Path) -> tuple[dict, dict, dict]:
    """(scored games: arm -> seed -> rows, one a replicate or draw; training rows; matched baseline rows)."""
    per = defaultdict(lambda: defaultdict(list))
    train, matched = defaultdict(list), defaultdict(list)
    seen = set()
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = (r["arm"], r["phase"], r["rep"], r["seed"])
        if key in seen:
            raise ValueError(f"duplicate game {key}")
        seen.add(key)
        if r["phase"] in ("test", "relog"):
            per[r["arm"]][r["seed"]].append(r)
        elif r["phase"] == "train":
            train[r["arm"]].append(r)
        elif r["phase"] == "matched":
            matched[r["arm"]].append(r)
    return per, train, matched


def complete(per: dict, train: dict, matched: dict) -> list[str]:
    """What differs from the registered budget; scoring refuses a pass that is not exactly it. Games are
    checked by what they are (replicate and seed), not by how many there are."""
    missing = []
    for arm, spec in PASS3.items():
        want = sorted((rep, seed) for rep in range(spec["replicates"]) for seed in train_seeds(arm, rep))
        for name, rows in (("training", train), ("matched baseline", matched)):
            got = sorted((r["rep"], r["seed"]) for r in rows.get(arm, []))
            if len(got) != len(want):
                missing.append(f"{arm}: {len(got)} of {len(want)} {name} games")
            elif got != want:
                missing.append(f"{arm}: {name} games are not the registered replicates and seeds")
    expect = {arm: ARMS[arm]["replicates"] for arm in [*PASS3, *{frozen_arm(a) for a in PASS3}]}
    expect.update(cl_random=DRAWS, reflex=1)
    seeds = set(range(1, SEEDS + 1))
    for arm, reps in expect.items():
        got = per.get(arm, {})
        if set(got) != seeds or any(sorted(r["rep"] for r in v) != list(range(reps)) for v in got.values()):
            missing.append(f"{arm}: scored games are not seeds 1 to {SEEDS} by {reps}")
    return missing


def summarise(per: dict, train: dict, matched: dict) -> dict:
    missing = complete(per, train, matched)
    if missing:
        raise ValueError("the pass is not complete: " + "; ".join(missing))
    out: dict = dict(arms={}, tests=[], said={})
    for arm in sorted(per):
        rows = [r for seed in per[arm] for r in per[arm][seed]]
        s = scores(per, arm)
        out["arms"][arm] = dict(mean=round(float(s.mean()), 1), median=round(float(np.median(s)), 1),
                                replicates=len(next(iter(per[arm].values()))),
                                readout_spikes=sum(r.get("spikes_left", 0) + r.get("spikes_right", 0) for r in rows),
                                games_with_a_silent_readout=sum(
                                    1 for r in rows if "spikes_left" in r and r["spikes_left"] + r["spikes_right"] == 0))

    def test(name, question, a, b):
        t = dict(test=name, question=question, first=a, second=b, **paired(scores(per, a), scores(per, b)))
        out["tests"].append(t)
        return t

    for brain in BRAINS:
        for way, _ in WAYS:
            arm = f"{brain}_{way}"
            l1 = dict(test="L1", question="survival rises with training", first=arm,
                      second=f"{arm}, learning off, same sessions", **rise(train[arm], matched[arm]))
            out["tests"].append(l1)
            l2 = test("L2", "trained beats the same brain with learning off", arm, frozen_arm(arm))
            l2["resampling_sessions"] = paired_by_session(scores(per, arm), scores(per, frozen_arm(arm)))
            l3 = None
            twin = f"{brain}_lateral_{way}"
            if twin in PASS3:
                l3 = test("L3", "real wiring learns better than the same wiring with sides scrambled", arm, twin)
                out["tests"].append(dict(test="L1", question="survival rises with training", first=twin,
                                         second=f"{twin}, learning off, same sessions",
                                         **rise(train[twin], matched[twin])))
            l4 = test("L4", "trained beats Cortical Labs' random source, mean of five draws", arm, "cl_random")
            test("L5", "trained against the software reflex", arm, "reflex")
            if brain == "worm":
                test("G", "worm wiring against a random network of the same size, both trained", arm, f"generic_{way}")
            learns = l1["verdict"] == "rises" and l2["verdict"] == "higher"
            out["said"][arm] = dict(
                learns_to_survive_longer=learns,
                its_real_wiring_is_why=bool(learns and l3 and l3["verdict"] == "higher"),
                beats_the_random_source=l4["verdict"] == "higher",
                training_did_harm=l2["verdict"] == "lower")
        test("F", "learning off against Cortical Labs' random source, mean of five draws", f"{brain}_frozen", "cl_random")
    draws = defaultdict(list)
    for seed in per["cl_random"]:
        for r in per["cl_random"][seed]:
            draws[r["rep"]].append(r["survived"])
    out["cl_random_draws"] = {str(k): round(float(np.mean(v)), 1) for k, v in sorted(draws.items())}
    return out


def main(argv: list[str] | None = None) -> int:
    rows, dest = (Path(a) for a in (argv or sys.argv[1:])[:2])
    summary = summarise(*load(rows))
    dest.write_text(json.dumps(summary, indent=1) + "\n")
    for arm, said in summary["said"].items():
        print(arm, said)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
