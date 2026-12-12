"""Four senses wired from inside the worm model into the language model, each to the direction the model has for it.

Exploration, 11 December 2026 (findings/moreau.md, section 5). Not a registered run. `worm_senses` gives,
for each of four senses, how hard the cells its sensory neurons connect to are firing. `worm_topics` gives
the language model's direction for each of the same four (found by having it write about each, no worm).
Here the push is `worm_voice`'s back-off direction times the lean, plus each sense's direction times its
drive. The four together are held to the size of a single full push, so that a poke that drives several
senses does not push harder than one that drives one. The language model is never told which sense was
poked: a sense reaches the text only through the cells its neurons connect to, and where the worm's wiring
runs two senses into the same cells, both reach it.

The text is scored by `worm_topics`'s word lists. Fixed before any text was drawn, at each poke:
  1. for each poke with a sense of its own, the text holds more of that sense's words than the text of
     any of 20 shuffled worms read through the same weights;
  2. pokes of smell, taste and warmth raise those three senses' words together and not touch's; pokes of
     touch do the reverse.

    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_voice4 --senses worm_senses.json --directions worm_topics.npy --out worm_voice4.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import worm_voice as V
from .worm_senses import MEANT, SENSES
from .worm_topics import TOPICS, rate

ASKED_HZ = ("100", "200")
KINDS = {"chemical": ("smell", "taste", "warmth"), "contact": ("touch",)}


def mix(drive: dict, axes: dict):
    """Each sense's direction times its drive, summed; scaled down to length 1 if longer. None if nothing is driven."""
    total = sum(axes[s] * drive[s] for s in SENSES)
    size = float((total @ total) ** 0.5)
    return None if size == 0 else (total / size if size > 1 else total)


def score(texts: list[str]) -> dict:
    each = {s: rate(texts, TOPICS[s][1]) for s in SENSES}
    return dict(V.score(texts), **each, **{k: round(sum(each[s] for s in group), 2) for k, group in KINDS.items()})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--senses", type=Path, required=True)
    ap.add_argument("--directions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rates = json.loads(args.senses.read_text())["rates"]
    voice, s = V.Voice(), V.STRENGTH
    torch = voice.torch
    rows = np.load(args.directions)
    axes = {name: torch.tensor(rows[list(TOPICS).index(name)], dtype=torch.float32) for name in SENSES}
    back = voice.axis.cpu().float()

    def write(a: dict, seed: int) -> dict:
        added = mix(a["drive"], axes)
        if added is None and a["lean"] == 0:
            return None
        push = back * a["lean"] + (0 if added is None else added)
        return score(voice.write(push * (s * voice.size), seed=seed))

    own = [score(voice.write(None, seed=k)) for k in range(len(rates[ASKED_HZ[0]]["shuffled"]) + 1)]
    kept = list(SENSES) + list(KINDS) + ["lean", "distinct"]
    result: dict = dict(model=V.MODEL, layer=V.LAYER, strength=s, samples=V.SAMPLES * len(V.ASKS),
                        own=[{k: o[k] for k in kept} for o in own], asked={})
    print("unpushed, highest of 21 draws:", {k: max(o[k] for o in own) for k in list(SENSES) + list(KINDS)}, flush=True)
    for hz in ASKED_HZ:
        talk, asked = rates[hz], {}
        for q, a in talk["real"].items():
            real = [write(a, seed) or own[0] for seed in V.REAL_SEEDS]
            shuffled = [write(w[q], k + 1) or own[k + 1] for k, w in enumerate(talk["shuffled"])]
            r = asked[q] = dict(worm_lean=a["lean"], worm_drive=a["drive"], meant=MEANT[q],
                                text={k: round(float(np.mean([x[k] for x in real])), 2) for k in kept},
                                draws={k: [x[k] for x in real] for k in list(SENSES) + list(KINDS)},
                                shuffled={k: [x[k] for x in shuffled] for k in list(SENSES) + list(KINDS)})
            r["as_far_by_chance"] = {k: sum(x[k] >= min(y[k] for y in real) for x in shuffled) for k in list(SENSES) + list(KINDS)}
            m = MEANT[q]
            print(f"{hz} {q:38s} " + " ".join(f"{k[:5]} {r['text'][k]:5.2f}" for k in SENSES) + f" | chem {r['text']['chemical']:5.2f} "
                  f"({r['as_far_by_chance']['chemical']:2d}) contact {r['text']['contact']:5.2f} ({r['as_far_by_chance']['contact']:2d}) | "
                  + ("" if m is None else f"{m}: {r['as_far_by_chance'][m]} of {len(shuffled)} shuffled as far; ") + f"distinct {r['text']['distinct']}",
                  flush=True)
        result["asked"][hz] = asked
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
