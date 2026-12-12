"""What the fly model "says": which neurons leaving the brain fire when one sense is poked.

Exploration, 10 December 2026 (findings/moreau.md). Not a registered run. The model has no words. What
leaves it is the firing of its descending neurons, the 1,299 cells whose fibres run down to the body. So a
question here is one named kind of sensory cell on the left side fired at random (RATE_HZ each for
ASK_MS), and the answer is how often each type of descending neuron fired, left and right. A language
model can put an answer into English only where somebody has shown what a descending neuron does; WORDS
lists the few we lean on, and every other type is a word with no translation.

    uv run --extra fly python -m dives.fly_doom.speak --out answers.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import dream as R
from . import eye as E

RATE_HZ, ASK_MS, SEEDS = 100, 300, (0, 1)
# the question, and the sensory cell types fired for it (FlyWire names)
QUESTIONS = {
    "carbon dioxide": ("ORN_V",), "male pheromone": ("ORN_DA1",), "mould smell": ("ORN_DA2",), "vinegar": ("ORN_DM1",),
    "dry air": ("HRN_VP4",), "sound": ("JO-A", "JO-B"), "touch on the eye": ("BM_InOm",),
    "taste bristles": ("BM_Taste",), "taste pegs": ("TPMN",), "light on the ocelli": ("ocellar retinula cell",),
    "something looming": ("LPLC2", "LC4"),
}
SMELLS = ("carbon dioxide", "male pheromone", "mould smell", "vinegar")
# descending types somebody has tied to an act (each a published claim about the animal, not about this model)
WORDS = {"DNp01": "jump (the giant fibre: escape take-off)", "DNa02": "turn while walking", "DNa01": "turn while walking",
         "DNp09": "freeze, or run", "DNp07": "put the legs out to land", "DNp10": "put the legs out to land",
         "oviDNa_a": "lay an egg", "oviDNa_b": "lay an egg", "oviDNb": "lay an egg"}


def ask(net, cells: np.ndarray, seed: int = 0) -> np.ndarray:
    """Every neuron's spike count while `cells` are fired; the fired cells' own are left out."""
    count = np.bincount(R.drive(net, cells, RATE_HZ, ASK_MS, seed), minlength=net.n)
    count[cells] = 0
    return count


def answer(count: np.ndarray, kind: np.ndarray, side: np.ndarray, out: np.ndarray) -> dict:
    """The answer in the `out` cells (the descending neurons): spikes by type, left and right, most first."""
    types: dict[str, list[int]] = {}
    for i in np.flatnonzero(count[out] > 0):
        cell = out[i]
        types.setdefault(str(kind[cell]) or "unnamed", [0, 0])[0 if side[cell] == "left" else 1] += int(count[cell])
    order = sorted(types, key=lambda t: (-sum(types[t]), t))
    return dict(fired=int((count > 0).sum()), out_fired=int((count[out] > 0).sum()), spikes=int(count[out].sum()),
                types={t: types[t] for t in order}, words={t: WORDS[t] for t in order if t in WORDS})


def alike(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two answers are: 1 the same cells in the same proportions, 0 no cell in common."""
    size = float(np.linalg.norm(a) * np.linalg.norm(b))
    return round(float(a @ b) / size, 4) if size else 0.0


def interview(net, kind: np.ndarray, side: np.ndarray, out: np.ndarray) -> dict:
    asked, raw = {}, {}
    for name, types in QUESTIONS.items():
        cells = np.flatnonzero(np.isin(kind, types) & (side == "left"))
        counts = [ask(net, cells, seed) for seed in SEEDS]
        raw[name] = [c[out].astype(float) for c in counts]
        asked[name] = dict(cells=int(len(cells)), **answer(counts[0], kind, side, out),
                           same_again=alike(raw[name][0], raw[name][1]))
    names = list(QUESTIONS)
    return dict(answers=asked, alike={a: {b: alike(raw[a][0], raw[b][1]) for b in names} for a in names})


def main(argv: list[str] | None = None) -> int:
    from . import connectome as C
    from . import eye_play as Y
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    con, kind, side, _ = E._table()
    ann = C.load_annotations()
    out = np.flatnonzero([ann.get(int(r), {}).get("super_class", "") == "descending" for r in con.root_ids])
    result = dict(rate_hz=RATE_HZ, ms=ASK_MS, descending=int(len(out)))
    for wiring in ("fly", "shuffled"):
        result[wiring] = interview(Y.network(wiring), kind, side, out)
        for name, a in result[wiring]["answers"].items():
            print(f"{wiring:9s}{name:22s}{a['cells']:5d} cells  {a['fired']:6d} fired  {a['out_fired']:4d} descending  "
                  f"{list(a['types'])[:4]}  {list(a['words'])}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
