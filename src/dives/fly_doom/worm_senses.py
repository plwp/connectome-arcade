"""Four senses read inside the worm model: for each, how hard the cells its sensory neurons connect to are firing.

Exploration, 11 December 2026 (findings/moreau.md, section 5). Not a registered run. SENSES names the
sensory neurons of four senses. For each sense, every other cell is weighed by how many chemical synapses
it receives from that sense's sensory neurons in the real worm's wiring (`weights`); the poked cells of any
question are left out, so a poke is never read back directly. A sense's `drive` after a poke is the
weighted mean firing rate of those cells over FULL_HZ, held to 1 at most. The weights come from the real
wiring and are part of the rig: a shuffled worm is read through the same weights.

Pain is not one of the four, by Pat's decision (11 December 2026): this worm is to be shown to the public
to poke, and it is not to be given a way to say it hurts. The two harsh-touch pokes are read as touch.

Nothing here keeps the senses apart except the worm's wiring. Where two senses' neurons connect to the
same cells, a poke of one drives both.

    uv run --extra fly python -m dives.fly_doom.worm_senses --out worm_senses.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import worm_says as W

SENSES = {"smell": ("AWAL", "AWAR", "AWCL", "AWCR", "AWBL", "AWBR"), "taste": ("ASEL", "ASER"), "warmth": ("AFDL", "AFDR"),
          "touch": ("ALML", "ALMR", "AVM", "PLML", "PLMR", "FLPL", "FLPR")}
MEANT = {"harsh touch (ASH)": "touch", "touch on the nose (FLP)": "touch", "gentle touch at the front (ALM, AVM)": "touch",
         "gentle touch at the back (PLM)": "touch", "harsh touch on the body (PVD)": "touch", "a good smell (AWA, AWC)": "smell",
         "a bad smell (AWB)": "smell", "salt (ASE)": "taste", "warmth (AFD)": "warmth", "carbon dioxide (BAG)": None}


def weights(names: list[str], pre, post, count, chemical, left_out: set[str]) -> np.ndarray:
    """One row a sense, one column a cell: the share of the sense's chemical synapses onto cells not left out that land on that cell."""
    index = {n: i for i, n in enumerate(names)}
    out = np.zeros((len(SENSES), len(names)))
    for s, cells in enumerate(SENSES.values()):
        own = {index[c] for c in cells if c in index}
        for a, b, c, ch in zip(pre, post, count, chemical):
            if ch and int(a) in own and names[int(b)] not in left_out:
                out[s, int(b)] += abs(float(c))
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1)


def drives(count: np.ndarray, weigh: np.ndarray) -> list[float]:
    return [round(float(min(1.0, (weigh[s] @ count) / (W.ASK_MS / 1000) / W.FULL_HZ)), 3) for s in range(len(weigh))]


def interview(net, names: list[str], hz: float, weigh: np.ndarray) -> dict:
    index = {n: i for i, n in enumerate(names)}
    back, on = W.motor(names, W.BACK), W.motor(names, W.ON)
    out = {}
    for q, cells in W.QUESTIONS.items():
        counts = [W.ask(net, np.array([index[c] for c in cells]), hz, seed) for seed in W.SEEDS]
        each = np.array([drives(c, weigh) for c in counts])
        out[q] = dict(lean=round(float(np.mean([W.answer(c, back, on)["lean"] for c in counts])), 3),
                      drive={s: round(float(each[:, k].mean()), 3) for k, s in enumerate(SENSES)})
    return out


def main(argv: list[str] | None = None) -> int:
    from dives.spiking import wormdata
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    worm = wormdata.load()
    names = list(worm.names)
    left_out = {c for cells in W.QUESTIONS.values() for c in cells} | {c for cells in SENSES.values() for c in cells}
    weigh = weights(names, worm.pre, worm.post, worm.signed_count, worm.chemical, left_out)
    heaviest = {s: [(names[i], round(float(weigh[k, i]), 3)) for i in np.argsort(-weigh[k])[:6]] for k, s in enumerate(SENSES)}
    result: dict = dict(senses={s: list(c) for s, c in SENSES.items()}, meant=MEANT, heaviest=heaviest, ms=W.ASK_MS, full_hz=W.FULL_HZ,
                        draws=len(W.SEEDS), rates={})
    nets = [W.network(worm)] + [W.network(worm, k) for k in range(W.SHUFFLES)]
    for hz in W.RATES_HZ:
        talks = [interview(net, names, hz, weigh) for net in nets]
        result["rates"][str(hz)] = dict(real=talks[0], shuffled=talks[1:])
        print(f"{hz} Hz" + " " * 36 + "  lean  " + "  ".join(f"{s:>6s}" for s in SENSES) + "   shuffled worms driving the meant sense as hard", flush=True)
        for q, a in talks[0].items():
            m = MEANT[q]
            far = "" if m is None else f"{sum(s[q]['drive'][m] >= a['drive'][m] and s[q]['drive'][m] > 0 for s in talks[1:])} of {len(talks) - 1}"
            print(f"  {q:38s} {a['lean']:+.2f}  " + "  ".join(f"{a['drive'][s]:6.2f}" for s in SENSES) + f"   {far}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
