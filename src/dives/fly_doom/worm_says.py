"""The worm model's side of wiring it into a language model: poke one sense, read what its muscles are told.

Exploration, 10 December 2026 (findings/moreau.md). Not a registered run. A question is one kind of sensory
neuron (both sides) fired at random for ASK_MS, gently (100 spikes a second each) and hard (200). The answer is read only at the motor neurons of
the body: the A type (VA, DA), which drive the worm backwards, and the B type (VB, DB), which drive it
forwards. `lean` is the one number handed to the language model (`worm_voice`): the A type's firing rate
less the B type's, over FULL_HZ; above 0 the worm is being told to back off, below 0 to go on. Each
question is asked len(SEEDS) times with fresh dice; the lean handed on is the mean over them.

The control is the same worm with every connection's target dealt out again at random (SHUFFLES of them).

    uv run --extra fly python -m dives.fly_doom.worm_says --out worm_says.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RATES_HZ, ASK_MS, STEPS_PER_MS, FULL_HZ = (100, 200), 500, 10, 100.0
SHUFFLES, SEEDS = 20, tuple(range(20))
TRIPPED_HZ = 5.0                 # a draw in which the two motor types together fire at least this fast has reached the muscles
QUESTIONS = {
    "harsh touch (ASH)": ("ASHL", "ASHR"), "touch on the nose (FLP)": ("FLPL", "FLPR"),
    "gentle touch at the front (ALM, AVM)": ("ALML", "ALMR", "AVM"), "gentle touch at the back (PLM)": ("PLML", "PLMR"),
    "harsh touch on the body (PVD)": ("PVDL", "PVDR"), "a good smell (AWA, AWC)": ("AWAL", "AWAR", "AWCL", "AWCR"),
    "a bad smell (AWB)": ("AWBL", "AWBR"), "salt (ASE)": ("ASEL", "ASER"), "warmth (AFD)": ("AFDL", "AFDR"),
    "carbon dioxide (BAG)": ("BAGL", "BAGR"),
}
BACK, ON = ("VA", "DA"), ("VB", "DB")


def motor(names: list[str], kinds: tuple[str, ...]) -> np.ndarray:
    """The body motor neurons of these types: VA1 to VA12 and so on."""
    return np.array([i for i, n in enumerate(names) if n[:2] in kinds and n[2:].isdigit()])


def ask(net, cells: np.ndarray, hz: float, seed: int = 0) -> np.ndarray:
    """Every neuron's spike count while `cells` are fired from rest; the fired cells' own are left out."""
    net.reset()
    rng = np.random.default_rng(seed)
    rested = net._rfc.copy()
    net.no_refractory(cells)
    count = np.zeros(net.n, dtype=np.int64)
    for _ in range(ASK_MS):
        fire = cells[rng.random(len(cells)) < hz / 1000]
        if len(fire):
            net.kick(fire)
        np.add.at(count, net.run(STEPS_PER_MS)[1], 1)
    net._rfc[:] = rested
    count[cells] = 0
    return count


def answer(count: np.ndarray, back: np.ndarray, on: np.ndarray) -> dict:
    hz = [float(count[cells].sum()) / len(cells) / (ASK_MS / 1000) for cells in (back, on)]
    return dict(fired=int((count > 0).sum()), back_hz=round(hz[0], 1), on_hz=round(hz[1], 1), lean=round((hz[0] - hz[1]) / FULL_HZ, 3))


def network(worm, shuffle: int | None = None):
    """The worm model; with `shuffle`, every connection keeps its sender and strength and gets a target at random."""
    from dives.spiking import brains
    from dives.spiking.engine import Network
    post = worm.post if shuffle is None else np.random.default_rng([1809, shuffle]).permutation(worm.post)
    return Network.from_edges(len(worm.names), worm.pre, post, worm.signed_count.astype(np.float32) * np.float32(brains.WORM_MV_PER_SYNAPSE),
                              plastic=(worm.signed_count > 0) & worm.chemical, plasticity=brains.RULES["off"], seed=0)


def interview(net, names: list[str], hz: float) -> dict:
    index = {n: i for i, n in enumerate(names)}
    back, on = motor(names, BACK), motor(names, ON)
    out = {}
    for q, cells in QUESTIONS.items():
        counts = [ask(net, np.array([index[c] for c in cells]), hz, seed) for seed in SEEDS]
        each = [answer(c, back, on) for c in counts]
        out[q] = dict({k: round(float(np.mean([a[k] for a in each])), 3) for k in ("fired", "back_hz", "on_hz", "lean")},
                      leans=[a["lean"] for a in each], tripped=sum(a["back_hz"] + a["on_hz"] >= TRIPPED_HZ for a in each),
                      back_more=sum(a["back_hz"] > a["on_hz"] for a in each if a["back_hz"] + a["on_hz"] >= TRIPPED_HZ),
                      counts=np.sum(counts, axis=0).tolist())
    return out


def main(argv: list[str] | None = None) -> int:
    from dives.spiking import wormdata
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    worm = wormdata.load()
    names = list(worm.names)
    result: dict = dict(names=names, ms=ASK_MS, full_hz=FULL_HZ, back=len(motor(names, BACK)), on=len(motor(names, ON)), rates={})
    nets = [network(worm)] + [network(worm, k) for k in range(SHUFFLES)]
    for hz in RATES_HZ:
        talks = [interview(net, names, hz) for net in nets]
        for talk in talks[1:]:                                      # every neuron's count is kept for the real worm only
            for a in talk.values():
                del a["counts"]
        result["rates"][str(hz)] = dict(real=talks[0], shuffled=talks[1:])
        for q, a in talks[0].items():
            others = [s[q]["lean"] for s in talks[1:]]
            print(f"{hz:4d} Hz  {q:38s} tripped {a['tripped']:2d}/{len(SEEDS)}  fired {a['fired']:6.1f}  back {a['back_hz']:6.1f} Hz  on {a['on_hz']:6.1f} Hz  lean {a['lean']:+.2f}   "
                  f"shuffled: median {np.median(others):+.2f}, {sum(o >= a['lean'] for o in others)} of {len(others)} lean back as far", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
