"""A second thing the worm model can say: whether its head is being told to move.

Exploration, 11 December 2026 (findings/moreau.md, section 5). Not a registered run. `worm_says` reads the
body motor neurons and hands the language model one number, the lean. This reads one more pool from the
same pokes: the head motor neurons SMD and RMD (ten cells), which bend the worm's head and steer it.
`turn` is their mean firing rate over FULL_HZ. It cannot be negative: it says how hard the head is driven,
not which way. The pokes, the dice and the shuffled worms are `worm_says`'s own, so the lean here is the
lean there.

    uv run --extra fly python -m dives.fly_doom.worm_turn --out worm_turn.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import worm_says as W

HEAD = ("SMD", "RMD")
KEPT = ("back_hz", "on_hz", "head_hz", "lean", "turn")


def head(names: list[str]) -> np.ndarray:
    """The head motor neurons that steer: SMDDL, SMDVR, RMDL and so on."""
    return np.array([i for i, n in enumerate(names) if n[:3] in HEAD])


def answer(count: np.ndarray, back: np.ndarray, on: np.ndarray, steer: np.ndarray) -> dict:
    hz = [float(count[cells].sum()) / len(cells) / (W.ASK_MS / 1000) for cells in (back, on, steer)]
    return dict(back_hz=round(hz[0], 1), on_hz=round(hz[1], 1), head_hz=round(hz[2], 1),
                lean=round((hz[0] - hz[1]) / W.FULL_HZ, 3), turn=round(hz[2] / W.FULL_HZ, 3))


def interview(net, names: list[str], hz: float) -> dict:
    index = {n: i for i, n in enumerate(names)}
    back, on, steer = W.motor(names, W.BACK), W.motor(names, W.ON), head(names)
    out = {}
    for q, cells in W.QUESTIONS.items():
        each = [answer(W.ask(net, np.array([index[c] for c in cells]), hz, seed), back, on, steer) for seed in W.SEEDS]
        out[q] = dict({k: round(float(np.mean([a[k] for a in each])), 3) for k in KEPT},
                      leans=[a["lean"] for a in each], turns=[a["turn"] for a in each],
                      head_reached=sum(a["head_hz"] >= W.TRIPPED_HZ for a in each),
                      body_reached=sum(a["back_hz"] + a["on_hz"] >= W.TRIPPED_HZ for a in each))
    return out


def main(argv: list[str] | None = None) -> int:
    from dives.spiking import wormdata
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    worm = wormdata.load()
    names = list(worm.names)
    result: dict = dict(head=[names[i] for i in head(names)], ms=W.ASK_MS, full_hz=W.FULL_HZ, draws=len(W.SEEDS), rates={})
    nets = [W.network(worm)] + [W.network(worm, k) for k in range(W.SHUFFLES)]
    for hz in W.RATES_HZ:
        talks = [interview(net, names, hz) for net in nets]
        result["rates"][str(hz)] = dict(real=talks[0], shuffled=talks[1:])
        for q, a in talks[0].items():
            others = [s[q]["turn"] for s in talks[1:]]
            print(f"{hz:4d} Hz  {q:38s} lean {a['lean']:+.2f}  head {a['head_hz']:5.1f} Hz  turn {a['turn']:.2f}  "
                  f"head reached {a['head_reached']:2d}/{len(W.SEEDS)}   shuffled: {sum(o >= a['turn'] and o > 0 for o in others)} of "
                  f"{len(others)} turn as far, {sum(o > 0 for o in others)} turn at all", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
