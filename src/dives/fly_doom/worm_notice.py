"""Reading inside the worm model, not only at its muscles: how hard its first sensory interneurons are driven.

Exploration, 11 December 2026 (findings/moreau.md, section 5). Not a registered run. `worm_says` reads the
body motor neurons; a smell, salt or warmth at an ordinary poke never reaches them, so the worm hands over
nothing. This reads one pool upstream: AIA, AIB, AIY and AIZ (eight cells), the first-layer interneurons
of the worm's smell, taste and temperature senses (White et al. 1986; Gray, Hill and Bargmann 2005). The
pool was chosen by that anatomy, before its rates here were used for anything. `notice` is their mean
firing rate over FULL_HZ. A poked cell is never counted (none of these is one). The pokes, the dice and
the shuffled worms are `worm_says`'s own.

    uv run --extra fly python -m dives.fly_doom.worm_notice --out worm_notice.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import worm_says as W

INSIDE = ("AIA", "AIB", "AIY", "AIZ")
KEPT = ("back_hz", "on_hz", "inside_hz", "lean", "notice")


def inside(names: list[str]) -> np.ndarray:
    return np.array([i for i, n in enumerate(names) if n[:3] in INSIDE and len(n) == 4])


def answer(count: np.ndarray, back: np.ndarray, on: np.ndarray, inner: np.ndarray) -> dict:
    hz = [float(count[cells].sum()) / len(cells) / (W.ASK_MS / 1000) for cells in (back, on, inner)]
    return dict(back_hz=round(hz[0], 1), on_hz=round(hz[1], 1), inside_hz=round(hz[2], 1),
                lean=round((hz[0] - hz[1]) / W.FULL_HZ, 3), notice=round(hz[2] / W.FULL_HZ, 3))


def interview(net, names: list[str], hz: float) -> dict:
    index = {n: i for i, n in enumerate(names)}
    back, on, inner = W.motor(names, W.BACK), W.motor(names, W.ON), inside(names)
    out = {}
    for q, cells in W.QUESTIONS.items():
        each = [answer(W.ask(net, np.array([index[c] for c in cells]), hz, seed), back, on, inner) for seed in W.SEEDS]
        out[q] = dict({k: round(float(np.mean([a[k] for a in each])), 3) for k in KEPT},
                      leans=[a["lean"] for a in each], notices=[a["notice"] for a in each],
                      inside_reached=sum(a["inside_hz"] >= W.TRIPPED_HZ for a in each))
    return out


def main(argv: list[str] | None = None) -> int:
    from dives.spiking import wormdata
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    worm = wormdata.load()
    names = list(worm.names)
    poked = {c for cells in W.QUESTIONS.values() for c in cells}
    assert not poked & {names[i] for i in inside(names)}
    result: dict = dict(inside=[names[i] for i in inside(names)], ms=W.ASK_MS, full_hz=W.FULL_HZ, draws=len(W.SEEDS), rates={})
    nets = [W.network(worm)] + [W.network(worm, k) for k in range(W.SHUFFLES)]
    for hz in W.RATES_HZ:
        talks = [interview(net, names, hz) for net in nets]
        result["rates"][str(hz)] = dict(real=talks[0], shuffled=talks[1:])
        for q, a in talks[0].items():
            others = [s[q]["notice"] for s in talks[1:]]
            print(f"{hz:4d} Hz  {q:38s} lean {a['lean']:+.2f}  inside {a['inside_hz']:5.1f} Hz  notice {a['notice']:.2f}  "
                  f"reached {a['inside_reached']:2d}/{len(W.SEEDS)}   shuffled: {sum(o >= a['notice'] and o > 0 for o in others)} of "
                  f"{len(others)} as far, max {max(others):.2f}, median {float(np.median(others)):.2f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
