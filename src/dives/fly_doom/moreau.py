"""Two animals spliced: the fly model sees, and the worm model steers.

Exploration, 10 December 2026 (findings/moreau.md). Not a registered run. The fly model plays Doom through
its own eyes as in `eye_play`, but its escape neurons no longer choose the step. Each spike of the fly's
left escape neurons fires the worm model's left pain sensors (ASH, ADL, AWB: the cells the registered worm
arms were stimulated at), the right likewise, and the step is read from the worm's head motor neurons with
the registered worm read-out: more spikes on the left is a step to the left.

The join is ours, not an animal's: which fly cells are wired to which worm cells, and how hard, is a choice
made here. Arms: the join as described; the same with the two sides crossed over; the same into a worm
whose left and right wiring is scrambled.

    uv run --extra fly python -m dives.fly_doom.moreau --arms chimera,chimera_crossed,chimera_scrambled --seeds 201-250 --out rows.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import eye as E
from . import eye_doom as D
from . import eye_play as Y
from .channels import ESCAPE_TYPES

SENSORS = {"left": (9, 10), "right": (14, 13)}      # the worm's stimulated channels (brains.WORM_STIM): ASH, and ADL with AWB
MOTORS = {"left": 49, "right": 54}                  # its head motor neurons (brains.WORM_READ)
ARMS = {"chimera": dict(wiring="real", cross=False), "chimera_crossed": dict(wiring="real", cross=True),
        "chimera_scrambled": dict(wiring="lateral", cross=False)}
SCRAMBLE_SEED = 0


class Splice:
    """The worm model behind the fly's read-out. One spike or more of the fly's escape neurons on a side in a
    slice fires that side's worm sensors once (the other side's if `cross`); the worm then runs the slice."""

    def __init__(self, worm, cross: bool = False):
        self.net, self.cross = worm.net, cross
        self.sensors = {s: np.concatenate([worm.pools[c] for c in SENSORS[s]]) for s in E.SIDES}
        self.tag = np.zeros(self.net.n, dtype=np.int8)
        self.tag[worm.pools[MOTORS["left"]]], self.tag[worm.pools[MOTORS["right"]]] = 1, 2
        self.rested = self.net._rfc.copy()
        self.count = dict(fly_left=0, fly_right=0, worm_fired=0, worm_spikes=0)

    def start(self, seed: int) -> None:
        self.net._rfc[:] = self.rested
        self.net.reset()
        self.net.no_refractory(np.concatenate(list(self.sensors.values())))
        self.count = dict(fly_left=0, fly_right=0, worm_fired=0, worm_spikes=0)

    def slice(self, left: int, right: int, who=None) -> tuple[int, int]:
        self.count["fly_left"] += left
        self.count["fly_right"] += right
        if self.cross:
            left, right = right, left
        for n, side in ((left, "left"), (right, "right")):
            if n:
                self.net.kick(self.sensors[side])
                self.count["worm_fired"] += len(self.sensors[side])
        who = self.net.run(D.STEPS // D.SLICES)[1]
        self.count["worm_spikes"] += len(who)
        # the registered worm read-out votes for its own side; `eye_play.step` steps away from the larger count
        return int((self.tag[who] == 2).sum()), int((self.tag[who] == 1).sum())

    def step(self, a: int, frame=None) -> int:
        return a

    def facts(self) -> dict:
        return dict(self.count)


def main(argv: list[str] | None = None) -> int:
    from dives.spiking import brains
    from .game import TakeCover
    from .play import parse_seeds
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="chimera")
    ap.add_argument("--seeds", default="201-250")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    table = E._table()
    _, kind, side, _ = table
    eyes = {s: E.build(s, table) for s in E.SIDES}
    dims = {s: Y.dimming_cells(table, eyes[s]) for s in E.SIDES}
    pools = {s: np.flatnonzero(np.isin(kind, ESCAPE_TYPES) & (side == s)) for s in E.SIDES}
    game, fly = TakeCover(objects=True), Y.network("fly")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for arm in args.arms.split(","):
        spec = ARMS[arm]
        splice = Splice(brains.worm(spec["wiring"], SCRAMBLE_SEED, "off"), spec["cross"])
        rows = Y.play(fly, eyes, dims, pools, game, parse_seeds(args.seeds), arm, relay=splice)
        with open(args.out, "a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        print(arm, len(rows), "games, mean", round(float(np.mean([r["survived"] for r in rows])), 1),
              "steps", [round(float(np.mean([r[k] for r in rows])), 1) for k in ("left", "stay", "right")], flush=True)
    game.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
