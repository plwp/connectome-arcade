"""One game played through the fly model's eyes (`eye_play`), recorded neuron by neuron for the page that replays it.

Exploration; not a registered run. Nothing here changes the game: the recorder is shown each tic and
keeps what it is shown. For every tic: the game's screen, what each eye column saw, the cells the software
fired there (motion cells by the way they prefer, and the dimming cells), the watched cells' spikes, every
spike of every neuron, the step taken, and the player's health.

    uv run --extra fly python -m dives.fly_doom.eye_film --seed 207 --out film_207.npz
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

KINDS = ("LPLC2", "LC4", "escape", "DNp01")
MEMBERS = {"escape": ESCAPE_TYPES}
GROUPS = ("other", "motion", "dimming", "LPLC2", "LC4", "escape", "DNp01")      # how a neuron is coloured on the page, by this order
FIRED = ("back", "front", "up", "down", "dimming")                               # the rows of what the software fired at each column


def watch(kind: np.ndarray, side: np.ndarray) -> dict:
    """The cells counted, by group and side: "LPLC2 left", ..., "escape left" (the read-out), ..."""
    return {f"{name} {s}": np.flatnonzero(np.isin(kind, MEMBERS.get(name, (name,))) & (side == s))
            for name in KINDS for s in E.SIDES}


def groups(n: int, eyes: dict, dims: dict, watched: dict) -> np.ndarray:
    """For each neuron, its place in GROUPS."""
    g = np.zeros(n, np.uint8)
    for s in E.SIDES:
        for cells in list(eyes[s].t4.values()) + list(eyes[s].t5.values()):
            g[cells] = GROUPS.index("motion")
        g[dims[s][0]] = GROUPS.index("dimming")
    for name, cells in watched.items():
        g[cells] = GROUPS.index(name.split()[0])
    return g


class Film:
    """Keeps one game as `eye_play.play` shows it, tic by tic."""

    def __init__(self, n: int, eyes: dict, dims: dict, watched: dict):
        self.n, self.eyes, self.watched, self.seed = n, eyes, watched, None
        self.column = {s: np.full(n, -1, dtype=np.int64) for s in E.SIDES}      # neuron -> its column, and -> its row of FIRED
        self.row = {s: np.full(n, -1, dtype=np.int64) for s in E.SIDES}
        for s in E.SIDES:
            e = eyes[s]
            for d, letter in enumerate("abcd"):
                for cells, cols in ((e.t4["T4" + letter], e.t4_column["T4" + letter]), (e.t5["T5" + letter], e.t5_column["T5" + letter])):
                    self.column[s][cells], self.row[s][cells] = cols, d
            self.column[s][dims[s][0]], self.row[s][dims[s][0]] = dims[s][1], FIRED.index("dimming")
        self.tag = np.full(n, -1, dtype=np.int64)
        for k, cells in enumerate(watched.values()):
            self.tag[cells] = k
        self.frames, self.saw, self.fired = [], {s: [] for s in E.SIDES}, {s: [] for s in E.SIDES}
        self.counts, self.who, self.steps, self.health, self.balls = [], [], [], [], []

    def start(self, seed: int) -> None:
        if self.seed is not None:
            raise ValueError("a film is of one game")
        self.seed = seed

    def tic(self, frame: np.ndarray, info: dict, seen: dict, who: np.ndarray, step: int) -> None:
        self.frames.append(np.array(frame, np.uint8))
        for s in E.SIDES:
            self.saw[s].append(np.round(seen[s] * 255).astype(np.uint8))
            fired = np.zeros((len(FIRED), self.eyes[s].columns), np.int64)
            m = self.row[s][who] >= 0
            np.add.at(fired, (self.row[s][who[m]], self.column[s][who[m]]), 1)
            self.fired[s].append(np.minimum(fired, 255).astype(np.uint8))
        m = self.tag[who] >= 0
        self.counts.append(np.bincount(self.tag[who[m]], minlength=len(self.watched)).astype(np.int32))
        self.who.append(who.astype(np.int32))
        self.steps.append(int(step))
        self.health.append(int(info["health"]))
        self.balls.append(len(Y.balls(info)))

    def arrays(self) -> dict:
        """The game as arrays: frame t's spikes are `spikes.who` from `spikes.start[t]` up to `spikes.start[t + 1]`."""
        start = np.concatenate([[0], np.cumsum([len(w) for w in self.who])]).astype(np.int64)
        out = {"frames": np.stack(self.frames), "counts": np.stack(self.counts), "spikes.start": start, "spikes.who": np.concatenate(self.who),
               "steps": np.array(self.steps, np.int8), "health": np.array(self.health, np.int16), "balls": np.array(self.balls, np.int16)}
        for s in E.SIDES:
            out[f"{s}.saw"], out[f"{s}.fired"] = np.stack(self.saw[s]), np.stack(self.fired[s])
            out[f"{s}.azimuth"], out[f"{s}.elevation"] = self.eyes[s].azimuth, self.eyes[s].elevation
        return out


def record(net, eyes: dict, dims: dict, pools: dict, watched: dict, game, seed: int, at: np.ndarray, arm: str = "eyes") -> tuple[dict, dict]:
    """Play one game and keep it: the arrays to save, and the facts of it (with the game's row as `eye_play` scores it)."""
    film = Film(net.n, eyes, dims, watched)
    row = Y.play(net, eyes, dims, pools, game, [seed], arm, Y.ARMS[arm]["swap"], watch=film)[0]
    a = film.arrays()
    n = len(a["steps"])
    if n != row["survived"] or [int((a["steps"] == k).sum()) for k in (-1, 0, 1)] != [row["left"], row["stay"], row["right"]]:
        raise ValueError("the film is not the game that was scored")
    group = groups(net.n, eyes, dims, watched)
    a.update(place=D.places(at), group=group)
    totals = {name: int(a["counts"][:, k].sum()) for k, name in enumerate(watched)}
    facts = dict(seed=int(seed), arm=arm, frames=n, tick_ms=D.TICK_MS, row=row, watched={k: int(len(v)) for k, v in watched.items()}, totals=totals,
                 fired={s: [int(x) for x in a[f"{s}.fired"].astype(np.int64).sum(axis=(0, 2))] for s in E.SIDES},
                 software=int(np.isin(group[a["spikes.who"]], (GROUPS.index("motion"), GROUPS.index("dimming"))).sum()),
                 columns={s: eyes[s].columns for s in E.SIDES}, spikes=int(len(a["spikes.who"])), neurons=int(net.n),
                 counts=a["counts"].tolist(), steps=a["steps"].tolist(), health=a["health"].tolist(), balls=a["balls"].tolist())
    return a, facts


def main(argv: list[str] | None = None) -> int:
    from .game import TakeCover
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", default="eyes", choices=sorted(Y.ARMS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    table = E._table()
    _, kind, side, at = table
    eyes = {s: E.build(s, table) for s in E.SIDES}
    dims = {s: Y.dimming_cells(table, eyes[s]) for s in E.SIDES}
    watched = watch(kind, side)
    pools = {s: watched[f"escape {s}"] for s in E.SIDES}
    game = TakeCover(objects=True)
    arrays, facts = record(Y.network(Y.ARMS[args.arm]["wiring"]), eyes, dims, pools, watched, game, args.seed, at, args.arm)
    game.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    args.out.with_suffix(".json").write_text(json.dumps(facts, indent=1) + "\n")
    print(args.arm, "seed", args.seed, "survived", facts["row"]["survived"], facts["totals"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
