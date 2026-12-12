"""A cyborg: the fly model watches through its eyes, and a small trained artificial net reads it and steers.

Exploration, 10 December 2026 (findings/moreau.md). Not a registered run. The artificial net is one layer:
for each of the three steps, a weighted sum of how often each cell it reads fired over the last four tics.
It is trained to copy the software reflex (`play.reflex`), which sees the screen itself. Training games
are seeds 1 to 30 with the reflex steering while the model watches, then seeds 31 to 60 with the net
steering and the reflex only marking what it would have done; the net is then fitted to both. The test is
seeds 201 to 250 with the net steering.

What the net reads is the arm:

    cyborg           the real wiring: its descending neurons and visual projection neurons
    cyborg_shuffled  the same cells in the shuffled wiring
    cyborg_retina    the real wiring, but only the cells the eye itself fires (the net reads the eye, not the brain)

    uv run --extra fly python -m dives.fly_doom.cyborg --arm cyborg --dir out/
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from . import eye as E
from . import eye_doom as D
from . import eye_play as Y
from .game import LEFT, RIGHT, STAY
from .play import reflex

STEPS = (LEFT, STAY, RIGHT)
READ = ("descending", "visual_projection")
ARMS = {"cyborg": dict(wiring="fly", reads="brain"), "cyborg_shuffled": dict(wiring="shuffled", reads="brain"),
        "cyborg_retina": dict(wiring="fly", reads="retina")}
TEACHER_SEEDS, OWN_SEEDS = "1-30", "31-60"
RIDGE, ROUNDS, RATE = 1e-3, 400, 0.05


class Net:
    """One layer, softmax over the three steps, on log(1 + count). Fitted by gradient descent (Adam)."""

    def __init__(self, weights: np.ndarray, bias: np.ndarray, mean: np.ndarray, scale: np.ndarray):
        self.weights, self.bias, self.mean, self.scale = weights, bias, mean, scale

    @staticmethod
    def fit(counts: np.ndarray, steps: np.ndarray, ridge: float = RIDGE, rounds: int = ROUNDS, rate: float = RATE) -> "Net":
        x = np.log1p(counts.astype(np.float32))
        mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-3
        x = (x - mean) / scale
        y = np.eye(len(STEPS), dtype=np.float32)[np.searchsorted(STEPS, steps)]
        w, b = np.zeros((x.shape[1], len(STEPS)), np.float32), np.zeros(len(STEPS), np.float32)
        m, v = [np.zeros_like(w), np.zeros_like(b)], [np.zeros_like(w), np.zeros_like(b)]
        for i in range(1, rounds + 1):
            z = x @ w + b
            p = np.exp(z - z.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            grads = [x.T @ (p - y) / len(x) + ridge * w, (p - y).mean(axis=0)]
            for k, (param, g) in enumerate(zip((w, b), grads)):
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                param -= rate * (m[k] / (1 - 0.9 ** i)) / (np.sqrt(v[k] / (1 - 0.999 ** i)) + 1e-8)
        return Net(w, b, mean, scale)

    def choose(self, counts: np.ndarray) -> int:
        z = ((np.log1p(counts.astype(np.float32)) - self.mean) / self.scale) @ self.weights + self.bias
        return STEPS[int(np.argmax(z))]

    def agrees(self, counts: np.ndarray, steps: np.ndarray) -> float:
        z = ((np.log1p(counts.astype(np.float32)) - self.mean) / self.scale) @ self.weights + self.bias
        return float((np.array(STEPS)[z.argmax(axis=1)] == steps).mean())


class Reader:
    """Sits in `eye_play.play` as its relay. Counts the spikes of `cells` over the last four tics; asks the
    reflex what it would do with the screen; steps as the reflex says (`net` None) or as the net says; keeps
    every tic's counts and the reflex's answer."""

    def __init__(self, n: int, cells: np.ndarray, net: Net | None = None):
        from .vision import LoomEncoder
        self.place = np.full(n, -1, dtype=np.int64)
        self.place[cells] = np.arange(len(cells))
        self.width, self.net, self.enc = len(cells), net, LoomEncoder()
        self.counts, self.said = [], []

    def start(self, seed: int) -> None:
        self.enc.reset()
        self.window: deque = deque(maxlen=Y.WINDOW_TICS)
        self.now = np.zeros(self.width, np.int32)
        self.same = self.tics = 0

    def slice(self, left: int, right: int, who) -> tuple[int, int]:
        at = self.place[who]
        np.add.at(self.now, at[at >= 0], 1)
        return left, right

    def step(self, a: int, frame) -> int:
        self.window.append(self.now)
        self.now = np.zeros(self.width, np.int32)
        seen = np.sum(self.window, axis=0).astype(np.int16)
        teacher = reflex(*self.enc(frame))
        self.counts.append(seen)
        self.said.append(teacher)
        mine = teacher if self.net is None else self.net.choose(seen)
        self.same += mine == teacher
        self.tics += 1
        return mine

    def facts(self) -> dict:
        return dict(agreed=round(self.same / max(self.tics, 1), 4))

    def lesson(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self.counts), np.array(self.said)


def cells_read(reads: str, root_ids, eyes: dict, dims: dict) -> np.ndarray:
    """The model's neurons the net reads: the eye's own input cells, or the brain's two ways out of the eye."""
    if reads == "retina":
        return np.unique(Y.Sight(eyes, dims, 0).inputs())
    from . import connectome as C
    ann = C.load_annotations()
    group = np.array([ann.get(int(r), {}).get("super_class", "") for r in root_ids], dtype=object)
    return np.flatnonzero(np.isin(group, READ))


def main(argv: list[str] | None = None) -> int:
    from .channels import ESCAPE_TYPES
    from .game import TakeCover
    from .play import parse_seeds
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seeds", default="201-250")
    ap.add_argument("--teacher-seeds", default=TEACHER_SEEDS)
    ap.add_argument("--own-seeds", default=OWN_SEEDS)
    ap.add_argument("--dir", type=Path, required=True)
    args = ap.parse_args(argv)
    spec = ARMS[args.arm]
    table = E._table()
    con, kind, side, _ = table
    eyes = {s: E.build(s, table) for s in E.SIDES}
    dims = {s: Y.dimming_cells(table, eyes[s]) for s in E.SIDES}
    pools = {s: np.flatnonzero(np.isin(kind, ESCAPE_TYPES) & (side == s)) for s in E.SIDES}
    cells = cells_read(spec["reads"], con.root_ids, eyes, dims)
    game, net = TakeCover(objects=True), Y.network(spec["wiring"])
    args.dir.mkdir(parents=True, exist_ok=True)
    note = dict(arm=args.arm, cells=int(len(cells)))

    def games(seeds: str, name: str, brain: Net | None) -> tuple[Reader, list[dict]]:
        reader = Reader(net.n, cells, brain)
        rows = Y.play(net, eyes, dims, pools, game, parse_seeds(seeds), name, relay=reader)
        print(name, len(rows), "games, mean", round(float(np.mean([r["survived"] for r in rows])), 1),
              "agreed", round(float(np.mean([r["agreed"] for r in rows])), 3), flush=True)
        return reader, rows

    first, rows = games(args.teacher_seeds, args.arm + ":teacher", None)
    x, y = first.lesson()
    note["teacher_mean"] = float(np.mean([r["survived"] for r in rows]))
    used = np.flatnonzero(x.any(axis=0))
    second, rows = games(args.own_seeds, args.arm + ":own", _on(Net.fit(x[:, used], y), used))
    note["own_mean"] = float(np.mean([r["survived"] for r in rows]))
    x2, y2 = second.lesson()
    x, y = np.concatenate([x, x2]), np.concatenate([y, y2])
    used = np.flatnonzero(x.any(axis=0))
    brain = Net.fit(x[:, used], y)
    note.update(tics=int(len(y)), cells_used=int(len(used)), fit_agreed=round(brain.agrees(x[:, used], y), 4),
                said={str(s): int((y == s).sum()) for s in STEPS})
    np.savez_compressed(args.dir / f"{args.arm}_net.npz", cells=cells[used], weights=brain.weights, bias=brain.bias,
                        mean=brain.mean, scale=brain.scale)
    _, rows = games(args.seeds, args.arm, _on(brain, used))
    with open(args.dir / f"{args.arm}_rows.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    (args.dir / f"{args.arm}_note.json").write_text(json.dumps(note, indent=1) + "\n")
    game.close()
    return 0


class _on:
    """A net fitted to some of the cells, asked with all of them."""

    def __init__(self, net: Net, used: np.ndarray):
        self.net, self.used = net, used

    def choose(self, counts: np.ndarray) -> int:
        return self.net.choose(counts[self.used])


if __name__ == "__main__":
    raise SystemExit(main())
