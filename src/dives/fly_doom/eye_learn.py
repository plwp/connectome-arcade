"""Doom through the fly model's own eyes, with the connections behind the eyes free to change.

Exploration, 10 December 2026 (findings/eye.md). Not a registered run. `eye_play` is the frozen loop: the
room cast onto the eyes, software firing the motion and dimming cells, the wiring doing the rest, a step
read from five descending types. Here the excitatory connections on paths of at most two steps from those
software-fired cells to those descending neurons may change, by the registered rules (`brains.RULES`).

Arms, each trained on games 6001 upward and then scored frozen on fresh games:

    eyes_rstdp       reward: a connection that carried a spike is marked for about a second; after a second
                     of game time unhurt the marked ones are strengthened, after a hit weakened four times as much.
    eyes_rstdp_sham  the same rule, but the outcomes are from another game: those of `eyes_rstdp`'s next
                     training game, at the tics they came in it. Much the same rewards and punishments,
                     unconnected to what is happening in this game. (Outcomes past the end of a shorter
                     game are never delivered.)
    eyes_stdp        timing alone: sender before receiver strengthens, the reverse weakens. No outcome is used.

After every outcome (and once a second under eyes_stdp) each neuron's changeable inputs are rescaled to
their starting total, as in the registered runs.

    uv run --extra fly python -m dives.fly_doom.eye_learn --arm eyes_rstdp --phase train --out rows.jsonl --weights w.npy
    uv run --extra fly python -m dives.fly_doom.eye_learn --arm eyes_rstdp --phase test --out rows.jsonl --weights w.npy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import eye as E
from . import eye_play as Y
from .channels import ESCAPE_TYPES

PUNISH = 4                    # a hit weighs as four rewards (protocols.PUNISH_PULSES)
SCALE_EVERY_TICS = 35         # eyes_stdp: rescale once a second of game time
TRAIN_SEEDS, TEST_SEEDS = "6001-6030", "201-250"
ARMS = {"eyes_rstdp": dict(mode="rstdp", teach="own"), "eyes_rstdp_sham": dict(mode="rstdp", teach="replayed"),
        "eyes_stdp": dict(mode="stdp", teach="scaling")}


def changeable(n: int, indptr: np.ndarray, post: np.ndarray, weight: np.ndarray, fired: np.ndarray, read: np.ndarray) -> np.ndarray:
    """Mask over the connections: the excitatory ones on a path of one or two steps from `fired` to `read`."""
    from dives.spiking.brains import pathway
    return pathway(n, np.repeat(np.arange(n), np.diff(indptr)), post, weight, fired, read)


class Own:
    """The brain's own outcomes: one reward for a good one, PUNISH punishments for a hit."""

    def start(self, seed: int) -> None:
        pass

    def after(self, net, tic: int, outcome: int) -> None:
        for _ in range(outcome if outcome > 0 else -outcome * PUNISH):
            net.reward(1.0 if outcome > 0 else -1.0)
            net.normalise()


class Replayed(Own):
    """Another brain's outcomes, game by game, at the tics they came to it."""

    def __init__(self, by_seed: dict[int, list]):
        self.by_seed, self.now = by_seed, {}

    def start(self, seed: int) -> None:
        self.now = {int(t): int(o) for t, o in self.by_seed[seed]}

    def after(self, net, tic: int, outcome: int) -> None:
        super().after(net, tic, self.now.get(tic, 0))


class Scaling:
    """No outcome is used; each neuron's changeable inputs are rescaled every SCALE_EVERY_TICS tics."""

    def start(self, seed: int) -> None:
        pass

    def after(self, net, tic: int, outcome: int) -> None:
        if (tic + 1) % SCALE_EVERY_TICS == 0:
            net.normalise()


def teacher(kind: str, by_seed: dict | None = None):
    if kind == "replayed":
        if by_seed is None:
            raise ValueError("a replayed teacher needs another arm's training rows (--outcomes-from)")
        return Replayed(by_seed)
    return {"own": Own, "scaling": Scaling}[kind]()


def outcomes(rows: Path, arm: str) -> dict[int, list]:
    """For each training seed, the outcomes of `arm`'s NEXT training game (the last seed gets the first
    game's). The same game's outcomes would be no control: the model has no dice of its own, so the same
    game with the same outcomes at the same tics is the same run again."""
    games = []
    for line in Path(rows).read_text().splitlines():
        r = json.loads(line)
        if r["arm"] == arm and r.get("phase") == "train":
            games.append((int(r["seed"]), r["events"]))
    return {seed: games[(k + 1) % len(games)][1] for k, (seed, _) in enumerate(games)}


def train(net, eyes, dims, pools, game, seeds: list[int], arm: str, teach, out: Path, weights: Path) -> list[dict]:
    """Play `seeds` with learning on. Each game's row is written, and the weights saved, as it ends."""
    rows = []
    for k, seed in enumerate(seeds):
        row = Y.play(net, eyes, dims, pools, game, [seed], arm, teach=teach)[0]
        row = dict(row, phase="train", game=k)
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        np.save(weights, net.plastic_weights())
        rows.append(row)
        print(arm, "train", k, seed, row["survived"], flush=True)
    return rows


def test(net, eyes, dims, pools, game, seeds: list[int], arm: str) -> list[dict]:
    return [dict(row, phase="test") for row in Y.play(net, eyes, dims, pools, game, seeds, arm)]


test.__test__ = False      # not one of pytest's


def changes(before: np.ndarray, after: np.ndarray) -> dict:
    if not len(before):
        return dict(connections=0, moved=0, up=0, down=0)
    moved = ~np.isclose(after, before)
    return dict(connections=int(len(before)), moved=int(moved.sum()), up=int((moved & (after > before)).sum()),
                down=int((moved & (after < before)).sum()), mean_ratio=round(float(after.sum() / before.sum()), 4),
                largest_ratio=round(float((after / before).max()), 3), smallest_ratio=round(float((after / before).min()), 3))


def facts(net, before: np.ndarray, after: np.ndarray, read: np.ndarray) -> dict:
    """What training changed: over every changeable connection, and apart for those into the read-out's
    neurons (the last step) and those into the cells before them (the first step of two)."""
    last = np.isin(net.p_post, read)
    return dict(changes(before, after), into_read_out=changes(before[last], after[last]), before_it=changes(before[~last], after[~last]))


def network(mode: str, fired: np.ndarray, read: np.ndarray):
    """The FlyWire model with the connections between `fired` and `read` free to change by rule `mode`."""
    from dives.spiking import brains
    from dives.spiking.engine import Network
    from . import connectome as C
    from .flysource import real_network
    real_network("fly", 0)                                    # builds the cache if it is not there
    z = np.load(C.archive() / "derived" / "network_fly_0.npz")
    n, indptr, post, count = int(z["n"]), z["indptr"], z["post"], z["weight"]
    params = brains.default_params()
    return Network(n, indptr, post, count.astype(np.float32) * np.float32(params.w_syn), params=params,
                   plasticity=brains.RULES[mode], plastic=changeable(n, indptr, post, count, fired, read), seed=0)


def main(argv: list[str] | None = None) -> int:
    from .game import TakeCover
    from .play import parse_seeds
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--phase", required=True, choices=("train", "test", "facts"))
    ap.add_argument("--seeds")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--outcomes-from", type=Path, help="eyes_rstdp_sham: the rows of eyes_rstdp's training")
    args = ap.parse_args(argv)
    spec = ARMS[args.arm]
    table = E._table()
    _, kind, side, _ = table
    eyes = {s: E.build(s, table) for s in E.SIDES}
    dims = {s: Y.dimming_cells(table, eyes[s]) for s in E.SIDES}
    pools = {s: np.flatnonzero(np.isin(kind, ESCAPE_TYPES) & (side == s)) for s in E.SIDES}
    fired = Y.Sight(eyes, dims, 0).inputs()
    read = np.concatenate([pools[s] for s in E.SIDES])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    game = None if args.phase == "facts" else TakeCover(objects=True)
    if args.phase == "train":
        by_seed = outcomes(args.outcomes_from, "eyes_rstdp") if args.outcomes_from else None
        net = network(spec["mode"], fired, read)
        before = net.plastic_weights()
        print(args.arm, len(before), "connections may change", flush=True)
        train(net, eyes, dims, pools, game, parse_seeds(args.seeds or TRAIN_SEEDS), args.arm, teacher(spec["teach"], by_seed),
              args.out, args.weights)
        found = facts(net, before, net.plastic_weights(), read)
        args.weights.with_suffix(".json").write_text(json.dumps(dict(arm=args.arm, **found), indent=1) + "\n")
        print(args.arm, found, flush=True)
    elif args.phase == "facts":                               # again from the saved weights, without playing
        net = network("off", fired, read)
        found = facts(net, net.plastic_weights(), np.load(args.weights), read)
        args.weights.with_suffix(".json").write_text(json.dumps(dict(arm=args.arm, **found), indent=1) + "\n")
        print(args.arm, found, flush=True)
    else:
        net = network("off", fired, read)
        net.set_plastic_weights(np.load(args.weights))
        rows = test(net, eyes, dims, pools, game, parse_seeds(args.seeds or TEST_SEEDS), args.arm)
        with open(args.out, "a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        print(args.arm, "test", len(rows), "games, mean", round(float(np.mean([r["survived"] for r in rows])), 1), flush=True)
    if game:
        game.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
