"""Doom played through the fly model's own eyes: nothing past the eye is fired by hand.

Exploration, 10 December 2026 (findings/eye.md). Not a registered run. The registered runs fired the
looming detectors LPLC2 and LC4 by hand from a software eye and read the steering neuron DNa02. Here:

- **The room, not the screen.** Each tic the fireballs' places in the room (the game reports them) are
  cast onto each eye column along the direction it looks, as dark spheres on a bright ground. Only the
  fireballs are drawn: no walls, no monsters. Doom's own screen is a flat picture straight ahead, where
  this map of the eyes has few columns.
- **What software fires.** At each column: the motion cells T4 and T5 for the way the picture moves there
  (as `eye_probe`'s deepest implant), and the cells LC4 listens to (Tm2, Tm3, Tm4, T2, TmY3) when the
  column darkens. Light put in at the photoreceptors goes nowhere in this model (findings/eye.md).
- **What the wiring does.** Everything after that. The looming detectors are not touched.
- **What is read.** Five descending types the looming detectors drive on their own side (channels.ESCAPE_TYPES).
  More spikes on the left than on the right over the last four tics is a step to the right.

The strengths (MOTION_HZ, DIM_HZ, DIM_GAIN) were set on ten pilot games, seeds 101 to 110, after two tries.

    uv run --extra fly python -m dives.fly_doom.eye_play --arms eyes,eyes_swapped,eyes_shuffled --seeds 201-250 --out rows.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from . import eye as E
from . import eye_doom as D
from . import eye_probe as P
from .channels import ESCAPE_TYPES
from .game import LEFT, RIGHT, STAY

MOTION_HZ, DIM_HZ, DIM_GAIN = 400.0, 400.0, 12.0     # a fully driven cell's rate; darkening of 1/12 drives a dimming cell fully
DIM_TYPES = ("Tm2", "Tm4", "Tm3", "T2", "TmY3")      # the five types LC4 takes most synapses from
BALL_RADIUS, BALL_MIDDLE, EYE_HEIGHT = 8.0, 4.0, 41.0   # game units: a fireball's size, its middle above its reported place, the player's eye
WINDOW_TICS = 4                                      # as the registered decoder
GOOD_EVERY_TICS = 35                                 # a good outcome: a second of game time without a hit (as learn.py)
SHUFFLE_SEED = 1809
ARMS = {"eyes": dict(wiring="fly", swap=False), "eyes_swapped": dict(wiring="fly", swap=True),
        "eyes_shuffled": dict(wiring="shuffled", swap=False)}


def dimming_cells(table, eye: E.Eye) -> tuple[np.ndarray, np.ndarray]:
    """The eye's cells of DIM_TYPES and the column of each: the column whose placed cells (Mi1, L1, L2, Tm1)
    give it most synapses. A cell that hears none of them has no column and is left out."""
    con, kind, side, _ = table
    column = np.full(con.n, -1, dtype=np.int64)
    column[eye.mi1] = np.arange(eye.columns)
    for placed in (eye.l1, eye.l2, eye.tm1):
        column[placed[placed >= 0]] = np.flatnonzero(placed >= 0)
    cells = np.flatnonzero(np.isin(kind, DIM_TYPES) & (side == eye.side))
    m = np.isin(con.post, cells) & (column[con.pre] >= 0)
    votes = np.zeros((len(cells), eye.columns))
    np.add.at(votes, (np.searchsorted(cells, con.post[m]), column[con.pre[m]]), np.abs(con.weight[m]))
    has = votes.sum(axis=1) > 0
    return cells[has], votes[has].argmax(axis=1)


def balls(info: dict) -> list[tuple[float, float, float]]:
    """Each fireball's place from the player's eye, in game units: (ahead, to the left, up). The player
    faces along the room's x and steps along its y, which runs to the player's left."""
    return [(o[2] - info["px"], o[3] - info["py"], o[4] + BALL_MIDDLE - EYE_HEIGHT)
            for o in info["objects"] if o[1] == "DoomImpBall"]


def room(things: list, radius: float = BALL_RADIUS, soft: float = P.SOFT):
    """A picture of the room from the player's eye: brightness by direction (degrees; azimuth to the right,
    elevation up), 1 everywhere but for a dark disc where each ball is, as large as it looks from there."""
    def lum(azimuth, elevation):
        a, e = np.radians(azimuth), np.radians(elevation)
        look = np.stack([np.cos(e) * np.cos(a), -np.cos(e) * np.sin(a), np.sin(e)], axis=-1)      # ahead, left, up
        dark = np.zeros(np.shape(azimuth))
        for ahead, left, up in things:
            far = float(np.sqrt(ahead * ahead + left * left + up * up))
            if far <= radius:                        # upon the eye: everything is dark
                return np.zeros(np.shape(azimuth))
            off = np.degrees(np.arccos(np.clip(look @ (np.array([ahead, left, up]) / far), -1.0, 1.0)))
            wide = np.degrees(np.arcsin(radius / far))
            dark = np.maximum(dark, np.clip((wide - off) / soft + 0.5, 0.0, 1.0))
        return 1.0 - dark
    return lum


class Sight:
    """Both eyes: turns a picture, tic by tic, into the cells to fire in the tic and each one's chance a slice."""

    def __init__(self, eyes: dict, dims: dict, seed: int):
        self.eyes, self.dims = eyes, dims
        self.implants = {s: P.Implant(eyes[s], "motion", 2 * seed + k, hold=D.HOLD) for k, s in enumerate(E.SIDES)}
        self.last = {s: None for s in E.SIDES}
        self.held = {s: np.zeros(len(dims[s][0])) for s in E.SIDES}
        self.seen = {s: None for s in E.SIDES}      # what each eye's columns saw in the last picture

    def inputs(self) -> np.ndarray:
        return np.concatenate([self.implants[s].inputs() for s in E.SIDES] + [self.dims[s][0] for s in E.SIDES])

    def drive(self, picture) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        per_slice = D.TICK_MS / 1000 / D.SLICES
        for s in E.SIDES:
            seen = self.seen[s] = E.see(self.eyes[s], picture)
            cells, strength = self.implants[s].drive(seen)
            out.append((cells, strength * MOTION_HZ * per_slice))
            darker = np.zeros(len(seen)) if self.last[s] is None else np.clip(self.last[s] - seen, 0.0, None)
            self.last[s] = seen
            cells, columns = self.dims[s]
            self.held[s] = np.maximum(np.clip(darker[columns] * DIM_GAIN, 0.0, 1.0), D.HOLD * self.held[s])
            out.append((cells, self.held[s] * DIM_HZ * per_slice))
        return out


def step(window: deque, left: int, right: int, swap: bool = False) -> int:
    """The step for this tic. The left pool fires for something on the left, so more on the left over the
    window is a step to the right. `swap` reads it the wrong way round."""
    window.append(left - right)
    total = sum(window)
    a = RIGHT if total > 0 else LEFT if total < 0 else STAY
    return -a if swap else a


def play(net, eyes: dict, dims: dict, pools: dict, game, seeds: list[int], arm: str = "eyes", swap: bool = False,
         teach=None, watch=None, relay=None) -> list[dict]:
    """Games played through the eyes, one row a game. `pools`: the read-out's neurons, left and right.

    Each row lists the game's outcomes as [tic, +1 or -1]: -1 after a tic in which health fell (or the game
    ended), +1 after every GOOD_EVERY_TICS tics in a row without one. `teach`, if given, is told of each
    (`eye_learn`): `teach.start(seed)` as a game opens, `teach.after(net, tic, outcome)` after every tic.
    `watch`, if given, is shown each tic (`eye_film`): `watch.start(seed)`, then `watch.tic(frame, info, seen,
    who, step)` with the screen and the game's report before the step, what each eye saw, and every spike.
    `relay`, if given, stands between the model and the step (`moreau`, `cyborg`): `relay.start(seed)`; every
    slice `relay.slice(left, right, who)` is handed the read-out's two counts and every spike, and gives back
    the two counts to step on; every tic `relay.step(a, frame)` is handed the step chosen and the screen, and
    gives back the step to take; `relay.facts()` is added to the game's row."""
    tag = np.zeros(net.n, dtype=np.int8)
    tag[pools["left"]], tag[pools["right"]] = 1, 2
    rows = []
    for seed in seeds:
        game.start(seed)
        net.reset()
        sight = Sight(eyes, dims, seed)
        rng = np.random.default_rng([seed, 7])
        rested = net._rfc.copy()
        net.no_refractory(sight.inputs())
        window: deque[int] = deque(maxlen=WINDOW_TICS)
        acts, spikes, fired_in = {LEFT: 0, STAY: 0, RIGHT: 0}, [0, 0], 0
        events, unhurt, tic = [], 0, 0
        info = game.info()
        health = info["health"]
        if teach:
            teach.start(int(seed))
        if watch:
            watch.start(int(seed))
        if relay:
            relay.start(int(seed))
        while not game.finished:
            shot = game.frame() if watch or relay else None
            drive = sight.drive(room(balls(info)))
            left = right = 0
            parts = []
            for _ in range(D.SLICES):
                fire = np.concatenate([cells[rng.random(len(cells)) < chance] for cells, chance in drive])
                fired_in += len(fire)
                if len(fire):
                    net.kick(fire)
                who = net.run(D.STEPS // D.SLICES)[1]
                if watch:
                    parts.append(who)
                now = int((tag[who] == 1).sum()), int((tag[who] == 2).sum())
                if relay:
                    now = relay.slice(*now, who)
                left += now[0]
                right += now[1]
            spikes[0] += left
            spikes[1] += right
            a = step(window, left, right, swap)
            if relay:
                a = relay.step(a, shot)
            acts[a] += 1
            if watch:
                watch.tic(shot, info, sight.seen, np.concatenate(parts), a)
            game.act(a)
            info = None if game.finished else game.info()
            now = info["health"] if info else 0
            outcome = 0
            if now < health:
                outcome, unhurt = -1, 0
            else:
                unhurt += 1
                if unhurt == GOOD_EVERY_TICS:
                    outcome, unhurt = 1, 0
            health = now
            if outcome:
                events.append([tic, outcome])
            if teach:
                teach.after(net, tic, outcome)
            tic += 1
        net._rfc[:] = rested
        rows.append(dict(arm=arm, seed=int(seed), survived=game.survived, left=acts[LEFT], stay=acts[STAY], right=acts[RIGHT],
                         pulses=int(fired_in), spikes_left=spikes[0], spikes_right=spikes[1],
                         hits=sum(e[1] < 0 for e in events), goods=sum(e[1] > 0 for e in events), events=events,
                         **(relay.facts() if relay else {})))
    return rows


def network(wiring: str):
    """The frozen model: the FlyWire wiring, or the same with every connection's target shuffled."""
    from dives.spiking import brains
    if wiring == "fly":
        return brains.fly("real", 0, "off").net
    from dives.spiking.engine import Network
    from . import connectome as C
    from .flysource import real_network
    real_network("shuffled", SHUFFLE_SEED)                    # builds the cache if it is not there
    z = np.load(C.archive() / "derived" / f"network_shuffled_{SHUFFLE_SEED}.npz")
    params = brains.default_params()
    return Network(int(z["n"]), z["indptr"], z["post"], z["weight"].astype(np.float32) * np.float32(params.w_syn),
                   params=params, plasticity=brains.RULES["off"], seed=0)


def main(argv: list[str] | None = None) -> int:
    from .game import TakeCover
    from .play import parse_seeds
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="eyes")
    ap.add_argument("--seeds", default="201-250")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    table = E._table()
    _, kind, side, _ = table
    eyes = {s: E.build(s, table) for s in E.SIDES}
    dims = {s: dimming_cells(table, eyes[s]) for s in E.SIDES}
    pools = {s: np.flatnonzero(np.isin(kind, ESCAPE_TYPES) & (side == s)) for s in E.SIDES}
    game = TakeCover(objects=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for arm in args.arms.split(","):
        spec = ARMS[arm]
        rows = play(network(spec["wiring"]), eyes, dims, pools, game, parse_seeds(args.seeds), arm, spec["swap"])
        with open(args.out, "a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        print(arm, len(rows), "games, mean", round(float(np.mean([r["survived"] for r in rows])), 1), flush=True)
    game.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
