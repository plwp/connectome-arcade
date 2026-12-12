"""Doom footage shown to both of the fly model's eyes through the map of `dives.fly_doom.eye`.

Exploration (see `eye`, `eye_probe` and findings/eye.md); nothing here is a registered run, and the model
is not playing: it is shown a recording of a game the registered fly arm played, frame by frame, and what
its neurons do is recorded. Learning is off and nothing the model does reaches the game.

How the footage gets in, and what is assumed:

- **The screen.** The game's frame (320 by 240, drawn by the game with a 90 degree field of view) is
  placed straight ahead and stretched to `WIDTH_DEG` degrees wide, as a screen close to the fly would be.
  Each eye's columns that look at it see its brightness; the rest see black. Nothing corrects for the
  frame being a flat perspective picture.
- **The implant.** As `eye_probe`'s deepest one: software works out which way the picture moves at each
  column and fires that column's T4 and T5 cells for that direction. findings/eye.md is why: light put in
  at the photoreceptors or the first relays does not come out as motion in this model.
- **Time.** One frame is one game tic of 28 ms (the game runs at about 35.7 a second), 140 model steps.

    uv run --extra fly python -m dives.fly_doom.eye_doom <viewer data dir> <game key> <out.npz>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import eye as E
from . import eye_probe as P

TICK_MS, STEPS, SLICES = 28, 140, 14          # a game tic; model steps of 0.2 ms in it; slices of 2 ms, each with its own input spikes
WIDTH_DEG = 180.0                              # how wide the screen is taken to be, seen from the fly
HOLD = P.HOLD ** (TICK_MS / P.TICK_MS)         # the same fading as the probe's, over a longer tick
FRAME = (240, 320)                             # rows, columns of a game frame
KINDS = ("HS", "LPLC2", "LC4", "DNa02", "DNp01")
MEMBERS = {"HS": ("HSN", "HSE", "HSS")}        # a watched group that is more than one cell type


def frames_from_sheets(paths: list, n: int, per_row: int = 10) -> np.ndarray:
    """The game's frames, (n, 240, 320) of 0 to 255, from the replay viewer's sheets (each a grid of frames,
    `per_row` across, in order)."""
    from PIL import Image
    h, w = FRAME
    out = []
    for path in paths:
        sheet = np.asarray(Image.open(path).convert("L"))
        if sheet.shape[1] != per_row * w or sheet.shape[0] % h:
            raise ValueError(f"{path}: not a sheet of {w} by {h} frames, {per_row} across")
        for r in range(sheet.shape[0] // h):
            for c in range(per_row):
                out.append(sheet[r * h:(r + 1) * h, c * w:(c + 1) * w])
    if len(out) < n:
        raise ValueError(f"{len(out)} frames on the sheets, {n} asked for")
    return np.stack(out[:n])


def watch(kind: np.ndarray, side: np.ndarray) -> dict:
    """The cells counted, by group and side: "HS left", "HS right", "LPLC2 left", ..."""
    return {f"{name} {s}": np.flatnonzero(np.isin(kind, MEMBERS.get(name, (name,))) & (side == s))
            for name in KINDS for s in E.SIDES}


def show(net, eyes: dict, watched: dict, frames: np.ndarray, seed: int = 0, width_deg: float = WIDTH_DEG) -> dict:
    """The footage shown to both eyes at the motion cells. For each eye: what each column saw in each
    frame and its motion cells' spikes by preferred direction (back, front, up, down; T4 and T5 together).
    The watched cells' spikes, frame by frame. And every spike of every neuron: `spikes["who"]` in order,
    frame t's from `spikes["start"][t]` up to `spikes["start"][t + 1]`."""
    net.reset()
    implants = {s: P.Implant(eyes[s], "motion", seed + k, hold=HOLD) for k, s in enumerate(E.SIDES)}
    rested = net._rfc.copy()
    net.no_refractory(np.concatenate([implants[s].inputs() for s in E.SIDES]))
    n = len(frames)
    where = {s: np.full(net.n, -1, dtype=np.int64) for s in E.SIDES}        # neuron -> column, and -> direction
    which = {s: np.full(net.n, -1, dtype=np.int64) for s in E.SIDES}
    for s in E.SIDES:
        e = eyes[s]
        for d, letter in enumerate("abcd"):
            for cells, cols in ((e.t4["T4" + letter], e.t4_column["T4" + letter]), (e.t5["T5" + letter], e.t5_column["T5" + letter])):
                where[s][cells], which[s][cells] = cols, d
    tag = np.full(net.n, -1, dtype=np.int64)
    for k, cells in enumerate(watched.values()):
        tag[cells] = k
    saw = {s: np.zeros((n, eyes[s].columns), np.uint8) for s in E.SIDES}
    motion = {s: np.zeros((n, 4, eyes[s].columns), np.uint8) for s in E.SIDES}
    counts = np.zeros((n, len(watched)), np.int32)
    kicked = np.zeros(n, np.int32)
    fired = []
    for t in range(n):
        picture = E.from_frame(frames[t], width_deg)
        drive = []
        for s in E.SIDES:
            seen = E.see(eyes[s], picture)
            saw[s][t] = np.round(seen * 255)
            cells, strength = implants[s].drive(seen)
            drive.append((implants[s], cells, strength * implants[s].rate() * TICK_MS / 1000 / SLICES))
        parts = []
        for _ in range(SLICES):
            for implant, cells, chance in drive:
                fire = cells[implant.rng.random(len(cells)) < chance]
                kicked[t] += len(fire)
                if len(fire):
                    net.kick(fire)
            parts.append(net.run(STEPS // SLICES)[1])
        who = np.concatenate(parts)
        fired.append(who.astype(np.int32))
        for s in E.SIDES:
            m = which[s][who] >= 0
            np.add.at(motion[s][t], (which[s][who[m]], where[s][who[m]]), 1)
        m = tag[who] >= 0
        counts[t] = np.bincount(tag[who[m]], minlength=len(watched))
    net._rfc[:] = rested
    start = np.concatenate([[0], np.cumsum([len(f) for f in fired])]).astype(np.int64)
    return dict(saw=saw, motion=motion, counts=counts, kicked=kicked, spikes=dict(start=start, who=np.concatenate(fired)))


GROUPS = ("other", "motion", "HS", "LPLC2", "LC4", "DNa02", "DNp01")      # how a neuron is coloured on the page, by this order


def places(at: np.ndarray) -> np.ndarray:
    """Every neuron's marker point about the middle of them all, in tenths of a micrometre: x towards the
    fly's right, y up, as the replay viewer has it."""
    p = (at - at.mean(axis=0)) * np.array([1, -1, 1])
    return np.clip(np.round(p * 10), -32000, 32000).astype("<i2")


def groups(n: int, eyes: dict, watched: dict) -> np.ndarray:
    """For each neuron, its place in GROUPS: the motion cells the software fires, the watched cells, the rest."""
    g = np.zeros(n, np.uint8)
    for e in eyes.values():
        for cells in list(e.t4.values()) + list(e.t5.values()):
            g[cells] = GROUPS.index("motion")
    for name, cells in watched.items():
        g[cells] = GROUPS.index(name.split()[0])
    return g


def game(data_dir: Path, key: str) -> dict:
    """A game of the replay viewer: its record and the paths of its frame sheets."""
    text = (data_dir / f"{key}.js").read_text()
    rec = json.loads(text[text.index("]=") + 2: text.rindex(";")])
    return dict(record=rec, sheets=[data_dir / name for name in rec["sheets"]])


def main(argv: list[str] | None = None) -> int:
    from dives.spiking import brains
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", type=Path, help="the replay viewer's data directory")
    ap.add_argument("key", help="the game, e.g. fly_29")
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=float, default=WIDTH_DEG)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mirror", action="store_true", help="show the footage flipped left to right (a check on the eyes)")
    args = ap.parse_args(argv)
    g = game(args.data, args.key)
    frames = frames_from_sheets(g["sheets"], g["record"]["n"])
    if args.mirror:
        frames = frames[:, :, ::-1]
    table = E._table()
    eyes = {s: E.build(s, table) for s in E.SIDES}
    _, kind, side, at = table
    watched = watch(kind, side)
    net = brains.fly("real", 0, "off").net
    r = show(net, eyes, watched, frames, args.seed, args.width)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, counts=r["counts"], kicked=r["kicked"], **{"spikes.start": r["spikes"]["start"], "spikes.who": r["spikes"]["who"]},
                        place=places(at), group=groups(net.n, eyes, watched),
                        **{f"{s}.{k}": v for s in E.SIDES for k, v in (("saw", r["saw"][s]), ("motion", r["motion"][s]),
                                                                       ("azimuth", eyes[s].azimuth), ("elevation", eyes[s].elevation))})
    totals = {name: int(r["counts"][:, k].sum()) for k, name in enumerate(watched)}
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        key=args.key, frames=len(frames), width_deg=args.width, seed=args.seed, mirror=args.mirror, tick_ms=TICK_MS,
        watched={k: int(len(v)) for k, v in watched.items()}, totals=totals,
        motion={s: [int(x) for x in r["motion"][s].sum(axis=(0, 2))] for s in E.SIDES},
        sees={s: int((r["saw"][s].max(axis=0) > 0).sum()) for s in E.SIDES}, columns={s: eyes[s].columns for s in E.SIDES},
        kicked=int(r["kicked"].sum()), spikes=int(len(r["spikes"]["who"])), neurons=int(net.n), counts=r["counts"].tolist(), kicked_by_frame=r["kicked"].tolist()), indent=1))
    for name, v in totals.items():
        print(name, len(watched[name]), "cells", v, "spikes")
    print("motion spikes by direction (back, front, up, down)", {s: r["motion"][s].sum(axis=(0, 2)).tolist() for s in E.SIDES})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
