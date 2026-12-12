"""How a looming object reaches the looming detectors through the model's eye. Exploration, 10 December 2026.

Three questions, one stored answer (`findings/data/eye_looming.json`, read by findings/eye.md):

- **Layout.** Where on the eye do a looming detector's inputs from the four kinds of motion cell sit, relative
  to the middle of all its motion inputs? In the animal each LPLC2 cell takes outward motion from four
  sides of its patch of the eye, which is how it tells a growing disc from a passing edge.
- **Motion alone.** With only the motion cells fired (as `eye_probe`'s deepest implant), at higher rates than
  the probe's 150 a second, what do the detectors and the descending neurons do for a growing disc, a
  shrinking one and passing bars?
- **Dimming.** LC4 takes few synapses from the motion cells. Fired instead where a column darkens are the
  five types it takes most from (`eye_play.DIM_TYPES`).

One eye, one network, one seed a showing.

    uv run --extra fly python -m dives.fly_doom.eye_loom --out dives/2026-fly-connectome-doom/findings/data/eye_looming.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import eye as E
from . import eye_play as Y
from . import eye_probe as P

STIMULI = ("loom", "recede", "bar_back", "bar_front", "bar_up")
WATCHED = ("LPLC2", "LC4", "LPLC1", "HSN", "HSE", "DNp01", "DNp02", "DNp03", "DNp04", "DNp05", "DNp11", "DNa02")
# (motion cells' full rate, dimming cells' full rate, darkening that drives a dimming cell fully is 1 / gain)
SETTINGS = {"motion_150": (150.0, 0.0, 0.0), "motion_400": (400.0, 0.0, 0.0), "motion_1000": (1000.0, 0.0, 0.0),
            "dimming_200": (0.0, 200.0, 4.0), "game": (Y.MOTION_HZ, Y.DIM_HZ, Y.DIM_GAIN)}
ENOUGH, ENOUGH_OF_ONE = 20, 3      # synapses from placed motion cells for a cell to count; from one kind for its offset to count


def layout(con, eye: E.Eye, cells: np.ndarray) -> dict:
    """For `cells`: how much they take from the eye's placed motion cells, and where each kind's share sits.

    An offset is (towards the back, up) in the units of the eye's sheet: the weighted middle of one kind's
    inputs to a cell minus the weighted middle of all four kinds' inputs to it, averaged over cells."""
    column = np.full(con.n, -1, dtype=np.int64)
    letter = np.full(con.n, -1, dtype=np.int64)
    for d, name in enumerate("abcd"):
        for group, columns in ((eye.t4, eye.t4_column), (eye.t5, eye.t5_column)):
            key = [k for k in group if k.endswith(name)][0]
            column[group[key]], letter[group[key]] = columns[key], d
    w = np.abs(con.weight).astype(float)
    into = np.isin(con.post, cells)
    motion = into & (letter[con.pre] >= 0)
    offsets: dict[int, list] = {d: [] for d in range(4)}
    counted = 0
    for c in cells:
        m = motion & (con.post == c)
        if w[m].sum() < ENOUGH:
            continue
        counted += 1
        xy, ww = eye.sheet[column[con.pre[m]]], w[m]
        middle = (xy * ww[:, None]).sum(axis=0) / ww.sum()
        for d in range(4):
            k = letter[con.pre[m]] == d
            if ww[k].sum() >= ENOUGH_OF_ONE:
                offsets[d].append((xy[k] * ww[k][:, None]).sum(axis=0) / ww[k].sum() - middle)
    total = np.bincount(con.post[into], weights=w[into], minlength=con.n)[cells]
    from_motion = np.bincount(con.post[motion], weights=w[motion], minlength=con.n)[cells]
    return dict(cells=int(len(cells)), counted=counted, synapses_in=float(np.median(total)), from_motion_cells=float(np.median(from_motion)),
                excitatory=round(float((con.weight[motion] > 0).mean()), 3) if motion.any() else None,
                offsets={name: dict(cells=len(offsets[d]), back=round(float(np.mean([o[0] for o in offsets[d]])), 2),
                                    up=round(float(np.mean([o[1] for o in offsets[d]])), 2))
                         for d, name in enumerate("abcd") if offsets[d]})


def givers(con, kind: np.ndarray, cells: np.ndarray, top: int = 8) -> list:
    """The types `cells` take most synapses from: [type, synapses], most first."""
    into = np.isin(con.post, cells)
    names, where = np.unique(np.where(kind[con.pre[into]] == None, "?", kind[con.pre[into]]).astype(str), return_inverse=True)   # noqa: E711
    sums = np.bincount(where, weights=np.abs(con.weight[into]))
    order = np.argsort(-sums, kind="stable")[:top]
    return [[str(names[k]), int(sums[k])] for k in order]


def show(net, eye: E.Eye, dims: tuple, watched: dict, stimulus: str, motion_hz: float, dim_hz: float, dim_gain: float, seed: int = 0) -> dict:
    """One of the probe's one-second stimuli to one eye, firing the motion cells and the dimming cells."""
    net.reset()
    implant = P.Implant(eye, "motion", seed)
    rng = np.random.default_rng([seed, 99])
    cells_d, columns = dims
    rested = net._rfc.copy()
    net.no_refractory(np.concatenate([implant.inputs(), cells_d]))
    tag = np.full(net.n, -1, dtype=np.int64)
    for k, cells in enumerate(watched.values()):
        tag[cells] = k
    centre = float(np.median(eye.azimuth))
    counts, kicked = np.zeros(len(watched), dtype=np.int64), [0, 0]
    last, held = None, np.zeros(len(cells_d))
    per_slice = P.TICK_MS / 1000 / P.SLICES
    for t in range(P.SETTLE + P.TICKS):
        seen = E.see(eye, P.picture(stimulus, max(0, t - P.SETTLE) / (P.TICKS - 1), centre))
        cells_m, strength = implant.drive(seen)
        darker = np.zeros(len(seen)) if last is None else np.clip(last - seen, 0.0, None)
        last = seen
        held = np.maximum(np.clip(darker[columns] * dim_gain, 0.0, 1.0), P.HOLD * held)
        for _ in range(P.SLICES):
            moving = cells_m[implant.rng.random(len(cells_m)) < strength * motion_hz * per_slice]
            dimming = cells_d[rng.random(len(cells_d)) < held * dim_hz * per_slice]
            kicked[0] += len(moving)
            kicked[1] += len(dimming)
            fire = np.concatenate([moving, dimming])
            if len(fire):
                net.kick(fire)
            who = net.run(P.STEPS // P.SLICES)[1]
            who = who[tag[who] >= 0]
            counts += np.bincount(tag[who], minlength=len(watched))
    net._rfc[:] = rested
    return dict(fired_motion=kicked[0], fired_dimming=kicked[1], spikes={k: int(v) for k, v in zip(watched, counts) if v})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--side", default="right", choices=E.SIDES)
    args = ap.parse_args(argv)
    table = E._table()
    con, kind, side, _ = table
    eye = E.build(args.side, table)
    of = lambda name, s=args.side: np.flatnonzero((kind == name) & (side == s))      # noqa: E731
    out = dict(side=args.side, settings={k: dict(motion_hz=v[0], dimming_hz=v[1], dimming_gain=v[2]) for k, v in SETTINGS.items()},
               layout={name: layout(con, eye, of(name)) for name in ("LPLC2", "LC4", "LPLC1")},
               givers={name: givers(con, kind, of(name)) for name in ("LPLC2", "LC4")}, showings={})
    dims = Y.dimming_cells(table, eye)
    out["dimming_cells"] = int(len(dims[0]))
    net = Y.network("fly")
    watched = {f"{name} {s}": of(name, s) for name in WATCHED for s in E.SIDES}
    watched = {k: v for k, v in watched.items() if len(v)}
    for setting, (motion_hz, dim_hz, dim_gain) in SETTINGS.items():
        for stimulus in STIMULI:
            out["showings"][f"{setting}:{stimulus}"] = show(net, eye, dims, watched, stimulus, motion_hz, dim_hz, dim_gain)
            print(setting, stimulus, out["showings"][f"{setting}:{stimulus}"], flush=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
