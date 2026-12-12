"""Does the fly model see? Moving bars and growing discs shown to one eye through the map of
`dives.fly_doom.eye`, entering the wiring at three depths, with the motion cells and the looming detectors
recorded. Exploration (see `eye`); nothing here is a registered run.

The three depths ("implants"):

- `receptors`: each column's R1-6 photoreceptors fire in proportion to the brightness the column sees.
- `relays`: the first cells that excite what follows. A column's Mi1 fires when it brightens and its Tm1
  when it darkens (the brightening and darkening are worked out in software).
- `motion`: the motion cells themselves. Software works out which way the picture is moving at each column
  and fires the T4 (brightening) and T5 (darkening) cells of that column whose preferred direction it is:
  fully for motion along that direction, by the square of the cosine for motion at an angle to it, and
  not at all for motion across or against it.

The model itself has no chance in it here (learning off, no background input), so the only thing that
differs between repeats is which input spikes the dice give: `--seeds` repeats each showing with fresh
dice, and the summary gives each index as a mean with a 95% interval over those repeats.

    uv run --extra fly python -m dives.fly_doom.eye_probe <out.npz> [--side right] [--levels a,b] [--seeds 5]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import eye as E

TICK_MS, STEPS = 10, 50                       # the picture changes every 10 ms; the model steps every 0.2 ms
TICKS = 100                                    # a one-second stimulus
SETTLE = 20                                    # ticks of the opening picture held still before it moves
LEVELS = ("receptors", "relays", "motion")
STIMULI = ("bar_back", "bar_front", "bar_up", "bar_down", "loom", "recede")
SPAN, BAR, R0, R1 = 50.0, 15.0, 5.0, 60.0     # degrees: a bar's travel either side of centre, its width, a disc's radii
SOFT = 3.0                                     # degrees over which an edge fades: about a column, as an eye's optics blur it
SLICES = 5                                     # a tick is given to the model in 2 ms slices, each with its own input spikes
RECEPTOR_HZ, RELAY_HZ, MOTION_HZ = 200.0, 200.0, 150.0     # firing rate of a fully driven cell
RELAY_GAIN, MOTION_GAIN = 4.0, 150.0
HOLD = 0.8                                     # a relay or motion cell's drive fades by this each tick (about 50 ms)
NEIGHBOURS = 6
DIRECTIONS = {"a": (1.0, 0.0), "b": (-1.0, 0.0), "c": (0.0, 1.0), "d": (0.0, -1.0)}       # (towards the back, up)
WATCHED = ("LPLC2", "LC4", "LPLC1", "HSN", "HSE", "HSS", "DNp01", "DNa02")


def picture(name: str, phase: float, centre: float):
    """Brightness as a function of direction at `phase` 0 to 1: a dark shape on a bright ground.
    `centre` is the azimuth of the eye's middle; "back" is away from straight ahead."""
    away = 1.0 if centre >= 0 else -1.0

    def lum(azimuth, elevation):
        back = (azimuth - centre) * away                       # degrees towards the back of the eye
        if name.startswith("bar"):
            along = {"bar_back": back, "bar_front": -back, "bar_up": elevation, "bar_down": -elevation}[name]
            inside = BAR / 2 - np.abs(along - (-SPAN + 2 * SPAN * phase))
        else:
            radius = R0 + (R1 - R0) * (phase if name == "loom" else 1 - phase)
            inside = radius - np.hypot(back, elevation)
        return 1.0 - np.clip(inside / SOFT + 0.5, 0.0, 1.0)                 # degrees inside the shape -> darkness
    return lum


def gradients(sheet: np.ndarray, k: int = NEIGHBOURS):
    """For each column, its nearest neighbours and the matrix that turns their brightness differences
    into a slope across the sheet (least squares)."""
    d = np.linalg.norm(sheet[:, None] - sheet[None], axis=2)
    near = np.argsort(d, axis=1)[:, 1:k + 1]
    solve = np.stack([np.linalg.pinv(sheet[n] - sheet[i]) for i, n in enumerate(near)])     # (columns, 2, k)
    return near, solve


class Implant:
    """Turns what the columns see, tick by tick, into the neurons to fire this tick."""

    def __init__(self, eye: E.Eye, level: str, seed: int = 0, hold: float = HOLD):
        if level not in LEVELS:
            raise ValueError(f"level: {level}")
        self.eye, self.level, self.rng, self.hold = eye, level, np.random.default_rng([seed, 23]), hold
        self.last = None
        self.near, self.solve = gradients(eye.sheet)

    def inputs(self) -> np.ndarray:
        e = self.eye
        if self.level == "receptors":
            return np.concatenate(e.receptors)
        if self.level == "relays":
            return np.concatenate([e.mi1, e.tm1[e.tm1 >= 0]])
        return np.concatenate(list(e.t4.values()) + list(e.t5.values()))

    def drive(self, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The cells to drive this tick and how hard, 0 to 1 (1 is the depth's full firing rate)."""
        e = self.eye
        last, self.last = (seen if self.last is None else self.last), seen
        change = seen - last
        if self.level == "receptors":
            return np.concatenate(e.receptors), np.repeat(seen, [len(r) for r in e.receptors])
        if self.level == "relays":
            has = e.tm1 >= 0
            now = np.concatenate([np.clip(change, 0, None), np.clip(-change, 0, None)[has]]) * RELAY_GAIN
            cells = np.concatenate([e.mi1, e.tm1[has]])
        else:
            middle = (seen + last) / 2
            slope = np.einsum("cik,ck->ci", self.solve, middle[self.near] - middle[:, None])       # per micrometre
            # brightness falling where it slopes upward means the picture moved up the slope: `flow` points that way
            flow = -change[:, None] * slope
            size = np.linalg.norm(flow, axis=1)
            heading = np.divide(flow, size[:, None], out=np.zeros_like(flow), where=size[:, None] > 0)
            strength = np.clip(size * MOTION_GAIN, 0, 1)
            cells, now = [], []
            for letter, d in DIRECTIONS.items():
                along = strength * np.clip(heading @ np.array(d), 0, None) ** 2                    # full along d, nothing across it
                for group, columns, sign in ((e.t4["T4" + letter], e.t4_column["T4" + letter], 1),
                                             (e.t5["T5" + letter], e.t5_column["T5" + letter], -1)):
                    cells.append(group)
                    now.append(along[columns] * (sign * change[columns] > 0))                      # T4 brightening, T5 darkening
            cells, now = np.concatenate(cells), np.concatenate(now)
        self.held = np.maximum(np.clip(now, 0, 1), self.hold * getattr(self, "held", np.zeros(len(now))))
        return cells, self.held

    def rate(self) -> float:
        return {"receptors": RECEPTOR_HZ, "relays": RELAY_HZ, "motion": MOTION_HZ}[self.level]


def run(net, eye: E.Eye, watched: dict, level: str, stimulus: str, seed: int = 0) -> dict:
    """One stimulus at one depth: what each column saw, the motion cells' spikes by column, the watched cells' counts."""
    net.reset()
    implant = Implant(eye, level, seed)
    rested = net._rfc.copy()                 # the driven cells lose their refractory period for this showing only
    net.no_refractory(implant.inputs())
    centre = float(np.median(eye.azimuth))
    kinds = list(eye.t4) + list(eye.t5)
    where = np.full(net.n, -1, dtype=np.int64)          # neuron -> (kind, column) slot
    which = np.full(net.n, -1, dtype=np.int64)
    for k, name in enumerate(kinds):
        cells, cols = (eye.t4, eye.t4_column) if name in eye.t4 else (eye.t5, eye.t5_column)
        where[cells[name]], which[cells[name]] = cols[name], k
    tag = np.full(net.n, -1, dtype=np.int64)
    for k, cells in enumerate(watched.values()):
        tag[cells] = k
    saw = np.zeros((SETTLE + TICKS, eye.columns), np.uint8)
    motion = np.zeros((SETTLE + TICKS, len(kinds), eye.columns), np.uint8)
    counts = np.zeros((SETTLE + TICKS, len(watched)), np.int32)
    kicked = np.zeros(SETTLE + TICKS, np.int32)
    for t in range(SETTLE + TICKS):
        seen = E.see(eye, picture(stimulus, max(0, t - SETTLE) / (TICKS - 1), centre))
        cells, strength = implant.drive(seen)
        chance = strength * implant.rate() * TICK_MS / 1000 / SLICES
        parts = []
        for _ in range(SLICES):
            fire = cells[implant.rng.random(len(cells)) < chance]
            kicked[t] += len(fire)
            if len(fire):
                net.kick(fire)
            parts.append(net.run(STEPS // SLICES)[1])
        who = np.concatenate(parts)
        saw[t] = np.round(seen * 255)
        m = which[who] >= 0
        np.add.at(motion[t], (which[who[m]], where[who[m]]), 1)
        m = tag[who] >= 0
        counts[t] = np.bincount(tag[who[m]], minlength=len(watched))
    net._rfc[:] = rested
    return dict(saw=saw, motion=motion, counts=counts, kicked=kicked, kinds=kinds)


def index(pref: float, null: float) -> float | None:
    return None if pref + null == 0 else round((pref - null) / (pref + null), 3)


# Student's t, 97.5th percentile, for 1 to 9 degrees of freedom
T_975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262)
OWN = {"a": ("bar_back", "bar_front"), "b": ("bar_front", "bar_back"), "c": ("bar_up", "bar_down"), "d": ("bar_down", "bar_up")}


def spread(values: list) -> dict | None:
    """Mean and 95% t interval of an index over repeats; None if any repeat had no spikes to make one from."""
    if not values or any(v is None for v in values):
        return None
    x = np.asarray(values, float)
    if len(x) == 1:
        return dict(mean=round(float(x[0]), 3), low=None, high=None, repeats=1)
    if len(x) - 1 > len(T_975):
        raise ValueError(f"at most {len(T_975) + 1} repeats")
    half = T_975[len(x) - 2] * x.std(ddof=1) / np.sqrt(len(x))
    return dict(mean=round(float(x.mean()), 3), low=round(float(x.mean() - half), 3), high=round(float(x.mean() + half), 3), repeats=len(x))


def summary(results: dict, watched: tuple) -> dict:
    """For each depth, over the repeats (`results[(depth, stimulus, seed)]`): every motion kind's spikes
    under each stimulus (after the settling, summed over repeats), its preference for its own direction
    over the opposite one, and the watched cells' preference for growing over shrinking and for a bar
    moving towards the back over one moving towards the front. An index is
    worked out within each repeat and given as a mean with an interval."""
    out = {}
    seeds = sorted({k[2] for k in results})
    for level in [l for l in LEVELS if (l, STIMULI[0], seeds[0]) in results]:
        r = {(s, z): results[(level, s, z)] for s in STIMULI for z in seeds}
        kinds = r["loom", seeds[0]]["kinds"]
        total = {(s, z): r[s, z]["motion"][SETTLE:].sum(axis=(0, 2)) for s in STIMULI for z in seeds}
        line = dict(repeats=len(seeds),
                    spikes={k: {s: int(sum(total[s, z][i] for z in seeds)) for s in STIMULI} for i, k in enumerate(kinds)},
                    direction_index={k: spread([index(float(total[OWN[k[-1]][0], z][i]), float(total[OWN[k[-1]][1], z][i])) for z in seeds])
                                     for i, k in enumerate(kinds)},
                    watched={}, kicked={s: int(sum(r[s, z]["kicked"][SETTLE:].sum() for z in seeds)) for s in STIMULI})
        for j, name in enumerate(watched):
            c = {(s, z): int(r[s, z]["counts"][SETTLE:, j].sum()) for s in STIMULI for z in seeds}
            line["watched"][name] = dict(spikes={s: sum(c[s, z] for z in seeds) for s in STIMULI},
                                         loom_index=spread([index(c["loom", z], c["recede", z]) for z in seeds]),
                                         back_index=spread([index(c["bar_back", z], c["bar_front", z]) for z in seeds]))
        out[level] = line
    return out


def main(argv: list[str] | None = None) -> int:
    from dives.spiking import brains
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--side", default="right", choices=E.SIDES)
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--seeds", type=int, default=5, help="repeats of each showing, each with its own draw of input spikes")
    args = ap.parse_args(argv)
    table = E._table()
    eye = E.build(args.side, table)
    _, kind, side, _ = table
    watched = {name: np.flatnonzero((kind == name) & (side == args.side)) for name in WATCHED}
    net = brains.fly("real", 0, "off").net
    results = {}
    levels = args.levels.split(",")
    for level in levels:
        for stimulus in STIMULI:
            for seed in range(args.seeds):
                results[(level, stimulus, seed)] = run(net, eye, watched, level, stimulus, seed)
            print(level, stimulus, "kicked", [int(results[(level, stimulus, z)]["kicked"].sum()) for z in range(args.seeds)],
                  "motion spikes", [int(results[(level, stimulus, z)]["motion"].sum()) for z in range(args.seeds)], flush=True)
    s = summary(results, WATCHED)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, azimuth=eye.azimuth, elevation=eye.elevation, sheet=eye.sheet,
                        **{f"{l}.{st}.{k}": v for (l, st, z), r in results.items() if z == 0 for k, v in r.items() if k != "kinds"})
    placed = dict(columns=eye.columns, l1=int((eye.l1 >= 0).sum()), l2=int((eye.l2 >= 0).sum()), tm1=int((eye.tm1 >= 0).sum()),
                  with_receptors=int(sum(len(r) > 0 for r in eye.receptors)), receptors=int(sum(len(r) for r in eye.receptors)),
                  **{k: int(len(v)) for k, v in {**eye.t4, **eye.t5}.items()})
    args.out.with_suffix(".json").write_text(json.dumps(dict(side=args.side, kinds=results[(levels[0], STIMULI[0], 0)]["kinds"],
                                                              watched={k: len(v) for k, v in watched.items()}, fit=eye.fit,
                                                              placed=placed, summary=s), indent=1))
    for l, x in s.items():
        print(l, "direction index", x["direction_index"])
        for k, v in x["watched"].items():
            print("   ", k, len(watched[k]), v["spikes"], "loom index", v["loom_index"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
