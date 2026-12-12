"""Can the fly model be made to dream? Neurons that run from the brain back into the eyes are fired with the
eyes shown nothing, and the eye columns are read for a picture.

Exploration, 10 December 2026 (findings/dream.md). Not a registered run; an aside, tried once.

- **What is fired.** The "visual centrifugal" neurons of the FlyWire annotation table: cells whose output
  goes from the central brain into the optic lobes. Each is given random spikes at a set rate. In one
  showing the whole central brain is fired instead. Nothing in the eyes is touched.
- **What is read.** The Mi1 cell of every eye column (`eye.build`): a spike there is a lit column. The
  picture is which columns lit, at the place each looks.
- **The sheep.** A sheep's outline is laid on the eyes and every set of the neurons that can light a column
  by themselves is fired; the best match is kept, wherever on the eyes the sheep is put.

    uv run --extra fly python -m dives.fly_doom.dream --out findings/data/dream.json --chart findings/charts/dream.png
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from . import eye as E

STEP_MS, STEPS = 2, 10                       # input spikes are drawn every 2 ms, ten model steps of 0.2 ms
GENTLE, HARD = (100.0, 300), (400.0, 500)    # spikes a second and milliseconds: the two strengths tried
PAINTERS = "OA-AL2b2"                        # the type found, in a first look, to light columns by itself (see the write-up)
SHUFFLES = 200


def drive(net, cells: np.ndarray, hz: float, ms: int, seed: int = 0, by_step: bool = False):
    """Fire `cells` at random, `hz` spikes a second each, for `ms` milliseconds from rest. Returns the neuron
    of every spike, the fired cells' own among them; with `by_step`, one array for each STEP_MS instead."""
    net.reset()
    rng = np.random.default_rng(seed)
    rested = net._rfc.copy()
    net.no_refractory(cells)
    out = []
    for _ in range(ms // STEP_MS):
        fire = cells[rng.random(len(cells)) < hz * STEP_MS / 1000]
        if len(fire):
            net.kick(fire)
        out.append(net.run(STEPS)[1])
    net._rfc[:] = rested
    if by_step:
        return out
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def picture(eyes: dict, who: np.ndarray) -> dict:
    """Spikes of each column's Mi1, for each eye."""
    out = {}
    for s in E.SIDES:
        at = np.full(int(max(eyes[s].mi1.max(), who.max(initial=0))) + 1, -1, dtype=np.int64)
        at[eyes[s].mi1] = np.arange(eyes[s].columns)
        cols = at[who]
        out[s] = np.bincount(cols[cols >= 0], minlength=eyes[s].columns)
    return out


def sheep(azimuth, elevation, centre=(70.0, 0.0), size: float = 1.0, mirror: bool = False) -> np.ndarray:
    """True where a sheep seen side-on covers the direction: a body, a head, four legs and a tail. About 70
    degrees long and 60 tall at size 1, its middle at `centre` (degrees: to the right, up)."""
    x = (np.asarray(azimuth, float) - centre[0]) / size * (-1 if mirror else 1)
    y = (np.asarray(elevation, float) - centre[1]) / size
    body = (x / 26.0) ** 2 + ((y - 6.0) / 16.0) ** 2 <= 1
    head = ((x - 30.0) / 9.0) ** 2 + ((y - 16.0) / 8.0) ** 2 <= 1
    legs = np.zeros(np.shape(x), bool)
    for at in (-18.0, -8.0, 8.0, 18.0):
        legs |= (np.abs(x - at) <= 3.0) & (y <= -6.0) & (y >= -30.0)
    tail = ((x + 29.0) / 5.0) ** 2 + ((y - 10.0) / 4.0) ** 2 <= 1
    return body | head | legs | tail


def oval(azimuth, elevation, centre=(70.0, 0.0), size: float = 1.0, mirror: bool = False) -> np.ndarray:
    """A plain oval about as large as the sheep, for comparison: no head, no legs."""
    x, y = (np.asarray(azimuth, float) - centre[0]) / size, (np.asarray(elevation, float) - centre[1]) / size
    return (x / 34.0) ** 2 + (y / 24.0) ** 2 <= 1


def likeness(lit: np.ndarray, shape: np.ndarray) -> float:
    """How alike two yes-or-no pictures over the same columns are: their correlation, 1 for the same picture,
    about 0 for unrelated ones. 0 if either is all one value."""
    a, b = np.asarray(lit, float), np.asarray(shape, float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def placements() -> list[dict]:
    """Where the sheep is tried: across both eyes' fields, at three sizes, facing either way."""
    return [dict(centre=(float(a), float(e)), size=z, mirror=m) for a in range(-110, 111, 20) for e in (-20, 0, 20)
            for z in (0.7, 1.0, 1.3) for m in (False, True)]


def best_sheep(azimuth: np.ndarray, elevation: np.ndarray, pictures: dict, outline=sheep) -> dict:
    """The picture and placement most like a sheep (or another `outline`). `pictures`: name -> lit columns
    (both eyes, end to end)."""
    best, top = {}, -2.0
    for where in placements():
        shape = outline(azimuth, elevation, **where)
        if shape.sum() < 10:
            continue
        for name, lit in pictures.items():
            r = likeness(lit, shape)
            if r > top:
                top, best = r, dict(likeness=round(r, 3), picture=name, columns_in_sheep=int(shape.sum()), **where)
    return best


def by_chance(azimuth, elevation, pictures: dict, eye: np.ndarray, shuffles: int = SHUFFLES, seed: int = 0) -> list[float]:
    """The best likeness when each picture's lit columns are dealt out at random within each eye instead:
    each eye keeps its number lit, and loses where in the eye they were. `eye`: True for the left eye's columns."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(shuffles):
        dealt = {}
        for name, lit in pictures.items():
            d = np.array(lit)
            for part in (eye, ~eye):
                d[part] = rng.permutation(d[part])
            dealt[name] = d
        out.append(best_sheep(azimuth, elevation, dealt)["likeness"])
    return out


def _lit(p: dict) -> dict:
    return {s: dict(columns_lit=int((p[s] > 0).sum()), spikes=int(p[s].sum())) for s in E.SIDES}


def run(net, shuffled, eyes: dict, kind: np.ndarray, side: np.ndarray, group: np.ndarray, con) -> tuple[dict, dict]:
    """Everything tried, as facts to store, and the pictures to draw."""
    back = np.flatnonzero(group == "visual_centrifugal")
    painters = back[kind[back] == PAINTERS]
    central = np.flatnonzero(group == "central")
    both = lambda p: np.concatenate([p[s] > 0 for s in E.SIDES])      # noqa: E731
    out = dict(columns={s: eyes[s].columns for s in E.SIDES}, feedback_neurons=int(len(back)), central_neurons=int(len(central)),
               gentle=dict(hz=GENTLE[0], ms=GENTLE[1]), hard=dict(hz=HARD[0], ms=HARD[1]))
    out["gentle_feedback"] = _lit(picture(eyes, drive(net, back, *GENTLE)))
    out["gentle_central"] = _lit(picture(eyes, drive(net, central, *GENTLE)))
    who = drive(net, back, *HARD)
    dream = picture(eyes, who)
    again = picture(eyes, drive(net, back, *HARD, seed=1))
    others = who[~np.isin(who, back)]
    out["hard_feedback"] = _lit(dream)
    out["hard_feedback"]["others_firing"] = int(len(np.unique(others)))
    out["hard_feedback_again"] = dict(_lit(again), same_columns={s: int(((dream[s] > 0) & (again[s] > 0)).sum()) for s in E.SIDES})
    out["hard_without_painters"] = _lit(picture(eyes, drive(net, back[~np.isin(back, painters)], *HARD)))
    out["hard_shuffled_wiring"] = _lit(picture(eyes, drive(shuffled, back, *HARD)))
    # why those columns: the synapses each column's Mi1 takes from the painters
    given = np.zeros(con.n)
    m = np.isin(con.pre, painters)
    np.add.at(given, con.post[m], np.abs(con.weight[m]))
    out["painters"] = dict(type=PAINTERS, neurons=[dict(index=int(c), side=str(side[c])) for c in painters], synapses={})
    for s in E.SIDES:
        syn, lit = given[eyes[s].mi1], dream[s] > 0
        out["painters"]["synapses"][s] = dict(lit_median=float(np.median(syn[lit])), unlit_median=float(np.median(syn[~lit])),
                                              correlation=round(float(np.corrcoef(syn, dream[s])[0, 1]), 2))
    # every set of the painters, and the sheep
    sets = {}
    for k in range(1, len(painters) + 1):
        for chosen in itertools.combinations(range(len(painters)), k):
            sets["+".join(str(i) for i in chosen)] = picture(eyes, drive(net, painters[list(chosen)], *HARD))
    out["sets"] = {name: _lit(p) for name, p in sets.items()}
    azimuth = np.concatenate([eyes[s].azimuth for s in E.SIDES])
    elevation = np.concatenate([eyes[s].elevation for s in E.SIDES])
    flat = {name: both(p) for name, p in sets.items()}
    best = best_sheep(azimuth, elevation, flat)
    eye = np.concatenate([np.full(eyes[s].columns, s == "left") for s in E.SIDES])      # one whole eye and not the other
    chance = by_chance(azimuth, elevation, flat, eye)
    shape = sheep(azimuth, elevation, **{k: best[k] for k in ("centre", "size", "mirror")})
    lit = flat[best["picture"]]
    inside = dict(lit_in_sheep=int((lit & shape).sum()), lit_in_its_eye=int((lit & eye).sum() if shape[eye].any() else (lit & ~eye).sum()),
                  columns_in_its_eye=int(eye.sum() if shape[eye].any() else (~eye).sum()))
    out["sheep"] = dict(best=best, placements=len(placements()), sets=len(sets), shuffles=len(chance),
                        chance_median=round(float(np.median(chance)), 3), chance_most=round(float(max(chance)), 3),
                        chance_at_least_as_alike=int(sum(c >= best["likeness"] for c in chance)),
                        plain_oval=best_sheep(azimuth, elevation, flat, oval), **inside,
                        one_whole_eye=round(max(abs(likeness(lit, eye)) for lit in flat.values()), 3))
    where = {k: best[k] for k in ("centre", "size", "mirror")}
    shown = dict(azimuth=azimuth, elevation=elevation, dream=both(dream), best=flat[best["picture"]],
                 sheep=sheep(azimuth, elevation, **where))
    return out, shown


PAINT = ("other", "feedback", "four", "column")      # how a neuron is coloured on the page, by this order
SHOWINGS = ("gentle", "hard", "four")


def film(net, eyes: dict, kind: np.ndarray, group: np.ndarray, at: np.ndarray) -> tuple[dict, dict]:
    """Three of the showings again, kept step by step for the page that replays them: every feedback neuron
    fired gently, the same fired hard, and the four painters alone fired hard. Same dice as `run`."""
    from .eye_doom import places
    back = np.flatnonzero(group == "visual_centrifugal")
    painters = back[kind[back] == PAINTERS]
    paint = np.zeros(net.n, np.uint8)
    for s in E.SIDES:
        paint[eyes[s].mi1] = PAINT.index("column")
    paint[back] = PAINT.index("feedback")
    paint[painters] = PAINT.index("four")
    arrays = dict(place=places(at), group=paint)
    for s in E.SIDES:
        arrays[f"{s}.mi1"], arrays[f"{s}.azimuth"], arrays[f"{s}.elevation"] = eyes[s].mi1, eyes[s].azimuth, eyes[s].elevation
    facts = dict(step_ms=STEP_MS, neurons=int(net.n), feedback=int(len(back)), four=int(len(painters)), showings={})
    for name, (cells, (hz, ms)) in zip(SHOWINGS, ((back, GENTLE), (back, HARD), (painters, HARD))):
        steps = drive(net, cells, hz, ms, by_step=True)
        who = np.concatenate(steps)
        arrays[f"{name}.start"] = np.concatenate([[0], np.cumsum([len(x) for x in steps])]).astype(np.int64)
        arrays[f"{name}.who"] = who.astype(np.int32)
        facts["showings"][name] = dict(hz=hz, ms=ms, frames=len(steps), fired=int(len(cells)), spikes=int(len(who)),
                                       neurons_firing=int(len(np.unique(who))), **_lit(picture(eyes, who)))
    return arrays, facts


def chart(shown: dict, facts: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    az, el = shown["azimuth"], shown["elevation"]
    panels = (("The sheep it was asked for", shown["sheep"], "#ffab00"),
              ("Every feedback neuron fired hard: the columns that lit", shown["dream"], "#00e5ff"),
              (f"The nearest it came to the sheep (likeness {facts['sheep']['best']['likeness']}; 1 would be the sheep)", shown["best"], "#00e5ff"))
    for ax, (title, lit, colour) in zip(axes, panels):
        ax.set_facecolor("#050510")
        ax.scatter(az[~lit], el[~lit], s=6, color="#2a3150")
        ax.scatter(az[lit], el[lit], s=14, color=colour)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("up (degrees)")
        ax.set_aspect("equal")
    axes[-1].set_xlabel("degrees to the right of straight ahead: the left eye's field on the left, the right eye's on the right")
    fig.suptitle("A simulated fly's eyes with nothing shown to them. Each dot is one eye column.", x=0.02, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    from . import connectome as C
    from . import eye_play as Y
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chart", type=Path)
    ap.add_argument("--film", type=Path, help="instead: record three showings step by step to this .npz, for the page")
    args = ap.parse_args(argv)
    table = E._table()
    con, kind, side, _ = table
    ann = C.load_annotations()
    group = np.array([ann.get(int(r), {}).get("super_class", "") for r in con.root_ids], dtype=object)
    eyes = {s: E.build(s, table) for s in E.SIDES}
    if args.film:
        arrays, facts = film(Y.network("fly"), eyes, kind, group, table[3])
        np.savez_compressed(args.film, **arrays)
        args.out.write_text(json.dumps(facts, indent=1) + "\n")
        print(json.dumps(facts["showings"]))
        return 0
    facts, shown = run(Y.network("fly"), Y.network("shuffled"), eyes, kind, side, group, con)
    args.out.write_text(json.dumps(facts, indent=1) + "\n")
    if args.chart:
        chart(shown, facts, args.chart)
    print(json.dumps({k: facts[k] for k in ("gentle_feedback", "hard_feedback", "hard_without_painters", "hard_shuffled_wiring", "sheep")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
