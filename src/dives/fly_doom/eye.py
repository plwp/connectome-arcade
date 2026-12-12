"""A map from a picture to the fly's eyes, recovered from the wiring: which neurons belong to which of
an eye's ~790 columns, and which way each column looks.

Exploration for the dive's "if it were taken further" list (README section 6), asked for by Pat on
9 December 2026 ("a virtual neural implant in the fly brain ... make the fly's vision neurons process the
pixels"). Nothing here is part of a registered run.

How the map is made, all from FlyWire's wiring and the one marker point its cell table gives each neuron:

1. **Columns.** Each eye has one Mi1 cell a column. A lamina cell L1 gives nearly all its synapses to one
   Mi1, so it belongs to that column; a photoreceptor R1-6 belongs to the column of the L1 it favours; an
   L2 to the column whose photoreceptors it shares; a Tm1 to the column of the L2 it hears most (or, where
   that L2 has no place, of the Mi1 it shares most synapses with); a motion
   cell to the Mi1 (T4a-d) or Tm1 (T5a-d) it hears most. A column holds one cell of each relay kind: where
   two claim it, the one with more synapses behind its claim, and only a cell that holds a place passes
   its column on.
2. **Where a column looks.** The Mi1 marker points lie on a dome that a sphere fits; a column's place on
   the dome is its direction.
3. **Which way round.** On a T4 cell's dendrite Mi9 sits at the tips and Mi4 at the base, and the cell's
   preferred direction runs from the shaft towards the base (Takemura et al. 2017, eLife 6:e24394): that
   is, from its Mi9 towards its Mi4. T4a prefers front-to-back, T4b back-to-front, T4c upward, T4d
   downward (the same paper; Maisak et al. 2013), so the average Mi9-to-Mi4 offset of each kind gives "back" and
   "up" on the dome. That the four come out as two opposite pairs is the check that the map is one.

**Assumptions, not measurements:** the angle between two columns on the dome is taken as the angle between
their lines of sight, and each eye's centre is taken to look `EYE_CENTRE` degrees to its side on the
horizon. Real eyes are not spheres and the true optical axes were not used.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np

from . import connectome as C

EYE_CENTRE = 70.0                 # degrees to the side that the middle of each eye is taken to look
NM = (4.0, 4.0, 40.0)             # nanometres a unit of the cell table's marker coordinates
T4 = ("T4a", "T4b", "T4c", "T4d")
PREFERS = {"T4a": "back", "T4b": "front", "T4c": "up", "T4d": "down"}
SIDES = ("left", "right")


@dataclass(frozen=True)
class Eye:
    side: str
    mi1: np.ndarray               # (k,) the Mi1 neuron of each column
    l1: np.ndarray                # (k,) its L1, or -1
    l2: np.ndarray                # (k,) its L2, or -1
    receptors: tuple              # k arrays: the column's R1-6 photoreceptors
    tm1: np.ndarray               # (k,) its Tm1, or -1
    t4: dict                      # kind -> (m,) T4 neurons ("T4a".."T4d")
    t4_column: dict               # kind -> (m,) the column each belongs to
    t5: dict                      # the same for T5 ("T5a".."T5d"), by the Tm1 each hears most
    t5_column: dict
    sheet: np.ndarray             # (k, 2) micrometres on the dome's tangent plane: towards the back, upward
    azimuth: np.ndarray           # (k,) degrees, right of straight ahead positive
    elevation: np.ndarray         # (k,) degrees, up positive
    fit: dict                     # the sphere and the orientation check

    @property
    def columns(self) -> int:
        return len(self.mi1)


def _table():
    """Cell type, side and marker point (micrometres) for each neuron index of the connectome."""
    con = C.load_connectome()
    index = {int(r): i for i, r in enumerate(con.root_ids)}
    kind, side = np.full(con.n, "", dtype=object), np.full(con.n, "", dtype=object)
    at = np.zeros((con.n, 3))
    with open(C.archive() / C.ANNOTATIONS, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            i = index.get(int(r["root_id"]))
            if i is not None:
                kind[i], side[i] = r["cell_type"] or r["hemibrain_type"], r["side"]
                at[i] = [float(r[k]) * nm / 1000 for k, nm in zip(("pos_x", "pos_y", "pos_z"), NM)]
    return con, kind, side, at


def favourite(pre, post, weight, sources: np.ndarray, targets: np.ndarray, n: int, strength: bool = False,
              merge: bool = False):
    """For each neuron: the target it gives most synapses to, or -1. `sources`, `targets`: boolean masks.
    With `strength`, also how many synapses that is (0 where there is none). With `merge`, a pair listed
    more than once counts as the sum of its lines."""
    m = sources[pre] & targets[post]
    a, b, w = pre[m], post[m], np.abs(weight[m])
    if merge and len(a):
        pairs, back = np.unique(np.c_[a, b], axis=0, return_inverse=True)
        a, b, w = pairs[:, 0], pairs[:, 1], np.bincount(back.ravel(), weights=w)
    if not len(a):                               # no such connection at all: nobody has a favourite
        return (np.full(n, -1, dtype=np.int64), np.zeros(n)) if strength else np.full(n, -1, dtype=np.int64)
    order = np.lexsort((b, -w, a))               # by source, strongest first (ties: lowest target)
    a, b, w = a[order], b[order], w[order]
    first = np.r_[True, a[1:] != a[:-1]]
    out = np.full(n, -1, dtype=np.int64)
    out[a[first]] = b[first]
    if not strength:
        return out
    size = np.zeros(n)
    size[a[first]] = w[first]
    return out, size


def sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares sphere through the points: centre, radius."""
    sol = np.linalg.lstsq(np.c_[2 * points, np.ones(len(points))], (points ** 2).sum(1), rcond=None)[0]
    return sol[:3], float(np.sqrt(sol[3] + (sol[:3] ** 2).sum()))


def centroids(pre, post, weight, sources: np.ndarray, targets: np.ndarray, where: np.ndarray) -> dict:
    """For each target neuron: the synapse-weighted mean of `where` over its inputs from `sources`."""
    m = sources[pre] & targets[post]
    a, b, w = pre[m], post[m], np.abs(weight[m]).astype(float)
    total, count = {}, {}
    for src, dst, x in zip(a, b, w):
        total[dst] = total.get(dst, 0) + where[src] * x
        count[dst] = count.get(dst, 0) + x
    return {k: total[k] / count[k] for k in total}


def build(side: str, table=None) -> Eye:
    con, kind, where_side, at = table or _table()
    mine = where_side == side
    is_ = lambda name: (kind == name) & mine
    mi1 = np.flatnonzero(is_("Mi1"))
    column_of = np.full(con.n, -1, dtype=np.int64)
    column_of[mi1] = np.arange(len(mi1))
    pre, post, w = con.pre, con.post, con.weight

    def one(col_of: np.ndarray, claim: np.ndarray, name: str) -> np.ndarray:
        """A single cell a column: of those that claim it, the one with the strongest claim (ties: the first)."""
        out = np.full(len(mi1), -1, dtype=np.int64)
        idx = np.flatnonzero(is_(name) & (col_of >= 0))
        for i in idx[np.lexsort((-idx, claim[idx]))]:          # weakest first, so the strongest is written last
            out[col_of[i]] = i
        return out

    def placed(cells: np.ndarray) -> np.ndarray:
        """Column of each neuron that holds a column's single place; -1 for every other neuron."""
        out = np.full(con.n, -1, dtype=np.int64)
        out[cells[cells >= 0]] = np.flatnonzero(cells >= 0)
        return out

    # an L1 sits in the column of the Mi1 it favours
    fav, claim = favourite(pre, post, w, is_("L1"), is_("Mi1"), con.n, strength=True)
    l1_col = np.full(con.n, -1, dtype=np.int64)
    l1_col[fav >= 0] = column_of[fav[fav >= 0]]
    l1 = one(l1_col, claim, "L1")
    # a photoreceptor sits in the column of the L1 it favours, if that L1 holds a column
    fav = favourite(pre, post, w, is_("R1-6"), is_("L1"), con.n)
    r_col = np.full(con.n, -1, dtype=np.int64)
    r_col[fav >= 0] = placed(l1)[fav[fav >= 0]]
    # an L2 sits in the column most of its photoreceptors belong to
    l2_col, claim = np.full(con.n, -1, dtype=np.int64), np.zeros(con.n)
    m = is_("R1-6")[pre] & is_("L2")[post] & (r_col[pre] >= 0)
    votes: dict = {}
    for dst, col, x in zip(post[m], r_col[pre[m]], np.abs(w[m])):
        votes.setdefault(dst, {})
        votes[dst][col] = votes[dst].get(col, 0) + x
    for dst, v in votes.items():
        l2_col[dst] = max(sorted(v), key=v.get)
        claim[dst] = v[l2_col[dst]]
    l2 = one(l2_col, claim, "L2")
    # a Tm1 sits in the column of the L2 that gives it most, if that L2 holds a column
    fav, claim = favourite(post, pre, w, is_("Tm1"), is_("L2"), con.n, strength=True)      # roles exchanged: strongest input
    tm1_col = np.full(con.n, -1, dtype=np.int64)
    tm1_col[fav >= 0] = placed(l2)[fav[fav >= 0]]
    by_l2 = tm1_col >= 0
    # failing that (the lamina is incomplete in places), in the column of the Mi1 it shares most synapses with,
    # either way round: a couple of synapses as a rule, so such a claim gives way to any made through an L2
    both = is_("Tm1")[pre] & is_("Mi1")[post], is_("Mi1")[pre] & is_("Tm1")[post]
    fav, size = favourite(np.r_[pre[both[0]], post[both[1]]], np.r_[post[both[0]], pre[both[1]]],
                          np.r_[w[both[0]], w[both[1]]], is_("Tm1"), is_("Mi1"), con.n, strength=True, merge=True)
    direct = (fav >= 0) & ~by_l2
    tm1_col[direct] = column_of[fav[direct]]
    claim = np.where(by_l2, claim + 1e6, size)
    tm1 = one(tm1_col, claim, "Tm1")
    tm1_by_mi1 = int((~by_l2[tm1[tm1 >= 0]]).sum())

    receptors = [[] for _ in mi1]
    for i in np.flatnonzero(is_("R1-6") & (r_col >= 0)):
        receptors[r_col[i]].append(i)

    # the dome
    p = at[mi1]
    centre, radius = sphere(p)
    pole = p.mean(0) - centre
    pole /= np.linalg.norm(pole)
    seed = np.array([0.0, -1.0, 0.0])                       # any tangent basis will do to measure offsets in
    e2 = seed - seed @ pole * pole
    e2 /= np.linalg.norm(e2)
    e1 = np.cross(pole, e2)
    flat = lambda idx: np.c_[(at[idx] - centre) @ e1, (at[idx] - centre) @ e2]
    everywhere = np.c_[(at - centre) @ e1, (at - centre) @ e2]
    offset, agreement, cells = {}, {}, {}
    for name in T4:
        lead = centroids(pre, post, w, is_("Mi9"), is_(name), everywhere)
        trail = centroids(pre, post, w, is_("Mi4"), is_(name), everywhere)
        d = np.array([trail[k] - lead[k] for k in sorted(set(lead) & set(trail))])
        offset[name] = d.mean(0)
        agreement[name] = float(np.linalg.norm((d / np.linalg.norm(d, axis=1, keepdims=True)).mean(0)))
        cells[name] = len(d)
    up2 = offset["T4c"] - offset["T4d"]
    up2 /= np.linalg.norm(up2)
    back2 = offset["T4a"] - offset["T4b"]
    back2 -= back2 @ up2 * up2
    back2 /= np.linalg.norm(back2)
    cos = lambda a, b: float(offset[a] @ offset[b] / np.linalg.norm(offset[a]) / np.linalg.norm(offset[b]))
    up, back = up2[0] * e1 + up2[1] * e2, back2[0] * e1 + back2[1] * e2
    q = (p - centre) / np.linalg.norm(p - centre, axis=1, keepdims=True)
    towards_back = np.degrees(np.arctan2(q @ back, q @ pole))
    elevation = np.degrees(np.arcsin(np.clip(q @ up, -1, 1)))
    towards_back -= np.median(towards_back)               # the middle column is the eye's centre
    azimuth = (-1 if side == "left" else 1) * (EYE_CENTRE + towards_back)

    def heard(names, relay: str, relay_column: np.ndarray):
        """Motion cells by kind, each in the column of the relay cell it hears most."""
        cells, columns = {}, {}
        for name in names:
            fav = favourite(post, pre, w, is_(name), is_(relay), con.n)      # roles exchanged: strongest input
            ok = fav >= 0
            col = np.full(con.n, -1, dtype=np.int64)
            col[ok] = relay_column[fav[ok]]
            idx = np.flatnonzero(is_(name) & (col >= 0))
            cells[name], columns[name] = idx, col[idx]
        return cells, columns

    t4, t4_column = heard(T4, "Mi1", column_of)
    t5, t5_column = heard(tuple(n.replace("4", "5") for n in T4), "Tm1", placed(tm1))
    fit = dict(radius_um=round(radius, 1), residual_um=round(float((np.linalg.norm(p - centre, axis=1) - radius).std()), 1),
               offsets_um={k: [round(float(x), 2) for x in (v @ back2, v @ up2)] for k, v in offset.items()},
               agreement={k: round(v, 2) for k, v in agreement.items()}, cells=cells,
               a_against_b=round(cos("T4a", "T4b"), 2), c_against_d=round(cos("T4c", "T4d"), 2),
               a_against_c=round(cos("T4a", "T4c"), 2), tm1_by_mi1=tm1_by_mi1, handed=round(float(back2[0] * up2[1] - back2[1] * up2[0]), 2))
    return Eye(side, mi1, l1, l2, tuple(np.array(r, dtype=np.int64) for r in receptors), tm1, t4, t4_column, t5, t5_column, np.c_[(p - centre) @ back, (p - centre) @ up], azimuth, elevation, fit)


def both() -> dict:
    table = _table()
    return {side: build(side, table) for side in SIDES}


def see(eye: Eye, picture) -> np.ndarray:
    """What each column sees: `picture(azimuth, elevation)` gives brightness 0 to 1 for arrays of degrees."""
    return np.clip(picture(eye.azimuth, eye.elevation), 0.0, 1.0)


def from_frame(frame: np.ndarray, width_deg: float = 120.0):
    """A picture from a game frame (rows by columns, 0 to 255) centred straight ahead: dark outside it."""
    h, w = frame.shape
    height_deg = width_deg * h / w

    def picture(azimuth, elevation):
        x = (azimuth / width_deg + 0.5) * w
        y = (0.5 - elevation / height_deg) * h
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        out = np.zeros(np.shape(azimuth))
        out[inside] = frame[y[inside].astype(int), x[inside].astype(int)] / 255.0
        return out
    return picture
