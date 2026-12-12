"""Build the page that replays the "dream": feedback neurons fired with the eyes shown nothing (`dives.fly_doom.dream --film`).

    uv run --extra fly python -m dives.fly_doom.dream --film <dream.npz> --out findings/data/dream_film.json
    uv run --extra fly python dives/2026-fly-connectome-doom/eye/build_dream_view.py <dream.npz> findings/data/dream.json

Writes `dream.html` beside this file. The second file is the experiment's stored result, for the sheep it
was asked for and the scores quoted on the page.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_doom_view as V  # noqa: E402

from dives.fly_doom import dream as M  # noqa: E402

SIDES = ("left", "right")
NEVER = 65535


def data(npz: Path, result: Path) -> dict:
    z = np.load(npz)
    facts = json.loads(result.with_name("dream_film.json").read_text())      # the film's own facts, stored beside the result
    stored = json.loads(result.read_text())
    group = z["group"]
    n = len(group)
    if z["place"].shape != (n, 3) or group.max() >= len(M.PAINT):
        raise ValueError("the film's neurons do not fit together")
    fired = np.unique(np.concatenate([z[f"{name}.who"] for name in M.SHOWINGS]))
    keep = group != 0
    keep[fired] = True
    rest = np.flatnonzero(~keep)
    keep[np.random.default_rng(V.SEED).choice(rest, min(V.N_REST, len(rest)), replace=False)] = True
    drawn = np.flatnonzero(keep)
    local = np.full(n, -1, np.int64)
    local[drawn] = np.arange(len(drawn))
    column = {}
    for s in SIDES:
        column[s] = np.full(n, -1, np.int64)
        column[s][z[f"{s}.mi1"]] = np.arange(len(z[f"{s}.mi1"]))
    showings = {}
    for name in M.SHOWINGS:
        start, who = z[f"{name}.start"], z[f"{name}.who"]
        f = facts["showings"][name]
        if len(start) != f["frames"] + 1 or start[-1] != len(who) or f["spikes"] != len(who):
            raise ValueError(f"{name}: the film and its facts do not fit together")
        frame = np.repeat(np.arange(f["frames"]), np.diff(start))
        lit = {}
        for s in SIDES:                                           # for each column, the frame it first lit in
            first = np.full(len(z[f"{s}.mi1"]), NEVER, np.int64)
            cols = column[s][who]
            np.minimum.at(first, cols[cols >= 0], frame[cols >= 0])
            if int((first < NEVER).sum()) != f[s]["columns_lit"]:
                raise ValueError(f"{name}: the columns lit are not the ones counted")
            lit[s] = V.pack(first.astype("<u2"))
        showings[name] = dict(frames=f["frames"], hz=f["hz"], ms=f["ms"], fired=f["fired"], spikes=f["spikes"], neurons_firing=f["neurons_firing"],
                              columns={s: f[s]["columns_lit"] for s in SIDES}, start=V.pack(start.astype("<u4")), who=V.pack(local[who].astype("<u4")), lit=lit)
    best = stored["sheep"]["best"]
    eyes = {}
    for s in SIDES:
        az, el = z[f"{s}.azimuth"], z[f"{s}.elevation"]
        shape = M.sheep(az, el, centre=tuple(best["centre"]), size=best["size"], mirror=best["mirror"])
        eyes[s] = dict(columns=int(len(az)), azimuth=[round(float(v), 1) for v in az], elevation=[round(float(v), 1) for v in el],
                       sheep=[int(i) for i in np.flatnonzero(shape)])
    return dict(step_ms=facts["step_ms"], neurons=n, drawn=int(len(drawn)), sampled=int(min(V.N_REST, len(rest))), feedback=facts["feedback"], four=facts["four"],
                paint=list(M.PAINT), place=V.pack(z["place"][drawn].astype("<i2")), group=V.pack(group[drawn].astype(np.uint8)),
                order=list(M.SHOWINGS), showings=showings, eyes=eyes,
                sheep=dict(likeness=best["likeness"], oval=stored["sheep"]["plain_oval"]["likeness"], chance_most=stored["sheep"]["chance_most"],
                           sets=stored["sheep"]["sets"], placements=stored["sheep"]["placements"]))


def main(argv: list[str] | None = None) -> int:
    args = argv or sys.argv[1:]
    page = (HERE / "dream_template.html").read_text().replace("/*DATA*/null", json.dumps(data(Path(args[0]), Path(args[1])), separators=(",", ":")))
    (HERE / "dream.html").write_text(page)
    print("dream.html", (HERE / "dream.html").stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
