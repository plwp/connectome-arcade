"""Build the page that replays Doom footage shown to both eyes, from a recording of `dives.fly_doom.eye_doom`.

    uv run --extra fly python dives/2026-fly-connectome-doom/eye/build_doom_view.py <recording.npz> <viewer data dir>

Writes `doom.html` beside this file: one page with the recording and the footage inside it.
"""

from __future__ import annotations

import base64
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIDES = ("left", "right")
GROUPS = (dict(id="HS", name="Horizontal-motion cells (HS)", note="prefer front to back in real flies", col="#00e5ff"),
          dict(id="LPLC2", name="Looming detectors (LPLC2)", note="fired by hand in the registered runs", col="#b388ff"),
          dict(id="LC4", name="Looming detectors (LC4)", note="fired by hand in the registered runs", col="#b388ff"),
          dict(id="DNa02", name="Steering neuron (DNa02)", note="read as the turn in the registered runs", col="#ffab00"))
N_REST, SEED = 20000, 1809      # of the neurons that neither fired nor are in a named group, how many are drawn, and the draw's seed
PAINT = ("other", "motion", "HS", "LPLC2", "LC4", "DNa02", "DNp01")      # the recording's groups, in its order (eye_doom.GROUPS)


def pack(a: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()


def brain(z, n: int, paint) -> dict:
    """The brain panel's part of a recording of `n` frames: the neurons drawn (every one that fired or is in a
    named group, and N_REST of the rest for the brain's shape; all of them was slow) and every spike."""
    start, who, group = z["spikes.start"], z["spikes.who"], z["group"]
    if (len(start) != n + 1 or start[-1] != len(who) or z["place"].shape != (len(group), 3) or (len(who) and who.max() >= len(group))
            or (len(group) and group.max() >= len(paint))):
        raise ValueError("the recording's spikes and its neurons do not fit together")
    fired = np.unique(who)
    keep = group != 0
    keep[fired] = True
    rest = np.flatnonzero(~keep)
    keep[np.random.default_rng(SEED).choice(rest, min(N_REST, len(rest)), replace=False)] = True
    drawn = np.flatnonzero(keep)
    local = np.full(len(group), -1, np.int64)
    local[drawn] = np.arange(len(drawn))
    if len(who) and local[who].min() < 0:
        raise ValueError("a neuron that fired is not among those drawn")
    return dict(neurons=int(len(group)), drawn=int(len(drawn)), rest=int(len(rest)), sampled=int(min(N_REST, len(rest))), paint=list(paint),
                 by_group=[int(v) for v in np.bincount(group, minlength=len(paint))], fired=int(len(fired)), spikes=int(len(who)),
                 place=pack(z["place"][drawn].astype("<i2")), group=pack(group[drawn].astype(np.uint8)),
                 start=pack(start.astype("<u4")), who=pack(local[who].astype("<u4")))


def data(npz: Path, viewer: Path) -> dict:
    z = np.load(npz)
    meta = json.loads(npz.with_suffix(".json").read_text())
    text = (viewer / f"{meta['key']}.js").read_text()
    game = json.loads(text[text.index("]=") + 2: text.rindex(";")])
    if meta.get("mirror"):
        raise ValueError("a mirrored showing has no footage to put beside it: the sheets are the game as it was played")
    n = meta["frames"]
    if game["n"] != n or z["counts"].shape[0] != n:
        raise ValueError("the recording and the game are not the same length")
    eyes = {}
    for s in SIDES:
        eyes[s] = dict(columns=int(len(z[f"{s}.azimuth"])), azimuth=[round(float(v), 1) for v in z[f"{s}.azimuth"]],
                       elevation=[round(float(v), 1) for v in z[f"{s}.elevation"]],
                       saw=pack(z[f"{s}.saw"]), motion=pack(np.minimum(z[f"{s}.motion"].astype(int), 255).astype(np.uint8)))
    sheets = ["data:image/webp;base64," + base64.b64encode((viewer / name).read_bytes()).decode() for name in game["sheets"]]
    return dict(key=meta["key"], frames=n, tick_ms=meta["tick_ms"], width_deg=meta["width_deg"], sheet=[10, 100], sheets=sheets,
                eyes=eyes, brain=brain(z, n, PAINT), watched=list(meta["watched"]), cells=meta["watched"], counts=z["counts"].astype(int).tolist(),
                motion={s: int(sum(meta["motion"][s])) for s in SIDES}, groups=list(GROUPS),
                software=dict(left=game["eL"], right=game["eR"]), health=game["health"])


def main(argv: list[str] | None = None) -> int:
    args = argv or sys.argv[1:]
    page = (HERE / "doom_template.html").read_text().replace("/*DATA*/null", json.dumps(data(Path(args[0]), Path(args[1])), separators=(",", ":")))
    (HERE / "doom.html").write_text(page)
    print("doom.html", (HERE / "doom.html").stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
