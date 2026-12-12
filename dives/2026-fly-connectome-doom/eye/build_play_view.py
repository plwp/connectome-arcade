"""Build the page that replays a game the fly model played through its own eyes, from a film of `dives.fly_doom.eye_film`.

    uv run --extra fly python dives/2026-fly-connectome-doom/eye/build_play_view.py <film.npz> <findings/data/eye_play.json>

Writes `play.html` beside this file: one page with the film inside it. The second file is the fifty games'
scores, for the lines that say how this game sits among them.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_doom_view as V  # noqa: E402

SIDES = ("left", "right")
GROUPS = (dict(id="LC4", name="Looming detectors (LC4)", note="hear the dimming cells; not touched by the software", col="#b388ff"),
          dict(id="LPLC2", name="Looming detectors (LPLC2)", note="hear the motion cells; not touched by the software", col="#b388ff"),
          dict(id="escape", name="Escape neurons (DNp02, 03, 04, 05, 11)", note="read as the step", col="#ffab00"))
PAINT = ("other", "motion", "dimming", "LPLC2", "LC4", "escape", "DNp01")      # the film's groups, in its order (eye_film.GROUPS)
SHEET = (10, 100)                                                                # frames across a sheet, and frames a sheet
QUALITY = 55


def sheets(frames: np.ndarray) -> list[str]:
    """The game's screens as pictures the page can cut frames from: SHEET[1] frames a sheet, SHEET[0] across."""
    from PIL import Image
    across, per = SHEET
    n, h, w = frames.shape
    out = []
    for k in range(0, n, per):
        part = frames[k:k + per]
        sheet = np.zeros((-(-len(part) // across) * h, across * w), np.uint8)
        for i, f in enumerate(part):
            sheet[(i // across) * h:(i // across + 1) * h, (i % across) * w:(i % across + 1) * w] = f
        raw = io.BytesIO()
        Image.fromarray(sheet).save(raw, "WEBP", quality=QUALITY)
        out.append("data:image/webp;base64," + base64.b64encode(raw.getvalue()).decode())
    return out


def fifty(scores: dict, rows: Path, seed: int) -> dict:
    """How the fifty games went, and standing still in this one."""
    arms = scores["arms"]
    c = next(c for c in scores["comparisons"] if (c["first"], c["second"]) == ("eyes", "still"))
    still = [json.loads(line) for line in rows.read_text().splitlines()]
    this = [r["survived"] for r in still if r["arm"] == "still" and r["seed"] == seed and r.get("phase", "test") == "test"]
    if len(this) != 1:
        raise ValueError(f"no one game of standing still on seed {seed}")
    return dict(games=arms["eyes"]["games"], mean=arms["eyes"]["mean"], still=arms["still"]["mean"], equal=c["seeds_equal"], still_this=this[0])


def data(npz: Path, scores: Path) -> dict:
    z = np.load(npz)
    meta = json.loads(npz.with_suffix(".json").read_text())
    n = meta["frames"]
    if z["frames"].shape != (n, 240, 320) or z["counts"].shape[0] != n or meta["row"]["survived"] != n:
        raise ValueError("the film and its facts are not the same length")
    eyes = {}
    for s in SIDES:
        fired = z[f"{s}.fired"]
        if fired.shape != (n, 5, len(z[f"{s}.azimuth"])):
            raise ValueError("what the software fired does not fit the eye")
        eyes[s] = dict(columns=int(len(z[f"{s}.azimuth"])), azimuth=[round(float(v), 1) for v in z[f"{s}.azimuth"]],
                       elevation=[round(float(v), 1) for v in z[f"{s}.elevation"]], saw=V.pack(z[f"{s}.saw"]), motion=V.pack(fired))
    return dict(seed=meta["seed"], frames=n, tick_ms=meta["tick_ms"], survived=meta["row"]["survived"], row=meta["row"], sheet=list(SHEET),
                sheets=sheets(z["frames"]), eyes=eyes, brain=V.brain(z, n, PAINT), watched=list(meta["watched"]), cells=meta["watched"],
                counts=z["counts"].astype(int).tolist(), groups=list(GROUPS), software=meta["software"],
                motion={s: int(sum(meta["fired"][s][:4])) for s in SIDES}, dimming={s: int(meta["fired"][s][4]) for s in SIDES},
                steps=z["steps"].astype(int).tolist(), health=z["health"].astype(int).tolist(), balls=z["balls"].astype(int).tolist(),
                fifty=fifty(json.loads(scores.read_text()), scores.with_name("eye_play_rows.jsonl"), meta["seed"]))


def main(argv: list[str] | None = None) -> int:
    args = argv or sys.argv[1:]
    page = (HERE / "play_template.html").read_text().replace("/*DATA*/null", json.dumps(data(Path(args[0]), Path(args[1])), separators=(",", ":")))
    (HERE / "play.html").write_text(page)
    print("play.html", (HERE / "play.html").stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
