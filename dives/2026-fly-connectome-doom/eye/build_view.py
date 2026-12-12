"""Build the eye-map replay page from a probe recording (`dives.fly_doom.eye_probe ... --levels motion`).

    uv run --extra fly python dives/2026-fly-connectome-doom/eye/build_view.py <probe.npz>

Writes `index.html` beside this file: one page with the recording inside it.
"""

from __future__ import annotations

import base64
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STIMULI = ("bar_back", "bar_front", "bar_up", "bar_down", "loom", "recede")
LETTERS = "abcd"                       # preferred direction: back, front, up, down


def pack(a: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()


def data(npz: Path) -> dict:
    z = np.load(npz)
    meta = json.loads(npz.with_suffix(".json").read_text())
    kinds, watched = meta["kinds"], list(meta["watched"])
    out = dict(side=meta["side"], columns=int(len(z["azimuth"])), watched=watched, cells=meta["watched"], fit=meta["fit"],
               azimuth=[round(float(v), 1) for v in z["azimuth"]], elevation=[round(float(v), 1) for v in z["elevation"]],
               summary=meta["summary"]["motion"], stimuli={})
    for s in STIMULI:
        motion = z[f"motion.{s}.motion"].astype(int)                      # ticks, kinds, columns; widened, so sums do not wrap
        by_direction = np.stack([sum(motion[:, kinds.index(f"{t}{c}")] for t in ("T4", "T5")) for c in LETTERS], axis=1)
        out["stimuli"][s] = dict(ticks=int(motion.shape[0]), saw=pack(z[f"motion.{s}.saw"]),
                                 motion=pack(np.minimum(by_direction, 255).astype(np.uint8)),
                                 counts=z[f"motion.{s}.counts"].astype(int).tolist())
    return out


def main(argv: list[str] | None = None) -> int:
    npz = Path((argv or sys.argv[1:])[0])
    page = (HERE / "template.html").read_text().replace("/*DATA*/null", json.dumps(data(npz), separators=(",", ":")))
    (HERE / "index.html").write_text(page)
    print("index.html", (HERE / "index.html").stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
