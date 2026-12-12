"""Beside the registered tests: does a brain's paddle follow the ball or run from it?

From each session's per-tick trace (ball height, paddle position): the correlation between the two over the
session, and the mean distance from the ball to the paddle's centre. Exploratory; nothing here is a test.

Run: uv run --extra fly python -m dives.pong.fly_track <traces dir> <brain> <out.json>
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .game import PADDLE


def tracking(traces: Path, brain: str) -> dict:
    by = defaultdict(list)
    for path in sorted(traces.glob(f"{brain}.*.npz")):
        t = np.load(path)["tics"].astype(float)
        ball, paddle = t[:, 1], t[:, 2]
        by[path.name.rsplit(".", 2)[0]].append((np.corrcoef(ball, paddle)[0, 1], np.abs(ball - paddle - PADDLE / 2).mean()))
    return {name: dict(sessions=len(v), follows=round(float(np.mean([a for a, _ in v])), 3),
                       off_centre=round(float(np.mean([b for _, b in v])), 1)) for name, v in sorted(by.items())}


def main(argv: list[str] | None = None) -> int:
    traces, brain, out = (argv or sys.argv[1:])[:3]
    Path(out).write_text(json.dumps(tracking(Path(traces), brain), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
