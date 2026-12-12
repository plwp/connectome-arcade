"""The third learning pass as one job that runs to its registered end (README amendment 8).

    uv run --extra fly python -m dives.fly_doom.train_job --out <rows.jsonl> --root <weights and traces>

Four steps in order, each the ordinary `dives.fly_doom.learn` command: train every arm, play the matched
learning-off baseline, score the 50 registered seeds, replay the two yardsticks. Every step skips what the
output file already holds and training resumes from its last save, so the job can be stopped and started
again at any point; when nothing is left it exits. One line a step goes to standard error, beside the
line `learn` prints for each session.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import learn

FROZEN = ("fly_frozen", "worm_frozen", "generic_frozen", "culture_frozen")
DRAWS = 5           # replays of Cortical Labs' random source, each with its own stream


def steps(out: Path, root: Path, workers: int) -> list[list[str]]:
    trained = ",".join(learn.PASS3)
    common = ["--out", str(out), "--root", str(root), "--workers", str(workers)]
    return [["--phase", "train", "--arms", trained, *common],
            ["--phase", "matched", "--arms", trained, *common],
            ["--phase", "test", "--arms", ",".join(FROZEN) + "," + trained, *common],
            ["--phase", "relog", "--arms", "cl_random,reflex", "--relog-draws", str(DRAWS), *common]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=2, help="sessions at once; each is two busy processes")
    args = ap.parse_args(argv)
    for step in steps(args.out, args.root, args.workers):
        phase = step[1]
        rows = sum(1 for _ in args.out.open()) if args.out.exists() else 0
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} step {phase}: starting with {rows} rows on file", file=sys.stderr, flush=True)
        learn.main(step)
    rows = sum(1 for _ in args.out.open())
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} finished: {rows} rows on file", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
