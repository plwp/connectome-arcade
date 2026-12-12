"""Run Pong sessions through the Cortical Labs simulator API and write one row a session.

    uv run --extra fly python -m dives.pong.run --brains culture --conditions stim,frozen --seeds 1-20 \\
        --out dives/2026-dishbrain-pong/findings/data/sessions.jsonl --root <dir outside git>

A row holds the session's rallies as [tic the rally ended, hits]. The full per-tic trace (ball, paddle,
spike counts, site stimulated, event) goes to `<root>/traces/` as a compressed array for every session;
`--replay` seeds also log every spike of every neuron and save the changing connections every five minutes
(the saves take a few extra ticks, so such a session does not play exactly as its unlogged twin). `--spikes`
seeds log the spikes only and play exactly as unlogged.
Sessions already in `--out` are skipped, so a stopped run resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .game import PADDLE, Pong
from .maps import BASELINES, GAIN, layout_of, listen_of
from .session import CONDITIONS, SESSION_TICS, SNAPSHOT_EVERY_TICS, Play

WARMUP_TICS = 200             # two seconds for a brain to settle after the simulator opens
PILOT_SEEDS_FROM = 9000       # seeds from here up are pilots and are never scored
NOISE_RATE_2 = 0.09           # second pass: the noise player's spikes a tick on each side, the pilot replay's rate


def session_name(job: dict) -> str:
    return f"{job['brain']}.{job['config']}.{job['condition']}.s{job['seed']}"


def run_baseline(job: dict) -> dict:
    """No neurons: a paddle that never moves, one moved by coin flips, and one that follows the ball."""
    rules = job.get("rules", 1)
    if rules == 2 and job["brain"] == "tracker":
        raise ValueError("the tracker is a first-pass player: its spikes were sized for a paddle without momentum")
    play = Play(CONDITIONS[job["condition"]], job["seed"], 1.0, trace=bool(job.get("root")), rules=rules)
    rng = np.random.default_rng([job["seed"], 11])
    noise_rate = NOISE_RATE_2 if rules == 2 else 1.0
    for _ in range(job.get("tics", SESSION_TICS)):
        if job["brain"] == "still":
            up = down = 0
        elif job["brain"] == "noise":
            up, down = int(rng.poisson(noise_rate)), int(rng.poisson(noise_rate))
        else:                                               # "tracker": the ceiling
            want = play.game.ball_y - PADDLE / 2 - play.game.paddle
            up, down = (min(int(abs(want)), 8), 0) if want > 0 else (0, min(int(abs(want)), 8))
        play.tic(up, down)
    if play.trace is not None:                # the same per-tic record a brain's session leaves
        out_dir = Path(job["root"]) / "traces"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / f"{session_name(job)}.npz", tics=np.array(play.trace, dtype=np.int16))
    return play.row()


def run_session(job: dict) -> dict:
    t0 = time.time()
    brain, cond = job["brain"], CONDITIONS[job["condition"]]
    if brain in BASELINES:
        row = run_baseline(job)
    else:
        from dives.fly_doom import play as fp
        for attempt in range(fp.START_ATTEMPTS):
            try:
                row = _cl_session(job, cond)
                break
            except TimeoutError:
                if attempt == fp.START_ATTEMPTS - 1:
                    raise
                time.sleep(20)
    row.update(brain=brain, config=job["config"], condition=job["condition"], seed=job["seed"],
               tics=job.get("tics", SESSION_TICS), gain=GAIN.get(brain, 1.0), wall_seconds=round(time.time() - t0, 1))
    print(f"{session_name(job)}: {row['wall_seconds']:.0f}s hits {row['hits']} misses {row['misses']}", file=sys.stderr)
    return row


def _cl_session(job: dict, cond) -> dict:
    from dives.fly_doom import play as fp
    from dives.spiking import brains
    from dives.spiking.protocols import Stimulator

    brain, seed, root = job["brain"], job["seed"], Path(job["root"])
    lay = layout_of(brain, job["config"])
    tics = job.get("tics", SESSION_TICS)
    name = session_name(job)
    os.environ["CL_SDK_ACCELERATED_TIME"] = "1"
    os.environ["CL_SDK_WEBSOCKET"] = "0"
    os.environ.pop("FLY_SPIKE_LOG", None)
    save = root / "weights" / name
    source = None
    if brain == "cl_random":
        os.environ["CL_SDK_RANDOM_SEED"] = str(seed)
    else:
        source = dict(brain=brain, wiring="real", seed=seed if brain == "culture" else 0, mode=cond.mode,
                      load="", save=str(save), layout="pong")
        if job.get("replay") or job.get("spikes"):
            (root / "replay").mkdir(parents=True, exist_ok=True)
            os.environ["FLY_SPIKE_LOG"] = str(root / "replay" / f"spikes_{name}.bin")
    import cl

    if source is None:
        cl.sim.clear_simulator_data_source()
    else:
        from dives.spiking.source import METADATA
        cl.sim.set_simulator_data_source("dives.spiking.source:factory", config=source,
                                         metadata=cl.sim.SimulatorDataSourceMetadata(**METADATA))
    up, down = set(lay.up), set(lay.down)
    play = Play(cond, seed, GAIN[brain], sites=len(lay.sites), trace=True, rules=job.get("rules", 1),
                listen=listen_of(brain) if job.get("rules", 1) == 2 else 1.0)
    every = tuple(sorted({ch for site in lay.sites for ch in site}))
    with cl.open() as neurons:
        fp._patient(neurons)
        pid = fp.producer_pid(neurons)
        out = Stimulator(cl, neurons)
        ticks = iter(neurons.loop(ticks_per_second=100))

        def snapshot(k) -> int:
            want = Path(f"{save}.npy")
            want.unlink(missing_ok=True)
            out.send((brains.SAVE,))
            for _ in range(2000):
                if want.exists():
                    break
                next(ticks)
            else:
                raise RuntimeError(f"the source did not save {want}")
            got = {int(c): v for c, v in json.loads(Path(f"{save}.json").read_text()).items()}
            if job.get("replay"):
                shutil.copy(want, root / "replay" / f"weights_{name}.{k}.npy")
            return sum(v for c, v in out.sent.items() if c != brains.SAVE) - sum(v for c, v in got.items() if c != brains.SAVE)

        if source is not None:
            for _ in range(WARMUP_TICS):
                next(ticks)
            if job.get("replay"):
                snapshot(0)
        for i in range(tics):
            tick = next(ticks)
            u = d = 0
            for spike in tick.analysis.spikes:
                u += spike.channel in up
                d += spike.channel in down
            for kind, site, pulses, hz in play.tic(u, d):
                if kind == "site":
                    out.send(lay.sites[site], pulses, hz)
                elif kind == "all":
                    out.send(every, pulses, hz)
                else:
                    out.send((brains.REWARD,))
            if job.get("replay") and source is not None and (i + 1) % SNAPSHOT_EVERY_TICS == 0 and i + 1 < tics:
                snapshot((i + 1) // SNAPSHOT_EVERY_TICS)
        row = play.row()
        if source is not None:
            row["pulses_lost"] = snapshot("end")
    fp.reap(pid)
    out_dir = root / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", tics=np.array(play.trace, dtype=np.int16))
    return row


def append(path: Path, row: dict) -> None:
    """Add one session to the file, alone at the file (two runs may share it) and only beside sessions played
    under the same rules."""
    import fcntl
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        other = sorted({json.loads(line).get("rules", 1) for line in fh if line.strip()} - {row.get("rules", 1)})
        if other:
            raise SystemExit(f"{path} holds sessions played under rules {other}; this one is rules {row.get('rules', 1)}")
        fh.seek(0, 2)
        fh.write(json.dumps(row) + "\n")


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--brains", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--configs", default="straight")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path, help="where traces, weights and replay logs go (not git)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--replay", default="", help="seeds that also log every spike and weight snapshots")
    ap.add_argument("--spikes", default="", help="seeds that log every spike and nothing else: the session plays "
                    "exactly as it does unlogged")
    ap.add_argument("--rules", type=int, default=1, choices=(1, 2), help="2: the second pass's game (amendment A1)")
    ap.add_argument("--game-check", type=Path, default=None, help="rules 2: the file holding the registered noise "
                    "sessions that show the game matches the paper's (amendment A1.5); default --out")
    ap.add_argument("--pilot-tics", type=int, default=None, help="pilots only: a shorter session")
    args = ap.parse_args(argv)
    done = set()
    if args.out.exists():
        had = [json.loads(line) for line in args.out.read_text().splitlines()]
        other = sorted({r.get("rules", 1) for r in had} - {args.rules})
        if other:
            raise SystemExit(f"{args.out} holds sessions played under rules {other}; this run is rules {args.rules}")
        done = {(r["brain"], r["config"], r["condition"], r["seed"]) for r in had}
    registered = min(parse_seeds(args.seeds)) < PILOT_SEEDS_FROM
    if args.rules == 2 and registered and args.pilot_tics:
        raise SystemExit("a shortened session is a pilot: under rules 2 it takes a pilot seed (9000 or above)")
    if args.rules == 2 and registered and set(args.brains.split(",")) - set(BASELINES):
        from .analyse import game_check, load
        where = args.game_check or args.out
        check = game_check(load(where)) if where.exists() else dict(passed=False, why=f"{where} does not exist")
        if not check["passed"]:
            raise SystemExit(f"amendment A1.5: no brain plays before the game is checked ({check['why']})")
    replay = set(parse_seeds(args.replay)) if args.replay else set()
    spikes = set(parse_seeds(args.spikes)) if args.spikes else set()
    jobs = []
    for brain in args.brains.split(","):
        for config in (["straight"] if brain in BASELINES else args.configs.split(",")):
            for condition in args.conditions.split(","):
                for seed in parse_seeds(args.seeds):
                    if (brain, config, condition, seed) in done:
                        continue
                    job = dict(brain=brain, config=config, condition=condition, seed=seed, root=str(args.root),
                               replay=seed in replay, spikes=seed in spikes, rules=args.rules)
                    if args.pilot_tics:
                        job["tics"] = args.pilot_tics
                    jobs.append(job)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (args.root / "weights").mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(run_session, jobs, chunksize=1):
            append(args.out, row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
