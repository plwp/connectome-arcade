"""Run the arms of the experiment and write one row per episode.

Arms that need no neurons (random, still, reflex) call the game directly. Arms with neurons go through
the Cortical Labs API exactly as a CL1 program would: `cl.open()`, `neurons.loop()`, `neurons.stim()`,
`tick.analysis.spikes`. What sits behind the API is the only thing that differs:

    cl_random     cl-sdk's built-in random source (it does not answer stimulation)
    fly           the FlyWire model (flysource.py), DNa02 decoder
    fly_steer4    the same, decoder over four steering descending-neuron types
    fly_mirror    the same as fly, with the decoder's left and right swapped
    fly_shuffled  the same as fly, with the connectome's targets permuted
    fly_lateral   exploratory: the same as fly, with each connection's side scrambled

One game tic is 699 samples of the 25 kHz clock (cl-sdk rounds 25,000 / 35.71 down; 27.96 ms of model time).

A session keeps one `neurons.loop()` running from its first episode to its last (`session_ticks`). The
first run opened a new loop for every episode and every rest, and where a new loop starts depends on how
far the simulator's producer process has got, so repeats of one episode could differ by a tic or two
(README amendment 4). Inside one loop every pulse is handed over before the tick it belongs to is asked for.

Per-tic logging for the replay viewer (`ViewLog`) is switched on by environment variables and changes
nothing that is played: FLY_VIEW_LOG (a directory), FLY_VIEW_SEEDS (comma-separated), and FLY_SPIKE_LOG
(a file the source appends every spike of every neuron to).

Run: uv run --extra fly python -m dives.fly_doom.play --arms random,fly --seeds 1-60 --out episodes.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections import deque
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .channels import DECODERS, EXPLORE_DECODERS, STIM_LEFT, STIM_RIGHT
from .game import LEFT, RIGHT, STAY, TakeCover
from .vision import LoomEncoder

FRAMES_PER_TIC = 700
TICS_PER_SECOND = 25_000 / FRAMES_PER_TIC
# Encoder constants, set from looming energy under random play on seeds 1000 to 1019 (not test seeds):
ENERGY_FLOOR = 0.005    # the 75th percentile; below it nothing is sent
ENERGY_FULL = 0.18      # the 95th percentile; at or above it the channel gets the top rate
MAX_PULSES_PER_TIC = 4  # 143 Hz, under the API's 200 Hz limit
DECODE_WINDOW_TICS = 4  # 112 ms
REST_TICS = 20          # silence between episodes (560 ms) so one episode cannot leak into the next
SHUFFLE_SEED = 1809

PLAIN_ARMS = ("random", "still", "reflex")
CL_ARMS = {
    "cl_random": dict(source=None, decoder="dna02", mirror=False),
    "fly": dict(source="fly", decoder="dna02", mirror=False),
    "fly_steer4": dict(source="fly", decoder="steer4", mirror=False),
    "fly_mirror": dict(source="fly", decoder="dna02", mirror=True),
    "fly_shuffled": dict(source="shuffled", decoder="dna02", mirror=False),
    # exploratory, added after the run and after review: left and right scrambled, pathways kept
    "fly_lateral": dict(source="lateral", decoder="dna02", mirror=False),
    # exploratory, 10 December 2026: the read-out moved to the descending neurons the looming detectors drive hardest
    "fly_escape": dict(source="fly", decoder="escape", mirror=False, explore=True),
    "fly_escape_swapped": dict(source="fly", decoder="escape_swapped", mirror=False, explore=True),
    "fly_shuffled_escape": dict(source="shuffled", decoder="escape", mirror=False, explore=True),
    "toy": dict(source="toy", decoder="dna02", mirror=False),
}


class ViewLog:
    """Replay logging only (not part of the experiment): one record per tic for chosen seeds.

    Writes `<arm>_<seed>.json` (the episode's row and a list of per-tic records) and
    `<arm>_<seed>_frames.npz` (the screen at each tic), the format the dive's viewer builds from.
    """

    def __init__(self, arm: str) -> None:
        self.dir = os.environ.get("FLY_VIEW_LOG")
        self.seeds = {int(x) for x in os.environ.get("FLY_VIEW_SEEDS", "").split(",") if x}
        self.arm, self.on = arm, False

    def start(self, seed: int) -> None:
        self.on = bool(self.dir) and seed in self.seeds
        self.seed, self.frames, self.tics = seed, [], []

    def tic(self, game, **rec) -> None:
        if self.on:
            self.frames.append(np.array(game.frame(), copy=True))
            self.tics.append({**rec, **(game.info() or {})})

    def end(self, row: dict) -> None:
        if self.on:
            out = Path(self.dir)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"{self.arm}_{self.seed}_frames.npz", frames=np.stack(self.frames))
            (out / f"{self.arm}_{self.seed}.json").write_text(json.dumps(dict(row=row, tics=self.tics)))


def session_ticks(neurons):
    """The one loop a session runs in. Leaving a `for` over it with `break` suspends it; the next `for`
    or `rest` resumes it, so no tick is skipped and no pulse is handed over late."""
    return iter(neurons.loop(ticks_per_second=TICS_PER_SECOND))


def rest(ticks, n: int) -> None:
    """Let `n` ticks pass with nothing sent."""
    for _ in range(n):
        next(ticks)


def pulses(energy: float) -> float:
    """Looming energy to pulses per tic (fractional; the caller carries the remainder)."""
    if energy < ENERGY_FLOOR:
        return 0.0
    return MAX_PULSES_PER_TIC * min(1.0, energy / ENERGY_FULL)


def reflex(left: float, right: float) -> int:
    """No neurons: step away from the side with more looming."""
    if max(left, right) < ENERGY_FLOOR:
        return STAY
    return RIGHT if left > right else LEFT if right > left else STAY


def run_plain(arm: str, seeds: list[int]) -> list[dict]:
    game, enc, rows = TakeCover(), LoomEncoder(), []
    vlog = ViewLog(arm)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        game.start(seed)
        enc.reset()
        vlog.start(seed)
        acts = {LEFT: 0, STAY: 0, RIGHT: 0}
        while not game.finished:
            left, right = enc(game.frame())
            a = {"random": lambda: int(rng.integers(-1, 2)), "still": lambda: STAY,
                 "reflex": lambda: reflex(left, right)}[arm]()
            acts[a] += 1
            vlog.tic(game, energy=[left, right], action=a)
            game.act(a)
        rows.append(dict(arm=arm, seed=seed, survived=game.survived, left=acts[LEFT], stay=acts[STAY],
                         right=acts[RIGHT]))
        vlog.end(rows[-1])
    game.close()
    return rows


PRODUCER_WAIT_SECONDS = 600.0
START_ATTEMPTS = 15


def _patient(neurons) -> None:
    """Let a slow source finish its tick.

    In accelerated time cl-sdk 1.0.0 waits 0.1 s of wall clock for the source to produce each tick
    (cl/_sim/_closed_loop.py) and then raises. The whole-brain model needs about 0.15 s a tick, more on a
    busy machine. This wraps the simulator's private wait so the limit is ten minutes. It changes no data
    and is irrelevant on a CL1; it does reach into the SDK's internals, so it is tied to cl-sdk 1.0.
    """
    buffer = neurons._shared_buffer
    wait = buffer.wait_for_timestamp
    buffer.wait_for_timestamp = lambda target, timeout_seconds=None: wait(target, timeout_seconds=PRODUCER_WAIT_SECONDS)


def producer_pid(neurons) -> int | None:
    """The simulator's producer process, so a session can make sure it is gone afterwards (cl-sdk 1.0
    internals, as `_patient`)."""
    try:
        return neurons._data_producer._process.pid
    except AttributeError:
        return None


def reap(pid: int | None) -> None:
    """Kill a producer that outlived its session. cl-sdk gives it three seconds to stop and a slow source
    can miss that; the orphan then spins on a core for good."""
    if pid:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def run_cl(arm: str, seeds: list[int]) -> list[dict]:
    spec = CL_ARMS[arm]
    os.environ["CL_SDK_ACCELERATED_TIME"] = "1"
    os.environ["CL_SDK_WEBSOCKET"] = "0"
    os.environ.setdefault("CL_SDK_RANDOM_SEED", str(seeds[0]))
    import cl

    if spec["source"] is None:
        cl.sim.clear_simulator_data_source()
    else:
        from .flysource import METADATA
        cl.sim.set_simulator_data_source(
            "dives.fly_doom.flysource:factory",
            config=dict(connectome=spec["source"], seed=SHUFFLE_SEED, **({"explore": True} if spec.get("explore") else {})),
            metadata=cl.sim.SimulatorDataSourceMetadata(**METADATA),
        )
    vote_left, vote_right = {**DECODERS, **EXPLORE_DECODERS}[spec["decoder"]]
    if spec["mirror"]:
        vote_left, vote_right = vote_right, vote_left
    vote = {**{c: LEFT for c in vote_left}, **{c: RIGHT for c in vote_right}}
    sides = ((cl.ChannelSet(*STIM_LEFT), 0), (cl.ChannelSet(*STIM_RIGHT), 1))
    design = cl.StimDesign(160, -1.0, 160, 1.0)   # biphasic, 160 us a phase, 1 uA: 0.16 nC a phase
    enc, rows = LoomEncoder(), []
    vlog = ViewLog(arm)
    pid = None
    with cl.open() as neurons:
        _patient(neurons)
        pid = producer_pid(neurons)
        game = TakeCover()
        ticks = session_ticks(neurons)
        for seed in seeds:
            game.start(seed)
            enc.reset()
            window: deque[int] = deque(maxlen=DECODE_WINDOW_TICS)
            carry = [0.0, 0.0]
            acts = {LEFT: 0, STAY: 0, RIGHT: 0}
            n_stim, n_left, n_right = 0, 0, 0
            vlog.start(seed)
            for tick in ticks:
                balance = 0
                for spike in tick.analysis.spikes:
                    v = vote.get(spike.channel, 0)
                    balance += v
                    n_left += v == LEFT
                    n_right += v == RIGHT
                window.append(balance)
                total = sum(window)
                a = RIGHT if total > 0 else LEFT if total < 0 else STAY
                energy = enc(game.frame())
                sent = [0, 0]
                for channels, i in sides:
                    carry[i] += pulses(energy[i])
                    k = int(carry[i])
                    carry[i] -= k
                    sent[i] = k
                    if k:
                        neurons.stim(channels, design, cl.BurstDesign(k, k * TICS_PER_SECOND))
                        n_stim += k
                acts[a] += 1
                if vlog.on:
                    vlog.tic(game, energy=list(energy), action=a, sent=sent, balance=balance, total=total,
                             ts=int(tick._timestamp), stim_ts=int(tick.iteration_timestamp),
                             chan=[int(sp.channel) for sp in tick.analysis.spikes])
                game.act(a)
                if game.finished:
                    break
            rows.append(dict(arm=arm, seed=seed, survived=game.survived, left=acts[LEFT], stay=acts[STAY],
                             right=acts[RIGHT], pulses=n_stim, spikes_left=int(n_left), spikes_right=int(n_right)))
            vlog.end(rows[-1])
            rest(ticks, REST_TICS)
        game.close()
    reap(pid)
    return rows


def run_arm(job: tuple[str, list[int]]) -> list[dict]:
    arm, seeds = job
    t = time.time()
    if arm in PLAIN_ARMS:
        rows = run_plain(arm, seeds)
    else:
        for attempt in range(START_ATTEMPTS):
            try:   # the SDK allows its producer 15 s to load the source; a busy machine can exceed that
                rows = run_cl(arm, seeds)
                break
            except TimeoutError:
                if attempt == START_ATTEMPTS - 1:
                    raise
                time.sleep(20)
    print(f"{arm} seeds {seeds[0]}-{seeds[-1]}: {len(rows)} episodes in {time.time() - t:.0f}s", file=sys.stderr)
    return rows


def parse_seeds(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", required=True)
    ap.add_argument("--seeds", required=True, help="e.g. 1-60")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=10, help="episodes per worker job")
    args = ap.parse_args(argv)
    seeds = parse_seeds(args.seeds)
    done = set()
    if args.out.exists():     # resume: an episode already in the file is not played again
        done = {(r["arm"], r["seed"]) for r in map(json.loads, args.out.read_text().splitlines())}
    jobs = []
    for arm in args.arms.split(","):
        todo = [s for s in seeds if (arm, s) not in done]
        jobs += [(arm, todo[i:i + args.chunk]) for i in range(0, len(todo), args.chunk)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for rows in pool.imap_unordered(run_arm, jobs, chunksize=1):
            with open(args.out, "a") as fh:      # each finished job is saved at once
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
