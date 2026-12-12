"""The learning arms: train a brain on Doom's take_cover, then score it with learning off.

Every arm is the first run's game program (`play.run_cl`: same eye, same pulses, same four-tic decoder)
talking to `cl.open()`. What differs is the source registered behind the API (`dives.spiking.source`)
and whether a feedback protocol answers the brain back (`dives.spiking.protocols`). Registered in the
dive README, amendment 3.

Phases, one row per episode in the output file:

    train    learning on, feedback on, training seeds (6001 upward; never 1 to 50). Played in segments
             of ten episodes; the plastic weights are saved after each, so a stopped run resumes.
    control  the same brain with learning off on the same training seeds, with the protocol's
             stimulation still delivered: the baseline for the learning curve.
    test     learning off, no feedback, the 50 registered seeds, per-tic traces logged. Trained arms
             load the weights saved at the end of training.
    matched  exploratory, after the review: `control` again, but in the same ten-game sessions and with the
             same feedback random stream as training, so the baseline differs from training in nothing
             but learning being off.
    carry    exploratory: the brain as training left it (final weights, learning off) on the training
             games with feedback on, in the same sessions. Against `matched` it shows what the changed
             connections do while feedback is present.
    relog    first-run arms (reflex, cl_random) replayed through this loop so their traces exist.
             `--relog-draws N` replays cl_random N times, each with its own stream of random spikes
             (rep 0 is seeded as the first run was); exploratory, to see how far that yardstick moves.

Run: uv run --extra fly python -m dives.fly_doom.learn --phase train --arms worm_rstdp --out episodes_learning.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import deque
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import play
from .channels import DECODERS, STIM_LEFT, STIM_RIGHT
from .game import LEFT, RIGHT, STAY, TakeCover
from .vision import LoomEncoder

TRAIN_SEED_BASE = 6000        # replicate r trains on seeds 6000 + 1000 r + 1 ... + episodes
SEGMENT = 10                  # training episodes between saves (an arm may set its own: `segment_of`)
FLY3_EPISODES, SMALL3_EPISODES = 480, 960     # the third pass's training games for each replicate
GOOD_EVERY_TICS = 35          # a good outcome: one second of game time survived without a hit
WARMUP_TICS = 72              # two seconds for a brain to settle after the simulator opens
LATERAL_SEED = 1809           # fly: the first run's scramble; worm: this plus the replicate


def _arm(brain, mode="off", protocol=None, wiring="real", decoder="dna02", replicates=2, episodes=60,
         segment=SEGMENT):
    return dict(brain=brain, mode=mode, protocol=protocol, wiring=wiring, decoder=decoder,
                replicates=replicates, episodes=episodes, segment=segment)


_FLY = dict(replicates=1, episodes=30)
_AREA = dict(decoder="steer4")       # the culture has no named neurons: four electrodes a side are read

# The third learning pass (README amendment 8): exact synaptic scaling in both ways of training,
# a reward rule whose punishment spares the connections that leave the stimulated neurons, and a larger
# budget. The fly saves every FLY3_SEGMENT games so that a stopped job loses at most a quarter of an hour;
# under the DishBrain protocol a fly game takes five times as long, so those arms save every
# FLY3_DISH_SEGMENT (A8.7: five games took 948 seconds in the first, abandoned, start).
FLY3_SEGMENT = 5
FLY3_DISH_SEGMENT = 3
_FLY3 = dict(replicates=1, episodes=FLY3_EPISODES, segment=FLY3_SEGMENT)
_FLY3_DISH = dict(replicates=1, episodes=FLY3_EPISODES, segment=FLY3_DISH_SEGMENT)
_SMALL3 = dict(replicates=2, episodes=SMALL3_EPISODES)
PASS3 = {
    "fly_reward3": _arm("fly", "rstdp_spare", "reward", **_FLY3),
    "fly_dish3": _arm("fly", "stdp_exact", "dishbrain", **_FLY3_DISH),
    "fly_lateral_reward3": _arm("fly", "rstdp_spare", "reward", wiring="lateral", **_FLY3),
    "fly_lateral_dish3": _arm("fly", "stdp_exact", "dishbrain", wiring="lateral", **_FLY3_DISH),
    "worm_reward3": _arm("worm", "rstdp_spare", "reward", **_SMALL3),
    "worm_dish3": _arm("worm", "stdp_exact", "dishbrain", **_SMALL3),
    "worm_lateral_reward3": _arm("worm", "rstdp_spare", "reward", wiring="lateral", **_SMALL3),
    "worm_lateral_dish3": _arm("worm", "stdp_exact", "dishbrain", wiring="lateral", **_SMALL3),
    "generic_reward3": _arm("generic", "rstdp_spare", "reward", **_SMALL3),
    "generic_dish3": _arm("generic", "stdp_exact", "dishbrain", **_SMALL3),
    "culture_reward3": _arm("culture", "rstdp_spare", "reward", **_SMALL3, **_AREA),
    "culture_dish3": _arm("culture", "stdp_exact", "dishbrain", **_SMALL3, **_AREA),
}
ARMS = {
    "fly_frozen": _arm("fly", **_FLY),
    "fly_rstdp": _arm("fly", "rstdp", "reward", **_FLY),
    "fly_dish": _arm("fly", "stdp", "dishbrain", **_FLY),
    "fly_lateral_rstdp": _arm("fly", "rstdp", "reward", wiring="lateral", **_FLY),
    "fly_lateral_dish": _arm("fly", "stdp", "dishbrain", wiring="lateral", **_FLY),
    "worm_frozen": _arm("worm", replicates=1),
    "worm_rstdp": _arm("worm", "rstdp", "reward"),
    "worm_dish": _arm("worm", "stdp", "dishbrain"),
    "worm_lateral_rstdp": _arm("worm", "rstdp", "reward", wiring="lateral"),
    "worm_lateral_dish": _arm("worm", "stdp", "dishbrain", wiring="lateral"),
    "generic_frozen": _arm("generic"),
    "generic_rstdp": _arm("generic", "rstdp", "reward"),
    "generic_dish": _arm("generic", "stdp", "dishbrain"),
    "culture_frozen": _arm("culture", **_AREA),
    "culture_rstdp": _arm("culture", "rstdp", "reward", **_AREA),
    "culture_dish": _arm("culture", "stdp", "dishbrain", **_AREA),
    **PASS3,
    "toy_frozen": _arm("toy", replicates=1, episodes=20),
    "toy_rstdp": _arm("toy", "rstdp", "reward", replicates=1, episodes=20),
}
RELOG = {"reflex": None, "cl_random": "dna02"}


def frozen_arm(arm: str) -> str:
    return ARMS[arm]["brain"] + "_frozen"


def train_seeds(arm: str, rep: int, episodes: int | None = None, base: int = TRAIN_SEED_BASE) -> list[int]:
    base = base + 1000 * rep
    return list(range(base + 1, base + (episodes or ARMS[arm]["episodes"]) + 1))


def source_seed(arm: str, rep: int) -> int:
    spec = ARMS[arm]
    return LATERAL_SEED + (rep if spec["brain"] == "worm" else 0) if spec["wiring"] == "lateral" else rep


def segment_of(arm: str) -> int:
    return ARMS[arm]["segment"]


def final_weights(root: Path, arm: str, rep: int) -> Path:
    return Path(f"{weights_path(root, arm, rep)}.{ARMS[arm]['episodes'] // segment_of(arm)}.npy")


def weights_path(root: Path, arm: str, rep: int) -> Path:
    return root / "weights" / f"{arm}.r{rep}"


class Doom(TakeCover):
    """take_cover with the player's health and the positions of things readable, for feedback and replay."""

    def __init__(self) -> None:
        import vizdoom as vzd

        super().__init__(objects=True)
        self._vars = (vzd.GameVariable.HEALTH, vzd.GameVariable.POSITION_Y)

    @property
    def health(self) -> int:
        return int(self._game.get_game_variable(self._vars[0]))

    def scene(self) -> tuple[int, list[list[int]]]:
        """Player's position along the wall, and each fireball's (x, y), in map units."""
        state = self._game.get_state()
        balls = [] if state is None else [[round(o.position_x), round(o.position_y)]
                                          for o in state.objects if o.name == "DoomImpBall"]
        return round(self._game.get_game_variable(self._vars[1])), balls


def episode(game: Doom, seed: int, loop=None, stim=None, vote=None, protocol=None, policy=None,
            trace: bool = False, vlog: play.ViewLog | None = None) -> dict:
    """One episode. With `loop` (the session's one `cl` tick iterator, `play.session_ticks`) the brain
    plays; with `policy` a function of the two looming energies does. `vlog` writes the viewer's full
    per-tic record (screen, every channel's spikes) for the seeds it was asked for."""
    game.start(seed)
    if vlog:
        vlog.start(seed)
    enc = LoomEncoder()
    window: deque[int] = deque(maxlen=play.DECODE_WINDOW_TICS)
    carry = [0.0, 0.0]
    acts = {LEFT: 0, STAY: 0, RIGHT: 0}
    c = dict(pulses=0, spikes_left=0, spikes_right=0, hits=0, goods=0, held=0)
    tics: list[list] = []
    health, unhurt, hold = game.health, 0, 0
    for tick in (loop if loop else iter(int, 1)):
        sl = sr = 0
        if loop:
            for spike in tick.analysis.spikes:
                v = vote.get(spike.channel, 0)
                sl += v == LEFT
                sr += v == RIGHT
            window.append(sr - sl)
        if hold:                                   # feedback is being delivered; the game stands still
            protocol.during(hold)
            hold -= 1
            c["held"] += 1
            if not hold:
                window.clear()
                if game.finished:
                    break
            continue
        energy = enc(game.frame())
        k = [0, 0]
        if loop:
            total = sum(window)
            a = RIGHT if total > 0 else LEFT if total < 0 else STAY
            for i in (0, 1):
                carry[i] += play.pulses(energy[i])
                k[i] = int(carry[i])
                carry[i] -= k[i]
                if k[i]:
                    stim(i, k[i])
                    c["pulses"] += k[i]
        else:
            a = policy(*energy)
        if trace:
            y, balls = game.scene()
            tics.append([a, round(energy[0], 3), round(energy[1], 3), k[0], k[1], int(sl), int(sr), y, health, balls])
        if vlog and vlog.on:
            extra = dict(sent=k, balance=int(sr - sl), total=sum(window), ts=int(tick._timestamp),
                         stim_ts=int(tick.iteration_timestamp),
                         chan=[int(sp.channel) for sp in tick.analysis.spikes]) if loop else {}
            vlog.tic(game, energy=[float(energy[0]), float(energy[1])], action=a, **extra)
        acts[a] += 1
        c["spikes_left"] += int(sl)
        c["spikes_right"] += int(sr)
        game.act(a)
        now = 0 if game.finished else game.health
        if now < health:
            c["hits"] += 1
            unhurt = 0
            if protocol:
                hold = protocol.bad()
        else:
            unhurt += 1
            if unhurt == GOOD_EVERY_TICS:
                unhurt = 0
                c["goods"] += 1
                if protocol:
                    hold = protocol.good()
        health = now
        if game.finished and not hold:
            break
    row = dict(seed=seed, survived=game.survived, left=acts[LEFT], stay=acts[STAY], right=acts[RIGHT], **c)
    if vlog:
        vlog.end(row)
    if trace:
        row["tics"] = tics
    return row


def _open(source: dict | None):
    os.environ["CL_SDK_ACCELERATED_TIME"] = "1"
    os.environ["CL_SDK_WEBSOCKET"] = "0"
    import cl

    if source is None:
        cl.sim.clear_simulator_data_source()
    else:
        from dives.spiking.source import METADATA
        cl.sim.set_simulator_data_source("dives.spiking.source:factory", config=source,
                                         metadata=cl.sim.SimulatorDataSourceMetadata(**METADATA))
    return cl


def run_block(job: dict) -> list[dict]:
    """Play `seeds` in one simulator session. Job keys: arm, phase, rep, seeds, root, first (episode index)."""
    arm, phase, rep, seeds, root = job["arm"], job["phase"], job["rep"], job["seeds"], Path(job["root"])
    t0 = time.time()
    if arm == "reflex":
        game = Doom()
        vlog = play.ViewLog(arm)
        rows = [episode(game, s, policy=play.reflex, trace=True, vlog=vlog) for s in seeds]
        game.close()
    else:
        for attempt in range(play.START_ATTEMPTS):
            try:
                rows = _session(arm, phase, rep, seeds, root, job.get("first", 0))
                break
            except TimeoutError:
                if attempt == play.START_ATTEMPTS - 1:
                    raise
                time.sleep(20)
    traces = [dict(arm=arm, rep=rep, seed=r["seed"], survived=r["survived"], tics=r.pop("tics"))
              for r in rows if "tics" in r]
    if traces:
        out = root / "traces"
        out.mkdir(parents=True, exist_ok=True)
        with gzip.open(out / f"{arm}.r{rep}.s{seeds[0]}-{seeds[-1]}.jsonl.gz", "wt") as fh:
            for t in traces:
                fh.write(json.dumps(t, separators=(",", ":")) + "\n")
    for i, r in enumerate(rows):
        r.update(arm=arm, phase=phase, rep=rep, episode=job.get("first", 0) + i)
    print(f"{arm} {phase} r{rep} seeds {seeds[0]}-{seeds[-1]}: {time.time() - t0:.0f}s "
          f"mean {np.mean([r['survived'] for r in rows]):.0f}", file=sys.stderr)
    return rows


def _session(arm: str, phase: str, rep: int, seeds: list[int], root: Path, first: int) -> list[dict]:
    from dives.spiking import brains
    from dives.spiking.protocols import PROTOCOLS, Stimulator

    relog = arm in RELOG
    spec = dict(decoder=RELOG[arm], protocol=None) if relog else ARMS[arm]
    source = None
    if relog:
        os.environ["CL_SDK_RANDOM_SEED"] = str(seeds[0] + 100_000 * rep)   # rep 0: as the first run seeded each batch
    else:
        source = dict(brain=spec["brain"], wiring=spec["wiring"], seed=source_seed(arm, rep), mode="off",
                      load="", save="")
        wp = weights_path(root, arm, rep)
        if phase == "train":
            source.update(mode=spec["mode"], save=f"{wp}.{first // spec['segment'] + 1}")
            for stale in (Path(source["save"] + ".npy"), Path(source["save"] + ".json")):
                stale.unlink(missing_ok=True)     # a stopped job's save of this segment must not pass for ours
            if first:
                source["load"] = f"{wp}.{first // spec['segment']}.npy"
        elif phase in ("test", "carry") and spec["mode"] != "off":
            source["load"] = str(final_weights(root, arm, rep))
    # Replay logging for the viewer (play.ViewLog): a session that holds a chosen seed also logs every
    # spike of every neuron. The producer process inherits the variable, so it is set before `cl.open()`.
    name = f"{arm}.r{rep}" if spec.get("replicates", 1) > 1 or (relog and rep) else arm
    vlog = play.ViewLog(name)
    os.environ.pop("FLY_SPIKE_LOG", None)
    if vlog.dir and vlog.seeds & set(seeds) and not relog:
        Path(vlog.dir).mkdir(parents=True, exist_ok=True)
        os.environ["FLY_SPIKE_LOG"] = str(Path(vlog.dir) / f"spikes_{name}.bin")
    cl = _open(source)
    vote_left, vote_right = DECODERS[spec["decoder"]]
    vote = {**{ch: LEFT for ch in vote_left}, **{ch: RIGHT for ch in vote_right}}
    rate = play.TICS_PER_SECOND
    rows = []
    with cl.open() as neurons:
        play._patient(neurons)
        pid = play.producer_pid(neurons)
        game = Doom()
        out = Stimulator(cl, neurons)
        sides = (STIM_LEFT, STIM_RIGHT)
        ticks = play.session_ticks(neurons)       # one loop for the whole session (README amendment 4)
        stim = lambda i, k: out.send(sides[i], k, k * rate)                                  # noqa: E731
        protocol = None
        if spec["protocol"] and phase in ("train", "control", "matched", "carry"):
            protocol = PROTOCOLS[spec["protocol"]](out, STIM_LEFT + STIM_RIGHT, rate, seed=1000 * rep + first)
        if not relog:
            play.rest(ticks, WARMUP_TICS)
        for seed in seeds:
            rows.append(episode(game, seed, loop=ticks, stim=stim, vote=vote, protocol=protocol,
                                trace=phase in ("test", "relog"), vlog=vlog))
            play.rest(ticks, play.REST_TICS)
        if phase == "train":
            # Ask the source to save and keep the loop turning until the file is there.
            want = Path(f"{source['save']}.npy")
            sent = dict(out.sent)
            out.send((brains.SAVE,))
            for _ in range(400):
                if want.exists():
                    break
                next(ticks)
            else:
                raise RuntimeError(f"the source did not save {want}")
            got = {int(k): v for k, v in json.loads(want.with_suffix(".json").read_text()).items()}
            lost = sum(sent.values()) - sum(v for k, v in got.items() if k != brains.SAVE)
            rows[-1]["pulses_lost"] = lost
            if lost:
                print(f"{arm} r{rep}: {lost} of {sum(sent.values())} pulses did not reach the source", file=sys.stderr)
        game.close()
    play.reap(pid)
    return rows


def run_chain(job: dict) -> list[dict]:
    """Training is a chain of segments, each resuming from the last save."""
    rows = []
    seeds = job["seeds"]
    step = segment_of(job["arm"])
    for first in range(job.get("first", 0), len(seeds), step):
        seg = run_block({**job, "seeds": seeds[first:first + step], "first": first})
        with open(job["out"], "a") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in seg))      # one write: a segment's rows land together
        rows += seg
    return []


def drop_part_segments(out: Path, arms: list[str], episodes: int | None = None, base: int = TRAIN_SEED_BASE) -> int:
    """Remove training rows past each chain's last whole segment, and say how many went.

    Training resumes from the last save, so games after it are played again; rows of theirs left by a
    stopped write would then be there twice and the pass could not be scored."""
    lines = out.read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    done = {(r["arm"], r["phase"], r["rep"], r["seed"]) for r in rows}
    again = set()
    for arm in arms:
        step = segment_of(arm)
        for rep in range(ARMS[arm]["replicates"]):
            seeds = train_seeds(arm, rep, episodes, base)
            whole = sum((arm, "train", rep, s) in done for s in seeds) // step * step
            again |= {(arm, "train", rep, s) for s in seeds[whole:]}
    keep = [r for r in rows if (r["arm"], r["phase"], r["rep"], r["seed"]) not in again]
    if len(keep) != len(lines):
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
        os.replace(tmp, out)
    return len(rows) - len(keep)


def jobs_for(phase: str, arms: list[str], root: Path, out: Path, done: set, test_seeds: list[int],
             episodes: int | None = None, base: int = TRAIN_SEED_BASE, reps: int | None = None,
             draws: int = 1) -> list[dict]:
    jobs = []
    for arm in arms:
        if phase == "relog":
            for rep in range(draws if arm == "cl_random" else 1):
                todo = [s for s in test_seeds if (arm, phase, rep, s) not in done]
                jobs += [dict(arm=arm, phase=phase, rep=rep, seeds=todo[i:i + 10], root=str(root))
                         for i in range(0, len(todo), 10)]
            continue
        spec = ARMS[arm]
        for rep in range(min(spec["replicates"], reps or 99)):
            if phase == "train":
                seeds = train_seeds(arm, rep, episodes, base)
                n = sum((arm, phase, rep, s) in done for s in seeds) // spec["segment"] * spec["segment"]
                if n < len(seeds):
                    jobs.append(dict(arm=arm, phase=phase, rep=rep, seeds=seeds, first=n, root=str(root), out=str(out)))
            elif phase in ("matched", "carry"):
                seeds = train_seeds(arm, rep, episodes, base)
                for first in range(0, len(seeds), spec["segment"]):
                    seg = seeds[first:first + spec["segment"]]
                    if any((arm, phase, rep, s) not in done for s in seg):
                        jobs.append(dict(arm=arm, phase=phase, rep=rep, seeds=seg, first=first, root=str(root)))
            elif phase == "control":
                # a frozen brain on a trained arm's training seeds, with that arm's stimulation
                todo = [s for s in train_seeds(arm, rep, episodes, base) if (arm, phase, rep, s) not in done]
                jobs += [dict(arm=arm, phase=phase, rep=rep, seeds=todo[i:i + 20], root=str(root), control=True)
                         for i in range(0, len(todo), 20)]
            else:
                todo = [s for s in test_seeds if (arm, phase, rep, s) not in done]
                jobs += [dict(arm=arm, phase=phase, rep=rep, seeds=todo[i:i + 10], root=str(root))
                         for i in range(0, len(todo), 10)]
    return jobs


def _work(job: dict) -> list[dict]:
    return run_chain(job) if job["phase"] == "train" else run_block(job)


def main(argv: list[str] | None = None) -> int:
    from . import connectome

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", required=True, choices=("train", "control", "test", "relog", "matched", "carry"))
    ap.add_argument("--arms", required=True)
    ap.add_argument("--seeds", default="1-50", help="test and relog seeds")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=None, help="where weights and full traces go (not git)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pilot-episodes", type=int, default=None, help="pilots only: shorten training")
    ap.add_argument("--pilot-base", type=int, default=TRAIN_SEED_BASE, help="pilots only: other training seeds")
    ap.add_argument("--pilot-reps", type=int, default=None, help="pilots only: fewer replicates")
    ap.add_argument("--relog-draws", type=int, default=1, help="exploratory: replay cl_random this many times")
    args = ap.parse_args(argv)
    root = args.root or connectome.archive() / "derived" / "learning"
    done = set()
    if args.out.exists() and args.phase == "train":
        dropped = drop_part_segments(args.out, args.arms.split(","), args.pilot_episodes, args.pilot_base)
        if dropped:
            print(f"dropped {dropped} training rows past the last save; those games are played again", file=sys.stderr)
    if args.out.exists():
        done = {(r["arm"], r["phase"], r["rep"], r["seed"]) for r in map(json.loads, args.out.read_text().splitlines())}
    jobs = jobs_for(args.phase, args.arms.split(","), root, args.out, done, play.parse_seeds(args.seeds),
                    args.pilot_episodes, args.pilot_base, args.pilot_reps, args.relog_draws)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (root / "weights").mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for rows in pool.imap_unordered(_work, jobs, chunksize=1):
            with open(args.out, "a") as fh:
                fh.write("".join(json.dumps(r) + "\n" for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
