"""Exploring what might make a simulated brain play Pong better: which neurons hear the ball, which move
the paddle, and how the connections learn. Asked for by Pat on 9 December 2026 after the second pass was
registered ("do a few rounds of improvement hypothesis testing (mostly playing around with the
input/output/learning space)").

**This is exploration, not a registered test.** Many variants are tried on the same pilot seeds and the best
are picked afterwards, so a variant that looks good here has only earned a confirming run on fresh seeds.
Nothing here touches the registered sessions or their seeds.

To try many variants quickly the brain is stepped directly, without Cortical Labs' simulator in the loop:
each 10 ms tick the pulses due are given to their neurons, the network runs 50 steps of 0.2 ms, and the
spikes of the up and down neurons go to the same `Play` the registered sessions use (second-pass rules).
A pulse lands at the start of the tick after the one that asked for it; the simulator lands it at its own
sample time, so a session here is close to, and not the same as, one played through `dives.pong.run`.

    uv run --extra fly python -m dives.pong.explore <round> <out.jsonl> [--seeds 9400-9411] [--workers 12]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from dives.spiking import brains
from dives.spiking.engine import Network, Plasticity

from .session import CONDITIONS, SESSION_TICS, Condition, Play

STEPS_PER_TIC = 50               # 0.2 ms steps in a 10 ms tick
SCALE_EVERY_TICS = 100           # synaptic scaling once a second under the spike-timing rule, as the simulator source does
HEARD_RATE = 0.09                # spikes a tick the paddle should hear from each motor side (amendment A1.2)
CALIBRATION_SEED = 8999          # the learning-off session a variant's hearing share is set from
FIRST_SEED, LAST_SEED = 9400, 9999      # exploration seeds: never a registered seed, never an earlier pilot's

# Conditions the registration does not have, for taking the paper's feedback apart
EXTRA = {
    "hit_only": Condition(on_hit="predictable"),                  # the burst after a hit, silence after a miss
    "miss_only": Condition(on_miss="unpredictable"),              # nothing after a hit, the random pulses after a miss
    # the same two kinds of stimulation at times that have nothing to do with the game: the game itself is
    # played as under silence, and `play` adds bursts and stretches of random pulses on a clock of its own
    "yoked": Condition(),
    # the same with no reset after a miss (the paper's no-feedback game): the ball plays on, so the ball's own
    # pulses do not pause after a miss either. (A miss still restarts the rhythm of those pulses: session.Play
    # clears its carry on every miss, which shifts the pulses that follow; and the ball's path differs.)
    "yoked_nofb": Condition(reset=False),
}
YOKED_BURST_EVERY, YOKED_NOISE_EVERY = 1100, 1700     # ticks, on average: about as often as hits and misses come
YOKED_NOISE_TICS, YOKED_NOISE_CHANCE = 400, 0.05      # as the registered unpredictable stimulus


def condition_of(name: str) -> Condition:
    return EXTRA[name] if name in EXTRA else CONDITIONS[name]


def spec_of(v: "Variant") -> str:
    """Everything that makes a variant what it is (its note aside), kept in each row so that a results file
    is never resumed, or its twins paired, under a changed definition with the same name."""
    d = asdict(v)
    d.pop("note")
    return json.dumps(d, sort_keys=True)


@dataclass(frozen=True)
class Variant:
    """One way of wiring a brain to the game: worm neurons by name, the culture's electrodes by channel
    number as text. `sites`, `up`, `down` left empty mean the registered layout."""
    name: str
    brain: str = "worm"
    sites: tuple[tuple[str, ...], ...] = ()          # eight groups of neurons, one for each position of the ball
    up: tuple[str, ...] = ()
    down: tuple[str, ...] = ()
    rule: str = "stdp_exact"                         # a name in brains.RULES; the learning-off twin always uses "off"
    rule_changes: tuple[tuple[str, float], ...] = () # fields of the rule to replace, as (field, value)
    pulses: int = 1                                  # kicks a sensory pulse gives its site's neurons, spread over the tick
    noise_hz: float | None = None                    # culture only: its background input (registered: 1 a neuron a second)
    listen: float | None = None                      # None: set from a learning-off session, as A1.2 sets it
    note: str = ""

    def plasticity(self, learning: bool) -> Plasticity:
        if not learning:
            return brains.RULES["off"]
        return replace(brains.RULES[self.rule], **dict(self.rule_changes))


@dataclass
class Wired:
    net: Network
    sites: list[np.ndarray]
    up: np.ndarray
    down: np.ndarray


def worm_names() -> list[str]:
    from dives.spiking import wormdata
    return wormdata.load().names


def expand(names: tuple[str, ...], known: list[str]) -> list[str]:
    """A class name stands for its left and right cells ("ASH" for ASHL and ASHR); a cell's own name for itself."""
    out = []
    for name in names:
        cells = [name] if name in known else [c for c in (name + "L", name + "R") if c in known]
        if not cells:
            raise ValueError(f"no such worm neuron or class: {name}")
        out += cells
    return out


def wire(v: Variant, seed: int, learning: bool, condition: Condition) -> Wired:
    rule = v.plasticity(learning and condition.mode != "off")
    if condition.on_hit == "reward" and rule.mode == "stdp":      # the reward condition needs the reward rule
        rule = replace(brains.RULES["rstdp_exact"], **dict(v.rule_changes))
    if v.brain == "worm":
        from dives.spiking import wormdata
        w = wormdata.load()
        index = {name: i for i, name in enumerate(w.names)}
        sites = v.sites or tuple((k,) for k in brains.WORM_PONG_SENSORY)
        up, down = v.up or brains.WORM_PONG_UP, v.down or brains.WORM_PONG_DOWN
        if len(sites) != 8:
            raise ValueError("eight sites, one for each position of the ball")
        pick = lambda names: np.array([index[c] for c in expand(tuple(names), w.names)])
        wired_up, wired_down = pick(up), pick(down)
        if set(wired_up) & set(wired_down):
            raise ValueError("a neuron cannot move the paddle both ways")
        net = Network.from_edges(len(w.names), w.pre, w.post,
                                 w.signed_count.astype(np.float32) * np.float32(brains.WORM_MV_PER_SYNAPSE),
                                 plastic=(w.signed_count > 0) & w.chemical, plasticity=rule, seed=0)
        out = Wired(net, [pick(s) for s in sites], wired_up, wired_down)
    elif v.brain == "culture":
        key = f"_explore_{v.name}_{learning}"
        brains.RULES[key] = rule
        try:
            spec = brains.CultureSpec()
            if v.noise_hz is not None:        # a quieter or busier culture: its background input, events a neuron a second
                spec = replace(spec, extras=replace(spec.extras, noise_hz=v.noise_hz))
            b = brains.culture(seed, key, spec=spec, layout="pong")
        finally:
            del brains.RULES[key]

        def cells(chans) -> np.ndarray:           # electrodes are given by channel number, as text
            chans = [int(c) for c in chans]
            bad = [c for c in chans if c not in b.pools]
            if bad:
                raise ValueError(f"not usable electrodes: {bad}")
            return np.unique(np.concatenate([b.pools[c] for c in chans]))

        sites = v.sites or tuple((str(c),) for c in brains.PONG_SENSORY)
        if len(sites) != 8:
            raise ValueError("eight sites, one for each position of the ball")
        out = Wired(b.net, [cells(s) for s in sites], cells(v.up or brains.PONG_UP), cells(v.down or brains.PONG_DOWN))
        if set(out.up) & set(out.down):
            raise ValueError("a neuron cannot move the paddle both ways")
    else:
        raise ValueError(f"not explored here: {v.brain}")
    for pool in out.sites:
        out.net.no_refractory(pool)
    return out


def play(v: Variant, condition_name: str, seed: int, tics: int = SESSION_TICS, listen: float | None = None,
         learning: bool = True, record: dict | None = None, scramble: bool = False) -> dict:
    """One session of `v` under a registered condition. `learning=False` is the learning-off twin.

    `record`, if given, is filled for the replay viewer and changes nothing about the session: `trace` (the
    game tick by tick, as `Play` keeps it), `spikes` (the neurons that fired in each tick), `random` (one bit
    a site: the random pulses the game asked for in each tick) and `roles` (the wiring's sites, up and down).

    `scramble` does change the session, and is for probing only (`path_probe`): each pulse for the ball's
    place goes to a site drawn at random, whatever the game asked for, so that where a pulse lands owes
    nothing to what the brain was already doing. `record["delivered"]` then holds the site used, by the tick
    it was asked for in (-1: none)."""
    if scramble and record is None:
        raise ValueError("a scrambled session is only of use recorded")
    c = condition_of(condition_name)
    w = wire(v, seed, learning, c)
    net = w.net
    share = v.listen if v.listen is not None else (1.0 if listen is None else listen)
    game = Play(c, seed, 1.0, rules=2, listen=share, trace=record is not None)
    if record is not None:
        record.update(spikes=[], random=np.zeros(tics, np.uint8), roles=dict(sites=w.sites, up=w.up, down=w.down))
    dice = np.random.default_rng([seed, 29]) if scramble else None
    if record is not None:
        record.pop("delivered", None)          # a record used before holds nothing of the session before
    if scramble:
        record["delivered"] = np.full(tics, -1, np.int8)
    up, down = np.zeros(net.n, bool), np.zeros(net.n, bool)
    up[w.up], down[w.down] = True, True
    every = np.unique(np.concatenate(w.sites))
    due: list = []                    # pools to kick at the start of the next tick
    burst = 0                         # ticks of the predictable burst left: every site, once a tick
    scaling = net.plasticity.mode == "stdp"
    yoked = np.random.default_rng([seed, 17]) if condition_name.startswith("yoked") else None
    noise = 0                         # yoked only: ticks of random pulses left
    extra = 0                         # yoked only: site pulses the clock asked for (the game's count has none of them)
    for t in range(tics):
        if yoked is not None:
            if yoked.random() < 1 / YOKED_BURST_EVERY:
                extra += 8 * (10 - burst)
                burst = 10
            if yoked.random() < 1 / YOKED_NOISE_EVERY:
                noise = YOKED_NOISE_TICS
            if noise:
                noise -= 1
                drawn = [w.sites[k] for k in range(8) if yoked.random() < YOKED_NOISE_CHANCE]
                extra += len(drawn)
                due += drawn
        if burst:
            net.kick(every)
            burst -= 1
        if due and v.pulses > 1:      # a sensory pulse as a short burst: `pulses` kicks spread over the tick
            parts, part = [], STEPS_PER_TIC // v.pulses
            for k in range(v.pulses):
                for pool in due:
                    net.kick(pool)
                parts.append(net.run(part if k < v.pulses - 1 else STEPS_PER_TIC - part * (v.pulses - 1))[1])
            who = np.concatenate(parts)
        else:
            for pool in due:
                net.kick(pool)
            _, who, _ = net.run(STEPS_PER_TIC)
        due = []
        u, d = (int(up[who].sum()), int(down[who].sum())) if who.size else (0, 0)
        asked = game.tic(u, d)
        if record is not None:
            record["spikes"].append(np.asarray(who, np.int32))
            if game.trace[-1][5] < 0:                 # no pulse for the ball's place this tick: any site pulses are the random ones
                record["random"][t] = sum(1 << site for kind, site, _, _ in asked if kind == "site")
        for kind, site, pulses, _ in asked:
            if kind == "site":
                if dice is not None and site == game.trace[-1][5]:        # the pulse for the ball's place, not a random one
                    site = int(dice.integers(len(w.sites)))
                    record["delivered"][t] = site
                due.append(w.sites[site])
            elif kind == "all":
                burst = pulses
            else:
                net.reward(1.0)
                net.normalise()
        if scaling and (t + 1) % SCALE_EVERY_TICS == 0:
            net.normalise()
    row = game.row()
    if record is not None:
        record["trace"] = np.array(game.trace, dtype=np.int16)
    start = net.w0.astype(float)
    moved = float(np.abs(net.plastic_weights() - start).mean() / start.mean()) if start.size else 0.0
    row.update(variant=v.name, brain=v.brain, config="straight", condition=condition_name if learning else "frozen",
               played_as=condition_name, seed=seed, tics=tics, connections_moved=round(moved, 4),
               extra_pulses=extra, spec=spec_of(v))
    return row


def hearing_share(v: Variant, tics: int = 30_000) -> float:
    """A1.2's rule: the share of motor spikes that brings a side to 0.09 a tick with learning off, 1 at most."""
    if v.listen is not None:
        return v.listen
    r = play(v, "stim", CALIBRATION_SEED, tics=tics, listen=1.0, learning=False)
    rate = max(r["spikes_up"], r["spikes_down"]) / tics
    return 1.0 if rate <= HEARD_RATE else round(HEARD_RATE / rate, 4)


def _job(job) -> dict:
    v, condition, seed, share, learning = job
    t0 = time.time()
    row = play(v, condition, seed, listen=share, learning=learning)
    row["wall_seconds"] = round(time.time() - t0, 1)
    return row


def screen(variants: list[Variant], conditions: list[str], seeds: list[int], out: Path, workers: int = 12,
           twins: str = "stim") -> list[dict]:
    """Every variant on every seed under every condition, beside learning-off twins: one twin a seed played
    under `stim` (`twins="stim"`, rounds one to three), or one for every condition (`twins="each"`), which
    is the fair comparison when the conditions stimulate differently. Rows are appended to `out`; sessions
    already there are skipped."""
    if min(seeds) < FIRST_SEED or max(seeds) > LAST_SEED:
        raise ValueError(f"exploration plays seeds {FIRST_SEED} to {LAST_SEED} only")
    if len({v.name for v in variants}) != len(variants):
        raise ValueError("two variants share a name")
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    if twins not in ("stim", "each"):
        raise ValueError(f"twins: {twins}")
    specs = {v.name: spec_of(v) for v in variants}
    stale = sorted({r["variant"] for r in rows if r["variant"] in specs and r.get("spec") != specs[r["variant"]]})
    if stale:
        raise ValueError(f"{out} holds sessions of {stale} played under another definition (or an unrecorded one): "
                         "use a new file or a new name")
    had = {(r["variant"], r["condition"], r["seed"], r.get("played_as", "stim" if r["condition"] == "frozen" else r["condition"]))
           for r in rows}
    jobs = []
    for v in variants:
        share = None
        off = [("stim", False)] if twins == "stim" else [(c, False) for c in conditions]
        for condition, learning in off + [(c, True) for c in conditions]:
            for seed in seeds:
                if (v.name, condition if learning else "frozen", seed, condition) not in had:
                    share = hearing_share(v) if share is None else share
                    jobs.append((v, condition, seed, share, learning))
    out.parent.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(workers) as pool:
        for row in pool.imap_unordered(_job, jobs, chunksize=1):
            rows.append(row)
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
    return rows


def table(rows: list[dict]) -> list[dict]:
    """For each variant: how the paddle moved and how it played with learning off, and each learning
    condition against the learning-off twin, paired by seed, on the registered measures."""
    from .analyse import difference, measures
    out = []
    for name in dict.fromkeys(r["variant"] for r in rows):
        mine = [r for r in rows if r["variant"] == name]
        by = {(r["condition"], r["seed"]): r for r in mine if r["condition"] != "frozen"}
        twins = {(r.get("played_as", "stim"), r["seed"]): r for r in mine if r["condition"] == "frozen"}
        frozen = {s: r for (c, s), r in twins.items() if c == "stim"} or {s: r for (c, s), r in twins.items()}
        if not frozen:
            continue
        m0 = {s: measures(r) for s, r in frozen.items()}
        rate = lambda r: r["hits"] / max(r["hits"] + r["misses"], 1)
        line = dict(variant=name, seeds=len(frozen), listen=mine[0]["listen"],
                    spikes_a_tick=round(float(np.mean([(r["spikes_up"] + r["spikes_down"]) / 2 / r["tics"] for r in frozen.values()])), 3),
                    side_balance=round(float(np.mean([r["spikes_up"] / max(r["spikes_up"] + r["spikes_down"], 1) for r in frozen.values()])), 2),
                    travel=round(float(np.mean([r["travel"] for r in frozen.values()]))),
                    frozen_returned=round(float(np.mean([rate(r) for r in frozen.values()])), 3), conditions={})
        for cond in dict.fromkeys(r["condition"] for r in mine if r["condition"] != "frozen"):
            own = {s: r for (c, s), r in twins.items() if c == cond}        # a twin played under this very condition
            frozen = own or {s: r for (c, s), r in twins.items() if c == "stim"}
            m0 = {s: measures(r) for s, r in frozen.items()}
            seeds = sorted(s for (c, s) in by if c == cond and s in frozen)
            m1 = {s: measures(by[(cond, s)]) for s in seeds}
            pair = lambda key: difference([m1[s][key] - m0[s][key] for s in seeds
                                           if m1[s][key] is not None and m0[s][key] is not None])
            level = difference([rate(by[(cond, s)]) - rate(frozen[s]) for s in seeds])
            late = difference([m1[s]["t2"]["hit_rate"] - m0[s]["t2"]["hit_rate"] for s in seeds])
            line["conditions"][cond] = dict(
                twin="its own" if own else "under stim", twin_returned=round(float(np.mean([rate(frozen[s]) for s in seeds])), 3),
                returned=round(float(np.mean([rate(by[(cond, s)]) for s in seeds])), 3),
                returned_against_frozen=level, late_returned_against_frozen=late,
                gain_against_frozen=pair("gain"), hit_rate_gain_against_frozen=pair("hit_rate_gain"),
                connections_moved=round(float(np.mean([by[(cond, s)]["connections_moved"] for s in seeds])), 3))
        out.append(line)
    return out


# The confirming run (dives/2026-dishbrain-pong/README.md, amendment A2): written before any of its sessions.
CONFIRM_SEEDS = range(9700, 9720)
CONFIRM_CONDITIONS = ("stim", "yoked", "yoked_nofb", "silent")
CONFIRM_VARIANTS = ("dv_fast", "dv_crossed_fast")
CONFIRM_LISTEN = 1.0          # the share of motor spikes heard: A1.2's rule gives the worm on these wirings all of them
CONFIRM_FLAT = 0.05           # "does not improve" / "as good as": within five points of returned share
CONFIRM_CROSSED_BELOW = 0.50  # a worm wired the wrong way round stays below half the balls
CONFIRM_CROSSED_GAIN = 0.10   # ... and learning adds less than ten points


def confirm(rows: list[dict]) -> dict:
    """The six predictions of amendment A2, each held or not. Refuses anything but exactly its sessions."""
    from .analyse import difference
    want = {(v, c, s, on) for v in CONFIRM_VARIANTS for c in CONFIRM_CONDITIONS for s in CONFIRM_SEEDS for on in (False, True)}
    got = {}
    for r in rows:
        on = r["condition"] != "frozen"
        got[(r["variant"], r["condition"] if on else r.get("played_as", "stim"), r["seed"], on)] = r
    if set(got) != want or len(rows) != len(want):
        raise ValueError(f"the confirming run is {len(want)} sessions; given {len(rows)}, {len(want - set(got))} missing, "
                         f"{len(set(got) - want)} not its own")
    from . import explore_rounds
    specs = {v.name: spec_of(v) for v in explore_rounds.confirm()}
    for r in rows:
        if r.get("spec") != specs[r["variant"]] or r.get("tics") != SESSION_TICS or r.get("rules") != 2:
            raise ValueError(f"not a registered session of the confirming run: {r['variant']} {r['condition']} seed {r['seed']}")
    if any(r.get("listen") != CONFIRM_LISTEN for r in rows):
        raise ValueError(f"the confirming run's sessions hear a share of {CONFIRM_LISTEN}")
    rate = lambda v, c, s, on: got[(v, c, s, on)]["hits"] / max(got[(v, c, s, on)]["hits"] + got[(v, c, s, on)]["misses"], 1)
    def paired(values) -> dict:
        """`analyse.difference`, with the interval also kept unrounded: decisions are made on `low` and `high`."""
        from .analyse import BOOT_SEED, BOOTSTRAPS
        d = np.asarray(values, float)
        means = d[np.random.default_rng(BOOT_SEED).integers(0, len(d), size=(BOOTSTRAPS, len(d)))].mean(axis=1)
        low, high = (float(q) for q in np.quantile(means, [0.025, 0.975]))
        return dict(difference(values), low=low, high=high)

    shown = lambda d: {k: x for k, x in d.items() if k not in ("low", "high")}
    gain = lambda v, c: paired([rate(v, c, s, True) - rate(v, c, s, False) for s in CONFIRM_SEEDS])
    exact = lambda v, c, on: float(np.mean([rate(v, c, s, on) for s in CONFIRM_SEEDS]))
    level = lambda v, c, on: round(exact(v, c, on), 4)
    stim, yoked, unmarked, silent = (gain("dv_fast", c) for c in CONFIRM_CONDITIONS)
    apart = paired([rate("dv_fast", "yoked", s, True) - rate("dv_fast", "stim", s, True) for s in CONFIRM_SEEDS])
    crossed = gain("dv_crossed_fast", "stim")
    crossed_level = level("dv_crossed_fast", "stim", True)
    checks = dict(
        stim_improves=dict(held=stim["low"] > 0, learning_against_twin=shown(stim)),
        yoked_improves=dict(held=yoked["low"] > 0, learning_against_twin=shown(yoked)),
        unmarked_improves=dict(held=unmarked["low"] > 0, learning_against_twin=shown(unmarked)),
        silence_does_not=dict(held=-CONFIRM_FLAT < silent["low"] and silent["high"] < CONFIRM_FLAT, learning_against_twin=shown(silent)),
        yoked_as_good_as_stim=dict(held=apart["low"] > -CONFIRM_FLAT, yoked_minus_stim_with_learning=shown(apart)),
        crossed_not_mended=dict(held=exact("dv_crossed_fast", "stim", True) < CONFIRM_CROSSED_BELOW and crossed["high"] < CONFIRM_CROSSED_GAIN,
                                returned_with_learning=crossed_level, learning_against_twin=shown(crossed)))
    levels = {v: {c: dict(twin=level(v, c, False), learning=level(v, c, True)) for c in CONFIRM_CONDITIONS} for v in CONFIRM_VARIANTS}
    return dict(confirmed=all(bool(c["held"]) for c in checks.values()), checks=checks, returned=levels,
                seeds=[CONFIRM_SEEDS[0], CONFIRM_SEEDS[-1]])


def show(lines: list[dict]) -> str:
    f = lambda d: f"{d['mean']:+.3f} ({d['ci_low']:+.3f} to {d['ci_high']:+.3f})" if d.get("mean") is not None else "n/a"
    text = []
    for l in lines:
        text.append(f"{l['variant']}: hears {l['listen']}, {l['spikes_a_tick']} spikes a tick a side (up share "
                    f"{l['side_balance']}), travel {l['travel']}, returned with learning off {l['frozen_returned']:.3f}")
        for c, x in l["conditions"].items():
            text.append(f"    {c}: returned {x['returned']:.3f} (twin {x['twin']}: {x['twin_returned']:.3f}); against learning off {f(x['returned_against_frozen'])}; "
                        f"late {f(x['late_returned_against_frozen'])}; rise {f(x['hit_rate_gain_against_frozen'])}; "
                        f"connections moved {x['connections_moved']}")
    return "\n".join(text)


def parse_seeds(text: str) -> list[int]:
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main(argv: list[str] | None = None) -> int:
    from . import explore_rounds
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("round")
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", default="9400-9411")
    ap.add_argument("--conditions", default="stim")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--twins", default="stim", choices=("stim", "each"))
    args = ap.parse_args(argv)
    variants = explore_rounds.ROUNDS[args.round]()
    if args.round == "confirm":
        rows = screen(variants, list(CONFIRM_CONDITIONS), list(CONFIRM_SEEDS), args.out, args.workers, "each")
        verdict = confirm(rows)
        args.out.with_suffix(".verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
        print(show(table(rows)), json.dumps(verdict, indent=1), sep="\n")
        return 0
    rows = screen(variants, args.conditions.split(","), parse_seeds(args.seeds), args.out, args.workers, args.twins)
    print(show(table(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
