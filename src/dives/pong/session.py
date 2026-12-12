"""One Pong session: a brain behind `cl.open()`, the paper's stimulation, the paper's conditions.

Everything a session does to the brain goes through `neurons.stim`, and everything it learns of the brain
comes from the loop's spikes, so the same program would run against a CL1. Constants and the reading of
the paper behind each are in dives/2026-dishbrain-pong/README.md (sections 3 to 6).

Each tic (10 ms): spikes on the "up" and "down" channels move the paddle; the game steps; the ball's
position is sent as one pulse on the sensory site for where the ball is relative to the paddle, at a rate
that rises from 4 Hz to 40 Hz as the ball nears the paddle's wall; a hit or a miss is answered as the
session's condition says.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .game import COURT, PADDLE, TICS_PER_SECOND, Pong

SESSION_TICS = 20 * 60 * TICS_PER_SECOND          # the paper's 20 minutes
RATE_MIN_HZ, RATE_MAX_HZ = 4.0, 40.0
PLACE_HALF_RANGE = COURT / 2                      # ball more than this from the paddle's centre: the end site
PREDICTABLE_HZ, PREDICTABLE_TICS = 100, 10        # 100 Hz for 100 ms on every sensory site at once
UNPREDICTABLE_HZ, UNPREDICTABLE_TICS = 5.0, 400   # 5 Hz at random sites for four seconds
SNAPSHOT_EVERY_TICS = 5 * 60 * TICS_PER_SECOND

# The second pass's paddle drive, read from the pilot replay (README, amendment A1)
KICK = 0.2                    # a spike adds this, over its region's running rate, to the paddle's speed
RATE_START = 0.2              # each region's running rate at the start, spikes a tick
RATE_KEPT, RATE_STEP = 0.999, 0.001     # the running rate: 0.999 of itself plus a thousandth of this tick's spikes
RATE_FLOOR = 0.02             # ours: the running rate is not let below this, so one spike from a region gone
                              # silent kicks by ten at most (the replay's regions never went silent)


class Kick:
    """The kick to the paddle's speed from a tick's spikes on the up and down channels. Each region's spikes
    count for less the busier that region has been over the last ten seconds or so, so that a region
    firing steadily at any rate pushes 0.2 units a tick on average."""

    def __init__(self):
        self.up = self.down = RATE_START

    def __call__(self, up: int, down: int) -> float:
        self.up = max(RATE_KEPT * self.up + RATE_STEP * up, RATE_FLOOR)
        self.down = max(RATE_KEPT * self.down + RATE_STEP * down, RATE_FLOOR)
        return KICK * (up / self.up - down / self.down)


@dataclass(frozen=True)
class Condition:
    sensory: bool = True          # the ball is shown to the brain
    on_hit: str = ""              # "", "predictable", "unpredictable", "reward"
    on_miss: str = ""             # "", "predictable", "unpredictable"
    reset: bool = True            # a miss ends the rally: reset, freeze, serve again
    mode: str = "stdp_exact"      # the brain's plasticity (dives.spiking.brains.RULES)


CONDITIONS = {
    # the paper's three feedback conditions and its rest
    "stim": Condition(on_hit="predictable", on_miss="unpredictable"),
    "silent": Condition(),
    "nofb": Condition(reset=False),
    "rest": Condition(sensory=False),
    # ours: the full protocol with the brain's connections fixed
    "frozen": Condition(on_hit="predictable", on_miss="unpredictable", mode="off"),
    # ours, secondary: the two kinds of feedback exchanged; and a reward signal a real dish does not have
    "swap": Condition(on_hit="unpredictable", on_miss="predictable"),
    "reward": Condition(on_hit="reward", mode="rstdp_exact"),
}


def site_of(ball_y: float, paddle: float, sites: int = 8) -> int:
    """Which sensory site: the ball's position along the paddle's wall relative to the paddle's centre."""
    offset = ball_y - (paddle + PADDLE / 2)
    k = int((offset + PLACE_HALF_RANGE) // (2 * PLACE_HALF_RANGE / sites))
    return min(max(k, 0), sites - 1)


def rate_of(ball_x: float) -> float:
    """Pulses a second: 4 Hz with the ball at the far wall, 40 Hz at the paddle's wall, linear between."""
    return RATE_MIN_HZ + (RATE_MAX_HZ - RATE_MIN_HZ) * (1.0 - min(max(ball_x / COURT, 0.0), 1.0))


class Play:
    """The session's logic with the simulator left out: `tic(up, down)` takes the spikes counted on the up
    and down channels in the last 10 ms and returns what to stimulate now, as a list of
    (kind, site or None, pulses, hz): kind "site" (one sensory site), "all" (every sensory site at once),
    "reward" (the simulator's reward channel)."""

    def __init__(self, condition: Condition, seed: int, gain: float, sites: int = 8, trace: bool = False,
                 rules: int = 1, listen: float = 1.0):
        if listen != 1.0 and rules != 2:
            raise ValueError("only the second pass hears a share of the motor spikes")
        self.c, self.gain, self.sites, self.rules = condition, gain, sites, rules
        self.listen = listen          # the share of motor spikes the paddle hears, each kept or not by a coin
        self._ears = np.random.default_rng([seed, 13])
        self.game = Pong(seed, reset_on_miss=condition.reset, rules=rules)
        self.kick = Kick()            # second pass only: `gain` is not used there
        self._rng = np.random.default_rng([seed, 5])
        self._carry = 0.0
        self._quiet = 0               # tics of sensory silence left (a predictable burst is playing)
        self._noise = 0               # tics of unpredictable stimulation left
        self.rallies: list[list[int]] = []     # [tic the rally ended, hits in it]
        self.hit_tics: list[int] = []          # the tic of every hit, for the hit rate by time
        self._hits = 0
        self.totals = dict(hits=0, misses=0, pulses=0, up=0, down=0, travel=0.0)
        self.trace = [] if trace else None

    def _feedback(self, kind: str, out: list) -> None:
        if kind == "predictable":
            out.append(("all", None, PREDICTABLE_HZ * PREDICTABLE_TICS // TICS_PER_SECOND, PREDICTABLE_HZ))
            self._quiet = PREDICTABLE_TICS
        elif kind == "unpredictable":
            self._noise = UNPREDICTABLE_TICS
        elif kind == "reward":
            out.append(("reward", None, 1, 0))

    def tic(self, up: int, down: int) -> list:
        g, out = self.game, []
        before = g.paddle
        frozen = g.frozen
        if self.rules == 2:
            heard = (up, down) if self.listen == 1.0 else (int(self._ears.binomial(up, self.listen)),
                                                           int(self._ears.binomial(down, self.listen)))
            event = g.step(self.kick(*heard))
        else:
            event = g.step(self.gain * (up - down))
        self.totals["up"] += up
        self.totals["down"] += down
        self.totals["travel"] += abs(g.paddle - before) if not frozen and event != "miss" else 0.0
        if event == "hit":
            self._hits += 1
            self.totals["hits"] += 1
            self.hit_tics.append(g.tic)
            self._feedback(self.c.on_hit, out)
            if self.c.on_hit == "unpredictable":       # swap: the game stands still while it plays
                g.hold(UNPREDICTABLE_TICS)
        elif event == "miss":
            self.totals["misses"] += 1
            self.rallies.append([g.tic, self._hits])
            self._hits = 0
            self._carry = 0.0
            self._feedback(self.c.on_miss, out)
        site = -1
        if self._noise:
            self._noise -= 1
            for k in range(self.sites):
                if self._rng.random() < UNPREDICTABLE_HZ / TICS_PER_SECOND:
                    out.append(("site", k, 1, 0))
        elif self._quiet:
            self._quiet -= 1
        elif self.c.sensory and not g.frozen:
            self._carry += rate_of(g.ball_x) / TICS_PER_SECOND
            if self._carry >= 1.0:
                self._carry -= 1.0
                site = site_of(g.ball_y, g.paddle, self.sites)
                out.append(("site", site, 1, 0))
        self.totals["pulses"] += sum(p * (self.sites if kind == "all" else 1) for kind, _, p, _ in out if kind != "reward")
        if self.trace is not None:
            self.trace.append((round(g.ball_x), round(g.ball_y), round(g.paddle), min(up, 255), min(down, 255), site,
                               {"hit": 1, "miss": 2}.get(event, 0)))
        return out

    def row(self) -> dict:
        t = self.totals
        return dict(rallies=self.rallies, hit_tics=self.hit_tics, hits=t["hits"], misses=t["misses"], pulses=t["pulses"],
                    spikes_up=t["up"], spikes_down=t["down"], travel=round(t["travel"], 1),
                    unfinished_hits=self._hits, rules=self.rules, listen=self.listen)
