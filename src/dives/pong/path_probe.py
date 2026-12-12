"""Does the ball's place reach the paddle? An exploration, not a registered result (README A2 keeps those apart).

The simulated culture played Pong like noise with learning on or off (second pass; round 3). Round three
left unmeasured whether a pulse for the ball changes the spikes in the motor regions the paddle listens
to. This measures it, as an intervention. In a learning-off session each pulse for the ball's place is
sent to a site drawn at random (`explore.play(..., scramble=True)`), not to the site the game asked for.
In ordinary play the site depends on where the paddle is, the paddle on what the motor regions just did,
and what they just did on what they do next: so sorting ordinary pulses by site would show a difference
with no pulse delivered at all. With the site drawn by a die it cannot.

After each pulse, count the spikes in the "up" and "down" motor regions in the tick the pulse is
delivered and the two after, and ask whether "up less down" is larger after a pulse on sites 4 to 7 (the
ones the game uses for a ball beyond the paddle's centre, where a positive kick is the helpful one:
`session.site_of`, `game.step`) than after one on sites 0 to 3. That difference is the steering the
wiring offers, in spikes. It is set beside the tick-to-tick spread of "up less down" in ticks with no
such pulse about (those include the feedback after a hit or a miss, which is part of what the paddle has
to hear through), and beside the share of motor spikes the paddle hears. Because the pulses no longer
follow the ball, how the session played says nothing and is not reported.

    python -m dives.pong.path_probe <out.json> [--tics N] [--seeds a-b] [--variants name,name]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LAGS = 3                      # ticks read after a pulse: the one it is delivered in and the two after
LONG = 30                     # ticks followed for the longer look at how a pulse's effect dies away
# Student's t, 97.5th percentile, for 1 to 30 degrees of freedom
T_975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
SEEDS = range(9800, 9808)     # fresh: not the registered seeds, the calibration seed or any round's
VARIANTS = ("culture_registered", "culture_near", "culture_near_quiet", "culture_near_burst3", "dv_fast")   # the worm that did play: a check that the probe sees a path


def motor_counts(record: dict) -> tuple[np.ndarray, np.ndarray]:
    """Spikes in the "up" and the "down" motor regions in each tick, all of them (not the share heard)."""
    roles = record["roles"]
    size = 1 + max(max(roles["up"]), max(roles["down"]), max((int(w.max()) for w in record["spikes"] if len(w)), default=0))
    is_up, is_down = np.zeros(size, bool), np.zeros(size, bool)
    is_up[np.asarray(roles["up"])], is_down[np.asarray(roles["down"])] = True, True
    up = np.array([int(is_up[w].sum()) for w in record["spikes"]])
    down = np.array([int(is_down[w].sum()) for w in record["spikes"]])
    return up, down


def evoked(record: dict, lags: int = LAGS) -> dict:
    """What the motor regions do after a pulse for the ball's place, site by site.

    `record["delivered"]` holds the site pulsed for the tick it was asked in (a scrambled session); without
    it the trace's column 5 does, the site the game asked for. Either way the pulse is delivered at the
    start of the next tick, which is lag 1 here."""
    up, down = motor_counts(record)
    diff = (up - down).astype(float)
    site = np.asarray(record["delivered"] if "delivered" in record else np.asarray(record["trace"])[:, 5])
    n = len(site)
    by_site = np.full((8, lags), np.nan)
    pulses = [0] * 8
    for s in range(8):
        at = np.flatnonzero(site == s)
        at = at[at + lags < n]
        pulses[s] = int(at.size)
        if at.size:
            by_site[s] = [diff[at + lag].mean() for lag in range(1, lags + 1)]
    busy = np.zeros(n, bool)                       # ticks with a pulse delivered in them or within the lags before
    for lag in range(1, lags + 1):
        busy[lag:] |= site[:-lag] >= 0
    quiet = ~busy
    with np.errstate(invalid="ignore"):
        high, low = np.nanmean(by_site[4:], axis=0), np.nanmean(by_site[:4], axis=0)
    return dict(by_site=by_site, pulses=pulses, steer=float(high[0] - low[0]), steer_sum=float((high - low).sum()),
                steer_lags=[float(x) for x in high - low],
                quiet_ticks=int(quiet.sum()), spread=float(diff[quiet].std()) if quiet.any() else float("nan"),
                quiet_total=float((up + down)[quiet].mean()) if quiet.any() else float("nan"))


def heard_spread(spread: float, total: float, listen: float) -> float:
    """The spread of "up less down" as the paddle hears it. Each spike is kept or not by its own coin
    (`session.Play`), so the heard difference keeps the share squared of the population's variance and
    adds the coins' own: share x (1 - share) x the mean number of motor spikes in a tick."""
    return float(np.sqrt(listen ** 2 * spread ** 2 + listen * (1 - listen) * total))


def find(name: str):
    """The exploration variant of this name, from whichever round defined it."""
    from dives.pong import explore_rounds
    for make in explore_rounds.ROUNDS.values():
        try:
            made = make()
        except FileNotFoundError:          # a round that needs the worm's wiring table, on a machine without it
            continue
        for v in made:
            if v.name == name:
                return v
    raise KeyError(name)


def probe(job: tuple[str, int, int]) -> dict:
    """One learning-off session of a variant under the paper's feedback, each ball pulse on a site drawn
    at random, and what `evoked` reads from it."""
    from dives.pong import explore
    name, seed, tics = job
    v = find(name)
    share = explore.hearing_share(v)
    record: dict = {}
    row = explore.play(v, "stim", seed, tics=tics, listen=share, learning=False, record=record, scramble=True)
    out = evoked(record)
    out["by_site"] = [[None if np.isnan(x) else round(float(x), 4) for x in r] for r in out["by_site"]]
    out["steer_long"] = [round(x, 4) for x in evoked(record, LONG)["steer_lags"]]
    out.update(variant=name, seed=seed, tics=tics, listen=share, spec=row["spec"],
               n_up=len(record["roles"]["up"]), n_down=len(record["roles"]["down"]))
    return out


def interval(values) -> tuple[float, float]:
    """A 95% t interval for the mean of one value a seed."""
    x = np.asarray(values, float)
    if not 2 <= len(x) <= len(T_975) + 1:
        raise ValueError(f"an interval needs between 2 and {len(T_975) + 1} seeds")
    half = T_975[len(x) - 2] * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - half), float(x.mean() + half)


def summary(rows: list[dict]) -> dict:
    """For each variant: the mean over seeds of the steering in each tick read, with a 95% t interval,
    beside the spread. `steer` is the first tick's; `steer_over_spread` takes the largest tick's."""
    out = {}
    for name in dict.fromkeys(r["variant"] for r in rows):
        mine = [r for r in rows if r["variant"] == name]
        lags = np.array([r["steer_lags"] for r in mine], float)
        spread = float(np.mean([r["spread"] for r in mine]))
        listen = float(np.mean([r["listen"] for r in mine]))
        means = lags.mean(axis=0)
        peak = int(np.argmax(np.abs(means)))
        out[name] = dict(seeds=len(mine), steer=float(means[0]), steer_interval=interval(lags[:, 0]),
                         steer_lags=[float(m) for m in means], steer_lag_intervals=[interval(lags[:, k]) for k in range(lags.shape[1])],
                         steer_sum=float(lags.sum(axis=1).mean()), steer_sum_interval=interval(lags.sum(axis=1)),
                         peak_lag=peak + 1, spread=spread,
                         steer_over_spread=float(means[peak] / spread) if spread else float("nan"),
                         listen=listen, steer_heard=float(means[peak] * listen))
        if "quiet_total" in mine[0]:
            heard = float(np.mean([heard_spread(r["spread"], r["quiet_total"], r["listen"]) for r in mine]))
            out[name].update(spread_heard=heard, heard_over_spread=float(means[peak] * listen / heard) if heard else float("nan"))
        if "steer_long" in mine[0]:
            long = np.array([r["steer_long"] for r in mine], float)
            out[name]["steer_long"] = [float(m) for m in long.mean(axis=0)]
            out[name].update(long_sum=float(long.sum(axis=1).mean()), long_sum_interval=interval(long.sum(axis=1)))
    return out


def main(argv: list[str] | None = None) -> int:
    from dives.pong import explore
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--tics", type=int, default=explore.SESSION_TICS)
    p.add_argument("--seeds", default=f"{SEEDS[0]}-{SEEDS[-1]}")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args(argv)
    jobs = [(name, seed, a.tics) for name in a.variants.split(",") for seed in explore.parse_seeds(a.seeds)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(probe, jobs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(rows=rows, summary=summary(rows)), indent=1))
    for name, s in summary(rows).items():
        ticks = ", ".join(f"{m:+.3f} ({lo:+.3f} to {hi:+.3f})" for m, (lo, hi) in zip(s["steer_lags"], s["steer_lag_intervals"]))
        print(f"{name}: steer by tick {ticks}; spread {s['spread']:.2f}, heard share {s['listen']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
