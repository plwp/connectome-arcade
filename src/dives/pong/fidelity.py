"""How this build's game compares with Cortical Labs' own records: the deposited rally data of the paper
and the ball-and-paddle track of the one published pilot session. Written after the first pass was scored,
when its players without a brain showed long rallies the paper's controls do not have.

    uv run --extra fly python -m dives.pong.fidelity <dive> <archive root>

Reads `<archive>/raw/osf/main_df.csv` (one row a rally: `tag`, `hit_count`), `<archive>/raw/spikestream/
replay.bin` (40 bytes a 10 ms tick: sample number, paddle top, ball x, ball y, five more values), the
dive's `findings/data/sessions.jsonl` and, where they exist, this run's traces. Writes
`findings/data/fidelity.json`.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

WINDOW = 300          # tics: three seconds, about one crossing of the court


def tail(hits) -> dict:
    h = np.asarray(hits, float)
    return dict(rallies=int(len(h)), no_hit=round(float((h == 0).mean()), 3), five_or_more=round(float((h >= 5).mean()), 4),
                ten_or_more=round(float((h >= 10).mean()), 4), longest=int(h.max()), mean=round(float(h.mean()), 3))


def paper_kind(tag: str) -> str:
    return "their software control" if "silico" in tag else "no cells" if tag.startswith("ctl") else "cells"


def paper_tails(path: Path) -> dict:
    by = defaultdict(list)
    with path.open() as fh:
        for r in csv.DictReader(fh):
            by[paper_kind(r["tag"])].append(float(r["hit_count"]))
    return {k: tail(v) for k, v in sorted(by.items())}


def read_replay(path: Path, columns: int = 3) -> tuple[np.ndarray, ...]:
    """(paddle top, ball x, ball y) for every tick of the published pilot session; with `columns=6` also the
    kick to the paddle's speed and the running rates of the two motor regions."""
    raw = np.fromfile(path, dtype=np.uint8)
    rec = raw[:len(raw) // 40 * 40].reshape(-1, 40)[1:]              # the first record is a header
    f = rec[:, 8:].copy().view("<f4")
    return tuple(f[:, k].astype(float) for k in range(columns))


def rule_fit(paddle, ball_x, kick, up, down) -> dict:
    """Does the second pass's paddle rule give back a recorded paddle? The spikes of each tick are worked
    out from the rise of each region's running rate; the kick the rule makes of them is set beside the one
    recorded; and each step of the paddle while the ball is in play beside 0.9 of the step before plus the
    kick. A record may show a kick on the tick it moves the paddle or the tick before: both are tried."""
    from .session import KICK, RATE_KEPT, RATE_STEP
    from .game import SPEED_KEPT
    paddle, ball_x, kick, up, down = (np.asarray(a, float) for a in (paddle, ball_x, kick, up, down))
    n_up = (up[1:] - RATE_KEPT * up[:-1]) / RATE_STEP
    n_down = (down[1:] - RATE_KEPT * down[:-1]) / RATE_STEP
    whole = float(((np.abs(n_up - np.rint(n_up)) < 0.02) & (np.abs(n_down - np.rint(n_down)) < 0.02)).mean())
    made = KICK * (np.rint(n_up) / up[1:] - np.rint(n_down) / down[1:])
    exact = float((np.abs(made - kick[1:]) < 2e-3 * np.maximum(1.0, np.abs(kick[1:]))).mean())
    step = np.diff(paddle)
    play = np.abs(np.diff(ball_x)) > 0.5
    best = (0.0, 0)
    for lag in (0, 1):                                   # kick[t + 1 - lag] is the one behind step[t]
        t = np.arange(1, len(step) - 1)
        t = t[play[t] & play[t - 1]]
        miss = step[t] - (SPEED_KEPT * step[t - 1] + kick[t + 1 - lag])
        best = max(best, (float((np.abs(miss) < 0.01).mean()), lag))
    return dict(spike_counts_whole=round(whole, 4), kicks_given_back_exactly=round(exact, 4),
                steps_given_back_within_a_hundredth=round(best[0], 4), kick_recorded_ticks_ahead=best[1],
                spikes_a_tick_up=round(float(np.rint(n_up).mean()), 4), spikes_a_tick_down=round(float(np.rint(n_down).mean()), 4))


def paddle_motion(paddle: np.ndarray, ball_x: np.ndarray) -> dict:
    """How a paddle moves while the ball is in play: the size of a step, how far it has gone after three
    seconds, and how much of one tick's step is still there in the next (0 for a paddle moved afresh each
    tick; near 0.9 for one with momentum that fades by a tenth a tick)."""
    paddle, ball_x = np.asarray(paddle, float), np.asarray(ball_x, float)
    play = np.abs(np.diff(ball_x, prepend=ball_x[0])) > 0.5
    step = np.diff(paddle)
    ok = play[1:] & play[:-1]
    net = [abs(paddle[i + WINDOW] - paddle[i]) for i in np.flatnonzero(play)[::WINDOW // 2]
           if i + WINDOW < len(paddle) and play[i:i + WINDOW + 1].all()]
    a, b = step[:-1][ok[:-1] & ok[1:]], step[1:][ok[:-1] & ok[1:]]
    carried = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    # a step that is exactly a fixed share of the one before is momentum with nothing added that tick
    free = np.abs(a) > 0.05
    ratio = b[free] / a[free]
    decay = float(np.median(ratio[(ratio > 0.5) & (ratio < 1.0)])) if ((ratio > 0.5) & (ratio < 1.0)).sum() > 100 else None
    exact = None if decay is None else round(float((np.abs(ratio - decay) < 0.005).mean()), 3)
    if exact is not None and exact < 0.2:              # no one share stands out: the steps are not fading momentum
        decay = exact = None
    return dict(step_sd=round(float(step[ok].std()), 2), mean_abs_step=round(float(np.abs(step[ok]).mean()), 2),
                net_move_three_seconds_median=round(float(np.median(net)), 1) if net else None,
                step_carried_to_next_tick=round(carried, 3), decay_a_tick=None if decay is None else round(decay, 4),
                share_of_ticks_pure_decay=exact)


def game_fit(paddle, ball_x, ball_y, kick, lag: int = 1) -> dict:
    """Play the second pass's game through a recorded session: at each serve the game is set to the record
    (ball, sideways speed, paddle), then given the recorded kicks tick by tick until the record's rally
    ends. How often the game's ball and paddle are where the record's are, and whether each rally has the
    record's hits. Serves and pauses are not played through here: each rally starts from the record
    (`pause_ticks` measures the pause)."""
    from .game import Pong
    paddle, ball_x, ball_y, kick = (np.asarray(a, float) for a in (paddle, ball_x, ball_y, kick))
    moving = np.abs(np.diff(ball_x, prepend=ball_x[0])) > 0.5
    still = ~moving
    starts = np.flatnonzero(moving[3:] & still[2:-1] & still[1:-2] & still[:-3]) + 3     # the ball moves after a pause
    jumps = np.flatnonzero(np.abs(np.diff(ball_x)) > 10) + 1          # the record a serve first shows in
    same_x = same_y = same_paddle = ticks = rallies = same_hits = 0
    for i in starts:
        end = jumps[jumps > i]
        if len(end) == 0 or i < 1:
            continue
        end = int(end[0])
        g = Pong(0, rules=2)
        g.ball_x, g.ball_y, g.dx, g.dy = ball_x[i], ball_y[i], ball_x[i] - ball_x[i - 1], ball_y[i] - ball_y[i - 1]
        g.paddle, g.speed = paddle[i], paddle[i] - paddle[i - 1]
        hits, missed = 0, False
        for t in range(i, end):
            event = g.step(kick[t + 1 - lag])
            hits += event == "hit"
            if event == "miss":                         # judged with the ball at the wall, the record before the serve shows
                missed = t + 2 == end
                break
            ticks += 1
            same_x += abs(g.ball_x - ball_x[t + 1]) < 0.01
            same_y += abs(g.ball_y - ball_y[t + 1]) < 0.01
            same_paddle += abs(g.paddle - paddle[t + 1]) < 0.05
        dx = np.diff(ball_x[i - 1:end])
        theirs = int(((dx[:-1] < -0.5) & (dx[1:] > 0.5)).sum())
        rallies += 1
        same_hits += missed and hits == theirs
    return dict(rallies=rallies, rallies_with_the_same_hits_and_miss_tick=int(same_hits), ticks=int(ticks),
                ball_x_the_same=round(same_x / max(ticks, 1), 4), ball_y_the_same=round(same_y / max(ticks, 1), 4), paddle_in_the_same_place=round(same_paddle / max(ticks, 1), 4))


def pause_ticks(ball_x) -> list[int]:
    """The lengths of the game's pauses: ticks from the one a serve shows in to the next on which the ball moves."""
    moved = np.flatnonzero(np.abs(np.diff(np.asarray(ball_x, float))) > 0.5)
    gaps = np.diff(moved)
    return sorted({int(g) for g in gaps[gaps > 5]})


def replay_rallies(paddle: np.ndarray, ball_x: np.ndarray, ball_y: np.ndarray) -> dict:
    dx, dy = np.diff(ball_x), np.diff(ball_y)
    resets = np.flatnonzero((np.abs(dx) > 10) | (np.abs(dy) > 10)) + 1
    hits, same_angle, contacts, serve_dy, put_back = [], 0, 0, [], []
    for s, e in zip(np.r_[0, resets], np.r_[resets, len(ball_x)]):
        ddx, ddy = np.diff(ball_x[s:e]), np.diff(ball_y[s:e])
        moving = np.flatnonzero(np.abs(ddx) > 0.5)
        if len(moving) < 5:
            continue
        serve_dy.append(float(ddy[moving[0]]))
        put_back.append(float(paddle[s]))
        turn = np.flatnonzero((ddx[:-1] < -0.5) & (ddx[1:] > 0.5)) + 1
        hits.append(len(turn))
        for t in turn:
            contacts += 1
            same_angle += abs(ddy[t - 2] - ddy[t + 1]) < 0.02
    return dict(tail(hits), paddle_contacts=contacts, contacts_leaving_at_the_angle_they_came=int(same_angle),
                serve_sideways_speed_min=round(min(serve_dy), 2), serve_sideways_speed_max=round(max(serve_dy), 2),
                paddle_top_after_a_miss_median=round(float(np.median(put_back[1:])), 1))


def main(argv: list[str] | None = None) -> int:
    args = argv or sys.argv[1:]
    dive, root = Path(args[0]), Path(args[1])
    out: dict = dict(paper=paper_tails(root / "raw" / "osf" / "main_df.csv"))
    paddle, bx, by, kick, up, down = read_replay(root / "raw" / "spikestream" / "replay.bin", columns=6)
    out["pilot_replay"] = dict(rallies=replay_rallies(paddle, bx, by), paddle=paddle_motion(paddle, bx),
                               second_pass_rule=rule_fit(paddle, bx, kick, up, down),
                               second_pass_game=game_fit(paddle, bx, by, kick), pause_ticks=pause_ticks(bx))
    ours = defaultdict(list)
    for line in (dive / "findings" / "data" / "sessions.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["config"] == "straight" and r["condition"] == "stim":
            ours[r["brain"]] += [h for _, h in r["rallies"]]
    out["this_build"] = {b: dict(rallies=tail(h)) for b, h in sorted(ours.items()) if h}
    for brain, folder in (("culture", "run"), ("worm", "run"), ("cl_random", "run"), ("noise", "baseline-traces")):
        motions = []
        for seed in range(1, 6):
            path = root / folder / "traces" / f"{brain}.straight.stim.s{seed}.npz"
            if path.exists():
                t = np.load(path)["tics"].astype(float)
                motions.append(paddle_motion(t[:, 2], t[:, 0]))
        if motions:
            keys = ("step_sd", "mean_abs_step", "net_move_three_seconds_median", "step_carried_to_next_tick")
            out["this_build"][brain]["paddle"] = {k: round(float(np.mean([m[k] for m in motions])), 2) for k in keys}
            out["this_build"][brain]["paddle"]["sessions"] = len(motions)
    (dive / "findings" / "data" / "fidelity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
