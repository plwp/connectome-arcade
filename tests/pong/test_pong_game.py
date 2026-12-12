"""The Pong court: the timing the paper's deposited data shows, and the rules of a hit and a miss."""

import numpy as np

from dives.pong.game import (COURT, FREEZE_TICS, PADDLE, SERVE_X, TICS_PER_SECOND, Pong)


def _play(game, tics, move=0.0):
    events = []
    for _ in range(tics):
        e = game.step(move)
        if e:
            events.append((game.tic, e))
    return events


def test_an_ace_takes_twelve_point_seven_seconds_miss_to_miss_as_in_the_deposited_data():
    # paddle parked off the ball's path: every rally is an ace
    g = Pong(seed=3)
    events = []
    for _ in range(6000):
        g.paddle = 0.0 if g.ball_y > COURT / 2 else COURT - PADDLE
        e = g.step(0.0)
        if e:
            events.append((g.tic, e))
    misses = [t for t, e in events if e == "miss"]
    gaps = np.diff(misses) / TICS_PER_SECOND
    assert len(misses) >= 4 and np.allclose(gaps, 4.5 + FREEZE_TICS / TICS_PER_SECOND)
    assert abs(gaps[0] - 12.7) < 0.11


def test_each_hit_adds_six_seconds():
    g = Pong(seed=5)
    hits = []
    for _ in range(3000):
        g.paddle = g.ball_y - PADDLE / 2          # a perfect player
        e = g.step(0.0)
        if e == "hit":
            hits.append(g.tic)
        assert e != "miss"
    assert set(np.diff(hits)) == {600}


def test_a_hit_needs_the_ball_within_the_paddle_and_keeps_its_angle():
    g = Pong(seed=1)
    g.ball_x, g.ball_y, g.dx, g.dy = 2.0, 299.5, -2.0, 0.5
    g.paddle = 300.0 - PADDLE                     # ball exactly at the paddle's far edge: still a hit
    assert g.step(0.0) == "hit" and g.dx == 2.0 and g.dy == 0.5
    g.ball_x, g.ball_y, g.dx = 2.0, 300.0, -2.0
    g.paddle = 301.0                              # paddle top just past the ball: a miss
    assert g.step(0.0) == "miss"


def test_after_a_miss_everything_is_reset_and_frozen_then_served_away_from_the_paddle():
    g = Pong(seed=2)
    g.ball_x, g.ball_y, g.dx, g.paddle = 2.0, 10.0, -2.0, 300.0
    assert g.step(0.0) == "miss"
    assert (g.ball_x, g.ball_y, g.paddle) == (SERVE_X, COURT / 2, (COURT - PADDLE) / 2)
    for _ in range(FREEZE_TICS):
        assert g.frozen
        g.step(5.0)                               # the paddle does not move while frozen
        assert g.paddle == (COURT - PADDLE) / 2
    assert not g.frozen and g.dx == 2.0 and abs(g.dy) <= 2.0


def test_without_reset_a_miss_is_counted_and_the_ball_plays_on():
    g = Pong(seed=2, reset_on_miss=False)
    g.ball_x, g.ball_y, g.dx, g.dy, g.paddle = 2.0, 10.0, -2.0, 0.0, 300.0
    assert g.step(0.0) == "miss"
    assert not g.frozen and g.dx == 2.0 and g.ball_y == 10.0


def test_the_ball_stays_in_court_and_bounces_off_three_walls():
    g = Pong(seed=7, reset_on_miss=False)
    for _ in range(20_000):
        g.step(0.0)
        assert 0.0 <= g.ball_x <= COURT and 0.0 <= g.ball_y <= COURT


def test_the_paddle_moves_by_what_it_is_told_and_stops_at_the_walls():
    g = Pong(seed=1)
    top = g.paddle
    g.step(3.5)
    assert g.paddle == top + 3.5
    for _ in range(400):
        g.step(-9.0)
        if g.frozen:
            break
    g2 = Pong(seed=1, reset_on_miss=False)
    for _ in range(200):
        g2.step(9.0)
    assert g2.paddle == COURT - PADDLE
    for _ in range(200):
        g2.step(-9.0)
    assert g2.paddle == 0.0


def test_same_seed_same_serves_and_a_hold_stops_the_clock():
    a, b = Pong(seed=11), Pong(seed=11)
    for _ in range(5000):
        a.step(0.0), b.step(0.0)
    assert (a.ball_x, a.ball_y, a.dy, a.tic) == (b.ball_x, b.ball_y, b.dy, b.tic)
    c = Pong(seed=12)
    assert c.dy != Pong(seed=11).dy
    c.hold(30)
    x = c.ball_x
    for _ in range(30):
        assert c.frozen
        c.step(1.0)
    assert c.ball_x == x and not c.frozen


def test_the_ball_travels_up_and_down_the_court_and_turns_at_the_side_walls():
    g = Pong(seed=7, reset_on_miss=False)
    g.ball_x, g.ball_y, g.dx, g.dy = 300.0, 100.0, 2.0, 1.5
    for _ in range(10):
        g.step(0.0)
    assert (g.ball_x, g.ball_y) == (320.0, 115.0)
    g.ball_y, g.dy = 1.0, -1.5
    g.step(0.0)
    assert g.ball_y == 0.5 and g.dy == 1.5                 # off the near side wall
    g.ball_y, g.dy = COURT - 1.0, 1.5
    g.step(0.0)
    assert g.ball_y == COURT - 0.5 and g.dy == -1.5        # and the far one
    seen = set()
    h = Pong(seed=7, reset_on_miss=False)
    for _ in range(3000):
        h.step(0.0)
        seen.add(round(h.ball_y))
    assert len(seen) > 100                                 # a served ball does not run along one line
