"""The comparison of this build's game with Cortical Labs' own records."""

import numpy as np
import pytest

from dives.pong import fidelity as F


def test_a_tail_counts_the_long_rallies():
    t = F.tail([0, 0, 0, 1, 2, 5, 12, 0])
    assert t == dict(rallies=8, no_hit=0.5, five_or_more=0.25, ten_or_more=0.125, longest=12, mean=2.5)
    assert F.tail([10, 0])["ten_or_more"] == 0.5 and F.tail([9, 5, 4])["ten_or_more"] == 0.0
    assert F.tail([9, 5, 4])["five_or_more"] == round(2 / 3, 4)
    assert F.paper_kind("in-silico_ratecode_spikes_reseed") == "their software control"
    assert F.paper_kind("ctl_test_reseed") == "no cells" and F.paper_kind("GFP_low_test_rate_code_random_3") == "cells"


def _paddle(decay, seed=0, n=20_000):
    rng = np.random.default_rng(seed)
    kicks = np.where(rng.random(n) < 0.3, rng.normal(0, 1.5, n), 0.0)     # a kick on some ticks, none on the rest
    v, pos, out = 0.0, 300.0, []
    for k in kicks:
        v = decay * v + k
        pos += v
        out.append(pos)
    return np.array(out), np.arange(n) * 2.0            # the ball always moving


def test_momentum_is_told_from_a_paddle_moved_afresh_each_tick():
    heavy = F.paddle_motion(*_paddle(0.9))
    assert abs(heavy["decay_a_tick"] - 0.9) < 0.002 and heavy["share_of_ticks_pure_decay"] > 0.4
    assert heavy["step_carried_to_next_tick"] > 0.8
    light = F.paddle_motion(*_paddle(0.0))
    assert light["decay_a_tick"] is None and abs(light["step_carried_to_next_tick"]) < 0.05
    assert heavy["net_move_three_seconds_median"] > 5 * light["net_move_three_seconds_median"]


def test_a_paddle_is_only_measured_while_the_ball_is_in_play():
    paddle, ball = _paddle(0.9)
    ball[10_000:] = ball[10_000]                       # the game stands still for the second half
    paddle[10_000:] = paddle[10_000] + np.arange(10_000) * 50.0
    whole, half = F.paddle_motion(paddle, ball), F.paddle_motion(paddle[:10_000], ball[:10_000])
    assert whole["step_sd"] < 10
    assert whole["net_move_three_seconds_median"] == pytest.approx(half["net_move_three_seconds_median"], rel=0.05)


def test_three_seconds_of_movement_are_only_counted_inside_unbroken_play():
    paddle = np.arange(2000) * 10.0                       # ten units a tick throughout
    ball = np.arange(2000) * 2.0
    ball[100:] = ball[100]                                # the ball moves for 100 ticks, then the game stands still
    assert F.paddle_motion(paddle, ball)["net_move_three_seconds_median"] is None
    ball = np.arange(2000) * 2.0
    ball[700:] = ball[700]                                # seven seconds of play: whole windows exist, all of 3000 units
    assert F.paddle_motion(paddle, ball)["net_move_three_seconds_median"] == 3000.0
    paddle[700:] += np.arange(1300) * 500.0               # what the paddle does in the pause is not counted
    assert F.paddle_motion(paddle, ball)["net_move_three_seconds_median"] == 3000.0
    # the window's last tick counts too: a pause that starts there spoils the window
    paddle = np.arange(2000) * 10.0
    ball = np.arange(2000) * 2.0
    ball[301:] = ball[300]
    paddle[301:] += 5000.0
    assert F.paddle_motion(paddle, ball)["net_move_three_seconds_median"] is None
    # and a pause in the middle spoils it: play that keeps stopping has no whole window
    ball = np.cumsum(np.where(np.arange(2000) % 100 < 50, 2.0, 0.0))
    assert F.paddle_motion(np.arange(2000) * 10.0, ball)["net_move_three_seconds_median"] is None
