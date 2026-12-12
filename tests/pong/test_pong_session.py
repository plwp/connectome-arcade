"""The session's logic without a simulator: the paper's stimulation numbers and each condition's rules."""

import numpy as np

from dives.pong.game import COURT, FREEZE_TICS, PADDLE
from dives.pong.session import CONDITIONS, Play, rate_of, site_of


def test_the_rate_code_runs_from_four_hertz_at_the_far_wall_to_forty_at_the_paddle():
    assert rate_of(COURT) == 4.0 and rate_of(0.0) == 40.0 and rate_of(COURT / 2) == 22.0


def test_the_place_code_is_the_ball_relative_to_the_paddles_centre():
    centre = 300.0
    paddle = centre - PADDLE / 2
    assert site_of(centre - 1, paddle) == 3 and site_of(centre + 1, paddle) == 4
    assert site_of(centre - 76, paddle) == 2 and site_of(centre + 151, paddle) == 6
    assert site_of(0.0, COURT - PADDLE) == 0 and site_of(COURT, 0.0) == 7
    # the same ball seen from a moved paddle lands on another site
    assert site_of(300.0, 100.0) != site_of(300.0, 300.0)


def _run(name, tics, seed=4, player=None, gain=1.0):
    p = Play(CONDITIONS[name], seed, gain)
    sent = []
    for _ in range(tics):
        up = down = 0
        if player == "perfect":
            want = p.game.ball_y - PADDLE / 2 - p.game.paddle
            up, down = (min(int(abs(want)), 9), 0) if want > 0 else (0, min(int(abs(want)), 9))
        sent.append(p.tic(up, down))
    return p, sent


def test_sensory_pulses_come_at_the_rate_the_ball_position_sets():
    p, sent = _run("silent", 450)           # one serve out and back with a still paddle: no feedback in "silent"
    pulses = [s for s in sent if s]
    assert all(len(s) == 1 and s[0][0] == "site" and s[0][2] == 1 for s in pulses)
    # out for 1.5 s at a mean of 13 Hz (22 -> 4), back for 3 s at a mean of 22 Hz (4 -> 40): 85.5 pulses
    assert abs(len(pulses) - 85.5) <= 1
    assert max(len(s) for s in sent) == 1


def test_a_hit_gets_the_predictable_burst_and_ten_tics_without_sensory_pulses():
    p, sent = _run("stim", 3000, player="perfect")
    bursts = [i for i, s in enumerate(sent) if any(k == "all" for k, *_ in s)]
    assert len(bursts) == p.totals["hits"] >= 4
    assert all(s == [("all", None, 10, 100)] for s in (sent[i] for i in bursts))
    for i in bursts:
        assert all(not s for s in sent[i + 1:i + 10])
    assert p.rallies == []


def test_a_miss_gets_four_seconds_of_random_pulses_then_silence_until_the_serve():
    p, sent = _run("stim", 450 + FREEZE_TICS + 5)
    assert p.totals["misses"] == 1 and p.rallies == [[450, 0]]
    noise = sent[450:450 + 400]
    n = sum(len(s) for s in noise)
    assert 110 <= n <= 210                                        # 8 sites x 5 Hz x 4 s = 160 expected
    assert {k for s in noise for k, *_ in s} == {"site"} and len({site for s in noise for _, site, *_ in s}) == 8
    assert all(not s for s in sent[450 + 400:450 + FREEZE_TICS])
    assert any(sent[450 + FREEZE_TICS:])


def test_silent_and_rest_send_no_feedback_and_rest_sends_nothing_at_all():
    for name in ("silent", "rest"):
        p, sent = _run(name, 450 + FREEZE_TICS)
        assert p.totals["misses"] == 1 and all(not s for s in sent[450:])
    assert all(not s for s in _run("rest", 2000)[1])


def test_no_feedback_plays_on_through_a_miss_and_counts_it():
    p, sent = _run("nofb", 3000)
    assert p.totals["misses"] >= 2 and not p.game.frozen
    assert len(p.rallies) == p.totals["misses"]
    assert all(k == "site" for s in sent for k, *_ in s)


def test_frozen_is_stim_with_learning_off_and_reward_and_swap_do_what_they_say():
    assert CONDITIONS["frozen"].mode == "off"
    assert {**CONDITIONS["frozen"].__dict__, "mode": "stdp_exact"} == CONDITIONS["stim"].__dict__
    p, sent = _run("reward", 2000, player="perfect")
    assert [s for s in sent if any(k == "reward" for k, *_ in s)] and CONDITIONS["reward"].mode == "rstdp_exact"
    p, sent = _run("swap", 450 + 20)
    assert sent[449] == [("all", None, 10, 100)]                  # the miss is answered with the predictable burst
    q, sent = _run("swap", 2000, player="perfect")
    assert q.totals["hits"] >= 1 and q.game.frozen or q.totals["hits"] >= 2


def test_rallies_record_hits_before_each_miss_and_the_paddle_follows_the_spike_difference():
    p = Play(CONDITIONS["silent"], seed=4, gain=2.0)
    start = p.game.paddle
    p.tic(3, 1)
    assert p.game.paddle == start + 4.0
    p.tic(0, 2)
    assert p.game.paddle == start
    q, _ = _run("silent", 5000, player="perfect")
    assert q.rallies == [] and q.row()["unfinished_hits"] == q.totals["hits"] > 0


def test_same_seed_same_session():
    a, sa = _run("stim", 4000, seed=9)
    b, sb = _run("stim", 4000, seed=9)
    assert sa == sb and a.rallies == b.rallies
    c, sc = _run("stim", 4000, seed=10)
    assert sc != sa


def test_the_swapped_condition_stops_the_game_for_the_four_seconds_its_random_pulses_play():
    p = Play(CONDITIONS["swap"], seed=4, gain=1.0)
    for _ in range(5000):
        want = p.game.ball_y - PADDLE / 2 - p.game.paddle
        p.tic(*((min(int(abs(want)), 9), 0) if want > 0 else (0, min(int(abs(want)), 9))))
        if p.totals["hits"]:
            break
    assert p.totals["hits"] == 1
    at = (p.game.ball_x, p.game.ball_y, p.game.tic)
    random_pulses = 0
    for k in range(399):
        out = p.tic(0, 0)
        random_pulses += sum(kind == "site" for kind, *_ in out)
        assert p.game.frozen and (p.game.ball_x, p.game.ball_y) == at[:2], k
    assert 100 < random_pulses < 220                       # eight sites at 5 Hz for four seconds: 160 expected
    for _ in range(3):
        p.tic(0, 0)
    assert not p.game.frozen and p.game.ball_x != at[0]


def test_random_pulses_can_be_made_again_from_the_events_alone():
    import importlib.util
    from pathlib import Path

    import numpy as np

    spec = importlib.util.spec_from_file_location(
        "pong_make_data_s", Path(__file__).parents[2] / "dives/2026-dishbrain-pong/viewer/build/make_data.py")
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    for name in ("stim", "swap", "silent"):
        p = Play(CONDITIONS[name], seed=9, gain=1.0, trace=True)
        sent = []
        for i in range(6000):
            sent.append(p.tic(1 if i % 7 == 0 else 0, 1 if i % 5 == 0 else 0))
        trace = np.array(p.trace)
        # the random pulses are the single-site pulses on tics where the trace names no site for the ball
        want = [sum(1 << site for kind, site, *_ in out if kind == "site") if trace[i, 5] < 0 else 0
                for i, out in enumerate(sent)]
        mask = make.random_sites(trace[:, 6], name, 9)
        assert mask.tolist() == want and (mask.any() == (name != "silent"))
        assert make.pulses_in(trace, mask, name) == p.totals["pulses"]
