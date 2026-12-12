"""The second pass's game: the paddle as Cortical Labs' pilot replay shows it. Speed fades by a tenth a
tick, each motor spike kicks it by 0.2 over that region's running firing rate, the paddle's face stands
ten units off the wall, and the pause after a miss is one tick longer than the first pass had it."""

import numpy as np
import pytest

from dives.pong import fidelity as F
from dives.pong import run
from dives.pong import game, session
from dives.pong.game import COURT, PADDLE, Pong
from dives.pong.session import CONDITIONS, Kick, Play

# The registered numbers (amendment A1.2), written out here so that changing one in the code fails a test
SPEED_KEPT, FACE, FREEZE_TICS_2 = 0.9, 10.0, 821
KICK, RATE_START, RATE_FLOOR = 0.2, 0.2, 0.02


def test_the_registered_numbers_are_the_ones_in_the_code():
    assert (game.SPEED_KEPT, game.FACE, game.FREEZE_TICS_2) == (0.9, 10.0, 821)
    assert (session.KICK, session.RATE_START, session.RATE_FLOOR, session.RATE_KEPT, session.RATE_STEP) == (0.2, 0.2, 0.02, 0.999, 0.001)
    assert run.NOISE_RATE_2 == 0.09


def test_the_paddle_keeps_nine_tenths_of_its_speed_each_tick():
    g = Pong(seed=1, rules=2)
    start = g.paddle
    g.step(2.0)
    assert g.paddle == start + 2.0
    g.step(0.0)
    assert g.paddle == pytest.approx(start + 2.0 + 2.0 * SPEED_KEPT)
    for _ in range(200):
        g.step(0.0)
    assert g.paddle == pytest.approx(start + 2.0 / (1 - SPEED_KEPT), abs=1e-6)     # one kick of 2 carries 20 units


def test_the_first_pass_paddle_is_unchanged():
    g = Pong(seed=1)
    start = g.paddle
    g.step(2.0)
    g.step(0.0)
    assert g.paddle == start + 2.0


def test_a_wall_stops_the_paddle_dead():
    g = Pong(seed=1, rules=2)
    g.step(-200.0)
    assert g.paddle == 0.0
    g.step(0.0)
    assert g.paddle == 0.0                       # no speed left to carry it back or on
    g.step(1.0)
    assert g.paddle == 1.0
    g = Pong(seed=1, rules=2)
    g.step(-175.0)                               # lands exactly on the wall: stopped all the same
    assert g.paddle == 0.0
    g.step(1.0)
    assert g.paddle == 1.0
    g = Pong(seed=1, rules=2)
    g.step(175.0)
    g.step(-1.0)
    assert g.paddle == COURT - PADDLE - 1.0


def test_the_paddle_face_is_ten_units_off_the_wall_and_a_ball_past_it_can_still_be_caught():
    g = Pong(seed=1, rules=2)
    g.ball_x, g.ball_y, g.dx, g.dy, g.paddle = 12.0, 300.0, -2.0, 0.5, 200.0
    assert g.step(0.0) == "hit" and g.ball_x == FACE           # judged where it stands; it leaves next tick
    assert g.step(0.0) is None and (g.ball_x, g.dx, g.dy) == (FACE + 2.0, 2.0, 0.5)
    g = Pong(seed=1, rules=2)
    g.ball_x, g.ball_y, g.dx, g.dy, g.paddle = 12.0, 300.0, -2.0, 0.0, 301.0       # the ball passes beside the paddle
    assert g.step(0.0) is None and g.ball_x == 10.0
    assert g.step(-2.0) == "hit" and g.ball_x == 8.0           # the paddle comes across it at x = 8
    assert g.step(0.0) is None and g.ball_x == FACE + 2.0      # and it leaves from the face, as in the replay
    g = Pong(seed=1, rules=2)
    g.ball_x, g.ball_y, g.dx, g.dy, g.paddle = 2.0, 10.0, -2.0, 0.0, 300.0
    assert g.step(0.0) == "miss"


def test_a_miss_stops_the_paddle_and_the_pause_is_one_tick_longer():
    g = Pong(seed=2, rules=2)
    g.step(5.0)
    g.ball_x, g.ball_y, g.dx, g.paddle = 2.0, 10.0, -2.0, 300.0
    assert g.step(0.0) == "miss" and g.ball_x == 0.0 and g.frozen      # judged at the wall; put back next tick
    assert g.step(3.0) is None
    assert (g.ball_x, g.paddle) == (302.0, (COURT - PADDLE) / 2)       # served, moved once, then the pause
    held = 0
    while g.frozen:
        g.step(3.0)                              # kicks while the game stands still are thrown away
        held += 1
        assert g.ball_x == 302.0
    assert held == FREEZE_TICS_2 == 821 and g.paddle == (COURT - PADDLE) / 2
    g.step(0.0)
    assert g.paddle == (COURT - PADDLE) / 2 and g.ball_x == 304.0      # no speed left over from before the miss


def test_with_no_feedback_a_missed_ball_comes_back_off_the_wall():
    g = Pong(seed=2, reset_on_miss=False, rules=2)
    g.ball_x, g.ball_y, g.dx, g.dy, g.paddle = 2.0, 10.0, -2.0, 0.0, 300.0
    assert g.step(0.0) == "miss" and not g.frozen
    assert g.step(0.0) is None and (g.ball_x, g.dx) == (2.0, 2.0)


def test_the_game_plays_a_recorded_session_back_and_a_wrong_game_does_not(monkeypatch):
    """`game_fit` on a record made by the game itself, laid out as the replay is (a kick a tick ahead)."""
    rng = np.random.default_rng(5)
    g, k, rows = Pong(seed=7, rules=2), Kick(), []
    for _ in range(40_000):
        kick = k(int(rng.poisson(0.09)), int(rng.poisson(0.09)))
        g.step(kick)
        rows.append((g.paddle, g.ball_x, g.ball_y, kick))
    paddle, bx, by, kick = map(np.array, zip(*rows))
    fit = F.game_fit(paddle[:-1], bx[:-1], by[:-1], kick[1:])
    assert fit["rallies"] > 15 and fit["rallies_with_the_same_hits_and_miss_tick"] == fit["rallies"]
    assert fit["ball_x_the_same"] == 1.0 and fit["ball_y_the_same"] == 1.0 and fit["paddle_in_the_same_place"] == 1.0
    assert F.pause_ticks(bx) == [822]                    # the replay's pause, measured the same way
    # a record whose every rally ends a tick later than the game's: the hits agree, the final tick does not
    jumps = np.flatnonzero(np.abs(np.diff(bx)) > 10) + 1
    late = [np.insert(a, jumps, a[jumps - 1]) for a in (paddle, bx, by)]
    late_kick = np.insert(kick, jumps, 0.0)
    off = F.game_fit(late[0][:-1], late[1][:-1], late[2][:-1], late_kick[1:])
    assert off["rallies"] == fit["rallies"] and off["rallies_with_the_same_hits_and_miss_tick"] == 0
    monkeypatch.setattr(game, "SPEED_KEPT", 0.8)
    assert F.game_fit(paddle[:-1], bx[:-1], by[:-1], kick[1:])["paddle_in_the_same_place"] < 0.9
    monkeypatch.setattr(game, "SPEED_KEPT", 0.9)
    monkeypatch.setattr(game, "FACE", 0.0)
    worse = F.game_fit(paddle[:-1], bx[:-1], by[:-1], kick[1:])
    assert worse["ball_x_the_same"] < 1.0 and worse["rallies_with_the_same_hits_and_miss_tick"] < worse["rallies"]


def test_a_kick_is_a_fifth_of_a_unit_over_the_regions_running_rate():
    k = Kick()
    assert k(0, 0) == 0.0 and k.up == pytest.approx(RATE_START * 0.999)
    k = Kick()
    up_rate = RATE_START * 0.999 + 0.001
    assert k(1, 0) == pytest.approx(KICK / up_rate)
    k = Kick()
    assert k(2, 1) == pytest.approx(KICK * (2 / (RATE_START * 0.999 + 0.002) - 1 / (RATE_START * 0.999 + 0.001)))


def test_a_busy_region_and_a_quiet_one_push_equally_hard_over_time():
    rng = np.random.default_rng(0)
    k, total = Kick(), 0.0
    ups, downs = Kick(), Kick()                  # each side alone, to see its own push
    up_push = down_push = 0.0
    for i in range(60_000):
        u, d = int(rng.poisson(3.0)), int(rng.poisson(0.05))
        kick, a, b = k(u, d), ups(u, 0), downs(0, d)
        if i >= 20_000:
            total, up_push, down_push = total + kick, up_push + a, down_push - b
    assert k.up == pytest.approx(3.0, rel=0.1) and k.down == pytest.approx(0.05, rel=0.3)
    assert up_push / 40_000 == pytest.approx(0.2, abs=0.01) and down_push / 40_000 == pytest.approx(0.2, abs=0.02)
    assert abs(total / 40_000) < 0.02            # so they cancel


def test_a_region_gone_silent_cannot_fling_the_paddle_with_one_spike():
    k = Kick()
    for _ in range(50_000):
        k(0, 0)
    assert k.up == 0.02
    assert 9.0 < k(1, 0) <= 10.0


def test_play_drives_the_second_pass_paddle_from_the_kicks_and_says_which_rules_it_used():
    p = Play(CONDITIONS["silent"], seed=4, gain=1.0, rules=2)
    start = p.game.paddle
    p.tic(1, 0)
    first = p.game.paddle - start
    assert first == pytest.approx(KICK / (RATE_START * 0.999 + 0.001))
    p.tic(0, 0)
    assert p.game.paddle - start == pytest.approx(first * (1 + SPEED_KEPT))
    assert p.row()["rules"] == 2 and Play(CONDITIONS["silent"], seed=4, gain=1.0).row()["rules"] == 1


def test_the_second_pass_noise_player_sweeps_the_court_and_has_no_endless_rallies():
    rows = [run.run_baseline(dict(brain="noise", condition="stim", seed=9300 + s, rules=2, tics=60_000)) for s in range(6)]
    hits = [h for r in rows for _, h in r["rallies"]]
    assert max(hits) < 15 and 0.4 < np.mean([h == 0 for h in hits]) < 0.7
    assert all(r["travel"] > 20_000 for r in rows)


def test_the_tracker_is_not_a_second_pass_player():
    with pytest.raises(ValueError):
        run.run_baseline(dict(brain="tracker", condition="stim", seed=1, rules=2, tics=10))


def test_the_rule_gives_back_a_paddle_track_made_with_it():
    """`rule_fit` reads a replay's rate columns, works out the spikes, and replays the paddle."""
    rng = np.random.default_rng(3)
    k, g = Kick(), Pong(seed=1, rules=2)
    rows = []
    for _ in range(5000):
        kick = k(int(rng.poisson(0.09)), int(rng.poisson(0.09)))
        g.step(kick)
        rows.append((g.paddle, g.ball_x, kick, k.up, k.down))
    paddle, ball_x, kick, up, down = map(np.array, zip(*rows))
    fit = F.rule_fit(paddle, ball_x, kick, up, down)
    assert fit["kicks_given_back_exactly"] > 0.999 and fit["steps_given_back_within_a_hundredth"] > 0.97
    assert fit["kick_recorded_ticks_ahead"] == 0
    # the published replay shows each kick one tick before the paddle moves by it: that must be found too
    ahead = F.rule_fit(paddle[:-1], ball_x[:-1], kick[1:], up[1:], down[1:])
    assert ahead["kick_recorded_ticks_ahead"] == 1 and ahead["steps_given_back_within_a_hundredth"] > 0.97
    assert ahead["kicks_given_back_exactly"] > 0.999
    fit = F.rule_fit(paddle, ball_x, kick * 1.3, up, down)
    assert fit["kicks_given_back_exactly"] < 0.95


def test_each_pass_is_scored_from_its_own_sessions_only(tmp_path):
    from dives.pong import analyse as A
    one, two = A.files_of(tmp_path, 1), A.files_of(tmp_path, 2)
    assert one[0].name == "sessions.jsonl" and two[0].name == "sessions_pass2.jsonl"
    assert one[1].name == "summary.json" and two[1].name == "summary_pass2.json" and two[2] != one[2]
    A.check_pass([dict(rules=2), dict(rules=2)], 2)
    A.check_pass([dict(), dict(rules=1)], 1)               # first-pass rows were written before rows said
    with pytest.raises(ValueError):
        A.check_pass([dict(rules=2), dict()], 2)
    with pytest.raises(ValueError):
        A.check_pass([dict(rules=2)], 1)
    with pytest.raises(ValueError):
        A.files_of(tmp_path, 3)


def test_a_brain_can_be_heard_through_fewer_neurons_and_the_row_keeps_the_true_count():
    from dives.pong import maps
    assert maps.LISTEN == {"culture": 0.02} and maps.listen_of("worm") == 1.0
    full = Play(CONDITIONS["silent"], seed=4, gain=1.0, rules=2)
    thin = Play(CONDITIONS["silent"], seed=4, gain=1.0, rules=2, listen=0.02)
    again = Play(CONDITIONS["silent"], seed=4, gain=1.0, rules=2, listen=0.02)
    rng = np.random.default_rng(1)
    for _ in range(30_000):
        u, d = int(rng.poisson(4.5)), int(rng.poisson(4.5))
        full.tic(u, d), thin.tic(u, d), again.tic(u, d)
    sent_up = sent_down = 0
    rng = np.random.default_rng(1)
    for _ in range(30_000):
        sent_up, sent_down = sent_up + int(rng.poisson(4.5)), sent_down + int(rng.poisson(4.5))
    assert (thin.row()["spikes_up"], thin.row()["spikes_down"]) == (sent_up, sent_down)    # what the brain fired,
    assert (full.row()["spikes_up"], full.row()["spikes_down"]) == (sent_up, sent_down)    # not what was heard
    assert thin.kick.up == pytest.approx(0.09, rel=0.35) and full.kick.up == pytest.approx(4.5, rel=0.1)
    assert thin.totals["travel"] > 3 * full.totals["travel"]         # few spikes, each a real kick: the paddle sweeps
    assert thin.row() == again.row()
    with pytest.raises(ValueError):
        Play(CONDITIONS["silent"], seed=4, gain=1.0, listen=0.5)     # the first pass heard every spike


PILOT = range(9300, 9320)          # never a registered seed: a test must not play the sessions the gate will read


def _noise_rows(seeds=PILOT, **over):
    return [dict(run.run_baseline(dict(brain="noise", condition="stim", seed=s, rules=2)), brain="noise", condition="stim",
                 seed=s, tics=120_000, **over) for s in seeds]


def _flat(seed, long_share):
    """A made-up session of 100 evenly spread rallies, `long_share` of them six hits: in one session in four
    the long ones come early, in the rest late, so that over 20 sessions the gains average nothing."""
    n = round(100 * long_share)
    long = set(range(n)) if seed % 4 == 0 else set(range(100 - n, 100))
    return dict(brain="noise", condition="stim", seed=seed, rules=2, tics=120_000, hit_tics=[],
                rallies=[[1200 * (i + 1) - 1, 6 if i in long else 0] for i in range(100)])


def test_the_game_check_needs_all_twenty_noise_sessions_and_a_tail_like_the_papers():
    from dives.pong import analyse as A
    assert list(A.GAME_CHECK_SEEDS) == list(range(201, 221)) and A.GAME_CHECK_LONG == (0.008, 0.025)
    rows = _noise_rows()
    check = A.game_check(rows, PILOT)
    assert check["passed"] and 0.008 <= check["five_or_more"] <= 0.025
    assert not A.game_check(rows, A.GAME_CHECK_SEEDS)["passed"]            # pilot rows are not the registered ones
    assert not A.game_check(rows[:-1], PILOT)["passed"] and "9319" in A.game_check(rows[:-1], PILOT)["why"]
    assert not A.game_check([dict(r, rules=1) for r in rows], PILOT)["passed"]
    assert not A.game_check([dict(r, tics=12_000) for r in rows], PILOT)["passed"]
    # the tail alone: sessions with no gain at all pass at 2% long rallies and fail at 0% and at 20%
    for share, ok in ((0.02, True), (0.0, False), (0.2, False), (0.03, False)):
        check = A.game_check([_flat(s, share) for s in PILOT], PILOT)
        assert check["gain"]["verdict"] == "no difference shown" and check["passed"] is ok, share
    # the gain alone: a tail inside the bounds, all of it late
    rising = [_flat(4 * s + 1, 0.02) | dict(seed=s) for s in PILOT]          # every session's long rallies late
    check = A.game_check(rising, PILOT)
    assert 0.008 <= check["five_or_more"] <= 0.025 and not check["passed"]


def test_no_brain_is_dispatched_before_the_game_check_and_rules_are_never_mixed_in_a_file(tmp_path, monkeypatch):
    import json
    from dives.pong import analyse as A
    queued = []

    class Pool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def imap_unordered(self, fn, jobs, chunksize):
            queued.extend(jobs)
            return iter(())

    monkeypatch.setattr(run, "get_context", lambda kind: type("C", (), {"Pool": Pool}))
    out, other = tmp_path / "s.jsonl", tmp_path / "fly.jsonl"
    tail = ["--root", str(tmp_path), "--rules", "2"]
    brain = ["--brains", "culture", "--conditions", "stim", "--seeds", "201"]
    with pytest.raises(SystemExit, match="A1.5"):
        run.main(brain + ["--out", str(out)] + tail)                  # nothing played yet
    with pytest.raises(SystemExit, match="pilot seed"):
        run.main(brain + ["--out", str(out), "--pilot-tics", "600"] + tail)      # shortening it is no way round
    assert not queued
    run.main(["--brains", "culture", "--conditions", "stim", "--seeds", "9000", "--out", str(out)] + tail)
    assert [j["seed"] for j in queued] == [9000]                      # a pilot seed is not held back
    queued.clear()
    good = [dict(_flat(s, 0.02), config="straight") for s in A.GAME_CHECK_SEEDS]
    bad = [dict(_flat(s, 0.2), config="straight") for s in A.GAME_CHECK_SEEDS]
    for rows in (good[:5], bad):
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(SystemExit, match="A1.5"):
            run.main(brain + ["--out", str(out)] + tail)
        with pytest.raises(SystemExit, match="A1.5"):                 # nor through the fly's own file
            run.main(brain + ["--out", str(other), "--game-check", str(out)] + tail)
    with pytest.raises(SystemExit, match="A1.5"):
        run.main(brain + ["--out", str(other), "--game-check", str(tmp_path / "missing.jsonl")] + tail)
    assert not queued
    out.write_text("".join(json.dumps(r) + "\n" for r in good))
    run.main(brain + ["--out", str(out)] + tail)
    run.main(brain + ["--out", str(other), "--game-check", str(out)] + tail)
    assert [(j["brain"], j["rules"]) for j in queued] == [("culture", 2)] * 2
    queued.clear()
    with pytest.raises(SystemExit, match="rules"):
        run.main(["--brains", "noise", "--conditions", "stim", "--seeds", "201", "--out", str(out), "--root", str(tmp_path)])
    assert not queued
    # and at the moment of writing, whatever was checked at the start: the file is held alone while it is read
    import fcntl
    order = []
    real = fcntl.flock
    monkeypatch.setattr(fcntl, "flock", lambda fh, how: (order.append(("lock", how, fh.tell())), real(fh, how))[1])
    run.append(tmp_path / "locked.jsonl", dict(brain="noise", rules=2, seed=1))
    assert order == [("lock", fcntl.LOCK_EX, 0)] and len((tmp_path / "locked.jsonl").read_text().splitlines()) == 1
    run.append(out, dict(brain="noise", rules=2, seed=1))
    with pytest.raises(SystemExit, match="rules"):
        run.append(out, dict(brain="noise", seed=2))
    fresh = tmp_path / "new.jsonl"
    run.append(fresh, dict(brain="noise", seed=2))
    with pytest.raises(SystemExit, match="rules"):
        run.append(fresh, dict(brain="noise", rules=2, seed=3))
    assert len(fresh.read_text().splitlines()) == 1


def test_the_ball_turns_at_a_side_wall_from_where_it_stands():
    g = Pong(seed=1, rules=2)
    g.ball_x, g.ball_y, g.dx, g.dy = 300.0, 0.4, 2.0, -1.97
    g.step(0.0)
    assert g.ball_y == pytest.approx(-1.57) and g.dy == 1.97     # past the wall, as the replay's ball goes
    g.step(0.0)
    assert g.ball_y == pytest.approx(0.4)
    g.ball_y, g.dy = 599.0, 1.5
    g.step(0.0)
    assert g.ball_y == pytest.approx(600.5) and g.dy == -1.5
    one = Pong(seed=1)                                           # the first pass mirrored it
    one.ball_x, one.ball_y, one.dx, one.dy = 300.0, 0.4, 2.0, -1.97
    one.step(0.0)
    assert one.ball_y == pytest.approx(1.57)
