"""The scoring: the paper's three measures in its two windows, and the registered comparisons."""

import math

import numpy as np
import pytest

from dives.pong import analyse as A

MIN = 6000   # tics in a minute


def _row(rallies, brain="culture", condition="stim", seed=1, config="straight", hit_tics=None):
    if hit_tics is None:                       # every hit just before its rally's end
        hit_tics = [end - 1 for end, hits in rallies for _ in range(hits)]
    return dict(brain=brain, config=config, condition=condition, seed=seed, rallies=rallies, hit_tics=hit_tics,
                tics=20 * MIN)


def test_the_hit_rate_counts_each_arrival_of_the_ball_in_the_window_it_happened_in():
    # one rally of four hits that starts in T1 and ends in T2: two hits fall in each window, the miss in T2
    row = _row([[100, 0], [5 * MIN + 700, 4]], hit_tics=[5 * MIN - 1100, 5 * MIN - 500, 5 * MIN + 100, 5 * MIN + 699])
    m = A.measures(row)
    assert m["t1"]["hit_rate"] == pytest.approx(2 / 3) and m["t2"]["hit_rate"] == pytest.approx(2 / 3)
    assert m["hit_rate_gain"] == pytest.approx(0.0)
    # the paper's measure puts all four hits in T2 and none in T1
    assert m["t1"]["rally_length"] == 0.0 and m["t2"]["rally_length"] == 4.0


def test_windows_split_at_five_minutes_by_when_the_rally_ended():
    m = A.measures(_row([[1000, 0], [5 * MIN, 2], [5 * MIN + 1, 4], [19 * MIN, 0], [20 * MIN, 2]]))
    t1, t2 = ({k: v for k, v in m[w].items() if k != "hit_rate"} for w in ("t1", "t2"))
    assert t1 == dict(rallies=2, rally_length=1.0, aces=0.5, long=0.0)
    assert t2 == dict(rallies=3, rally_length=2.0, aces=pytest.approx(1 / 3), long=pytest.approx(1 / 3))
    assert m["gain"] == 1.0


def test_a_long_rally_is_three_hits_or_more_as_in_the_deposited_data():
    m = A.measures(_row([[100, 3], [200, 2], [5 * MIN + 5, 3]]))
    assert m["t1"]["long"] == 0.5 and m["t2"]["long"] == 1.0


def test_a_window_with_no_finished_rally_has_no_measure():
    m = A.measures(_row([[100, 1]]))
    assert m["t2"]["rallies"] == 0 and math.isnan(m["t2"]["rally_length"]) and math.isnan(m["gain"])


def test_difference_is_the_mean_with_a_bootstrap_interval_and_a_verdict_word():
    up = A.difference(np.arange(20) * 0.01 + 0.3)
    assert up["verdict"] == "higher" and up["ci_low"] > 0 and up["n"] == 20 and up["mean"] == pytest.approx(0.395)
    assert A.difference(-np.arange(20) * 0.01 - 0.3)["verdict"] == "lower"
    flat = A.difference(np.array([0.5, -0.5] * 10))
    assert flat["verdict"] == "no difference shown" and flat["ci_low"] < 0 < flat["ci_high"]
    gaps = A.difference(np.array([0.2, 0.3, np.nan, 0.25]))
    assert gaps["n"] == 3 and gaps["dropped"] == 1


def _sessions(gains: dict, n=12):
    """`gains[condition]` = (t1 rally length, t2 rally length) built from whole rallies."""
    rows = []
    for condition, (a, b) in gains.items():
        for seed in range(1, n + 1):
            wob = seed % 3                                         # some spread between sessions
            t1 = [[100 + i, a + (i + wob) % 2] for i in range(10)]
            t2 = [[5 * MIN + 100 + i, b + (i + wob) % 2] for i in range(30)]
            rows.append(_row(t1 + t2, condition=condition, seed=seed))
    return rows


def test_a_brain_that_improves_only_with_learning_on_passes_l1_and_l2():
    s = A.summarise(_sessions({"stim": (0, 2), "frozen": (0, 0), "silent": (0, 1), "nofb": (0, 0), "rest": (0, 0)}))
    c = s["brains"]["culture.straight"]["tests"]
    assert c["L1"]["verdict"] == "higher" and c["L2"]["verdict"] == "higher"
    assert c["L1_hit_rate"]["verdict"] == "higher" and c["L2_hit_rate"]["verdict"] == "higher"
    assert c["F1"]["verdict"] == "higher" and c["F2"]["verdict"] == "higher" and c["F3"]["verdict"] == "higher"
    assert s["brains"]["culture.straight"]["learns"] is True and s["brains"]["culture.straight"]["ordering_as_paper"] is True


def test_a_brain_that_improves_the_same_with_learning_off_does_not_pass():
    s = A.summarise(_sessions({"stim": (0, 2), "frozen": (0, 2), "silent": (0, 2), "nofb": (0, 2), "rest": (0, 0)}))
    b = s["brains"]["culture.straight"]
    assert b["tests"]["L1"]["verdict"] == "higher" and b["tests"]["L2"]["verdict"] == "no difference shown"
    assert b["learns"] is False and b["ordering_as_paper"] is False


def test_comparisons_pair_sessions_by_seed_and_refuse_missing_ones():
    rows = _sessions({"stim": (0, 2), "frozen": (0, 0)})
    rows = [r for r in rows if not (r["condition"] == "frozen" and r["seed"] == 3)]
    with pytest.raises(ValueError, match="seeds"):
        A.summarise(rows)


def test_duplicate_sessions_are_refused():
    rows = _sessions({"stim": (0, 2)})
    with pytest.raises(ValueError, match="duplicate"):
        A.summarise(rows + rows[:1])


def test_hedges_g_matches_a_hand_calculation():
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 1.0, 2.0, 3.0])
    sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    assert A.hedges_g(a, b) == pytest.approx(1.0 / sd * (1 - 3 / (4 * 6 - 1)))


def test_the_time_course_is_the_hit_rate_in_equal_slices_of_the_session():
    row = _row([[100, 0], [10 * MIN + 5, 1]], hit_tics=[10 * MIN + 1])
    course = A.time_course(row, slices=4)
    assert course[0] == 0.0 and math.isnan(course[1]) and course[2] == 0.5 and math.isnan(course[3])


def test_charts_are_drawn_for_every_brain_that_was_run(tmp_path):
    pytest.importorskip("matplotlib")
    rows = _sessions({"stim": (1, 2), "frozen": (1, 1), "silent": (1, 1), "nofb": (1, 1)})
    rows += [dict(r, brain="still", condition="stim") for r in rows if r["condition"] == "frozen"]
    A.charts(rows, A.summarise(rows), tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"rally_length.png", "tests.png", "time_course.png"}
    assert all(p.stat().st_size > 5000 for p in tmp_path.iterdir())


def test_weight_changes_compare_a_session_with_its_frozen_twin(tmp_path):
    (tmp_path / "weights").mkdir()
    pre, post = np.array([0, 0, 1, 2]), np.array([1, 2, 2, 3])
    np.save(tmp_path / "weights" / "culture.straight.frozen.s1.npy", np.array([1.0, 1.0, 1.0, 1.0]))
    np.save(tmp_path / "weights" / "culture.straight.stim.s1.npy", np.array([0.5, 0.5, 1.5, 1.5]))
    rows = [_row([[100, 0]], condition=c) for c in ("stim", "frozen")]
    got = A.weight_changes(tmp_path, rows, wiring=lambda brain, seed: (pre, post, {0}, {3}))
    assert got == {"culture.straight": {"stim": dict(sessions=1, mean_abs_change=0.5, sensory_strength_left=0.5,
                                                     motor_strength_left=1.5)}}


def test_responding_to_feedback_needs_full_feedback_to_beat_silence_on_both_measures():
    yes = A.summarise(_sessions({"stim": (1, 2), "frozen": (1, 1), "silent": (1, 1), "nofb": (1, 1)}))
    assert yes["brains"]["culture.straight"]["responds_to_feedback"] is True
    no = A.summarise(_sessions({"stim": (1, 2), "frozen": (1, 1), "silent": (1, 2), "nofb": (1, 1)}))
    assert no["brains"]["culture.straight"]["responds_to_feedback"] is False
    assert no["brains"]["culture.straight"]["tests"]["F2"]["verdict"] == "higher"


def _longer_rallies_same_share_returned(condition, n=12):
    """Sessions whose rally length rises from T1 to T2 while the share of balls returned stays the same:
    the hits of the long late rallies are spread so a quarter fall in T1, with a quarter of the misses."""
    rows = []
    for seed in range(1, n + 1):
        wob = seed % 3
        t1 = [[100 + i, (i + wob) % 2] for i in range(10)]
        t2 = [[5 * MIN + 100 + i, 2 + (i + wob) % 2] for i in range(30)]
        hits = sum(h for _, h in t1 + t2)
        assert hits == 80
        rows.append(_row(t1 + t2, condition=condition, seed=seed,
                         hit_tics=[50] * 20 + [5 * MIN + 50] * 60))
    return rows


def test_learning_is_not_said_when_only_the_papers_measure_beats_learning_off():
    rows = _longer_rallies_same_share_returned("stim") + _sessions({"frozen": (0, 0), "silent": (0, 0), "nofb": (0, 0)})
    b = A.summarise(rows)["brains"]["culture.straight"]
    assert b["tests"]["L1"]["verdict"] == b["tests"]["L2"]["verdict"] == "higher"
    assert b["tests"]["L2_hit_rate"]["verdict"] == "no difference shown"
    assert b["learns"] is False
    assert b["tests"]["F1"]["verdict"] == "higher" and b["tests"]["F1_hit_rate"]["verdict"] == "no difference shown"
    assert b["responds_to_feedback"] is False


def test_a_comparison_missing_more_than_a_fifth_of_its_sessions_is_not_scored():
    most = A.difference(np.array([0.3, 0.4, 0.35, 0.3, 0.4, 0.35, 0.3, 0.4, np.nan, np.nan]))
    assert most["verdict"] == "higher" and most["dropped"] == 2
    few = A.difference(np.array([0.3, 0.4, 0.35, 0.3, 0.4, 0.35, 0.3, np.nan, np.nan, np.nan]))
    assert few["verdict"] == "not scorable" and few["mean"] is None and few["dropped"] == 3
    rows = _sessions({"stim": (0, 2), "frozen": (0, 0), "silent": (0, 0), "nofb": (0, 0)})
    for r in rows:
        if r["condition"] == "stim" and r["seed"] <= 4:              # four of twelve end no rally after minute five
            r["rallies"] = [x for x in r["rallies"] if x[0] <= 5 * MIN]
            r["hit_tics"] = [t for t in r["hit_tics"] if t <= 5 * MIN]
    b = A.summarise(rows)["brains"]["culture.straight"]
    assert b["tests"]["L1"]["verdict"] == "not scorable" and b["learns"] is False
