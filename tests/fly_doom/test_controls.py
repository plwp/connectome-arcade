"""The two wiring controls keep what they say they keep."""

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import connectome as C  # noqa: E402


def toy():
    ids = np.arange(100, 108)
    ann = {100: ("A", "left"), 101: ("A", "right"), 102: ("B", "left"), 103: ("B", "right"),
           104: ("B", "left"), 105: ("B", "right"), 106: ("M", "center"), 107: ("", "left")}
    ann = {k: dict(cell_type=t, hemibrain_type="", side=s, super_class="central") for k, (t, s) in ann.items()}
    rng = np.random.default_rng(0)
    pre, post = rng.integers(0, 8, 400), rng.integers(0, 8, 400)
    return C.Connectome(ids, pre, post, rng.integers(-5, 9, 400)), ann


def test_target_shuffle_keeps_sources_and_strengths():
    con, _ = toy()
    sh = C.shuffled(con, 1)
    assert np.array_equal(sh.pre, con.pre) and np.array_equal(sh.weight, con.weight)
    assert sorted(sh.post) == sorted(con.post) and not np.array_equal(sh.post, con.post)


def test_lateral_shuffle_only_moves_targets_to_their_partner():
    con, ann = toy()
    sh = C.lateral_shuffled(con, ann, 1)
    partner = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4, 6: 6, 7: 7}
    moved = sh.post != con.post
    assert 0.3 < moved[np.isin(con.post, [0, 1, 2, 3, 4, 5])].mean() < 0.7
    assert all(partner[int(a)] == int(b) for a, b in zip(con.post[moved], sh.post[moved]))
    assert not moved[np.isin(con.post, [6, 7])].any()       # midline and untyped neurons stay
    assert np.array_equal(sh.pre, con.pre) and np.array_equal(sh.weight, con.weight)
