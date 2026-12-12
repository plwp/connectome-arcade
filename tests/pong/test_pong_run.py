"""The channel maps, the players without a brain, and the runner's bookkeeping (no simulator needed)."""

import json

import pytest

pytest.importorskip("numba")

from dives.pong import maps, run  # noqa: E402
from dives.pong.analyse import measures  # noqa: E402
from dives.spiking import brains  # noqa: E402


def test_layouts_use_eight_sites_and_disjoint_up_and_down_channels():
    for brain in ("culture", "worm", "fly", "cl_random"):
        lay = maps.layout_of(brain)
        assert len(lay.sites) == 8 and not set(lay.up) & set(lay.down)
        assert not {c for s in lay.sites for c in s} & (set(lay.up) | set(lay.down))
        swapped = maps.layout_of(brain, "swapped")
        assert (swapped.up, swapped.down, swapped.sites) == (lay.down, lay.up, lay.sites)
    with pytest.raises(ValueError):
        maps.layout_of("culture", "sideways")


def test_the_array_layout_is_the_registered_one_and_the_fly_hears_one_eye_a_side():
    lay = maps.layout_of("culture")
    assert tuple(s[0] for s in lay.sites) == brains.PONG_SENSORY and lay.up == brains.PONG_UP
    fly = maps.layout_of("fly")
    assert fly.sites[:4] == ((9, 10),) * 4 and fly.sites[4:] == ((14, 13),) * 4
    assert (fly.up, fly.down) == ((54,), (49,))                      # right DNa02 moves the paddle up


def test_a_gain_is_registered_for_every_brain_within_the_registered_limits():
    assert set(maps.GAIN) == {"culture", "worm", "fly", "cl_random"}
    assert all(0.25 <= g <= 25 for g in maps.GAIN.values())


def _baseline(brain, seed=3, tics=120_000):
    return run.run_baseline(dict(brain=brain, condition="stim", seed=seed, tics=tics))


def test_the_still_paddle_hits_about_four_serves_in_ten_and_the_tracker_never_misses():
    still = [_baseline("still", seed) for seed in range(1, 6)]
    hits = sum(r["hits"] for r in still)
    misses = sum(r["misses"] for r in still)
    assert all(r["travel"] == 0 for r in still)
    # A paddle 250 tall on a 600 wall meets about four serves in ten; a serve it meets comes straight back to
    # it more often than not, so a still paddle averages over one hit a rally.
    assert sum(r[1] > 0 for row in still for r in row["rallies"]) / misses == pytest.approx(0.42, abs=0.08)
    assert 0.8 < hits / misses < 2.5
    tracker = _baseline("tracker", tics=20_000)
    assert tracker["misses"] == 0 and tracker["hits"] >= 30


def test_the_noise_paddle_moves_and_is_the_same_for_the_same_seed():
    a, b = _baseline("noise", 2, 30_000), _baseline("noise", 2, 30_000)
    assert a == b and a["travel"] > 1000 and a != _baseline("noise", 3, 30_000)


def test_a_session_row_scores_and_names_itself(tmp_path):
    job = dict(brain="still", config="straight", condition="stim", seed=4, root=str(tmp_path))
    row = run.run_session(job)
    assert (row["brain"], row["condition"], row["seed"], row["tics"]) == ("still", "stim", 4, 120_000)
    assert json.loads(json.dumps(row)) == row
    m = measures(row)
    assert m["t1"]["rallies"] + m["t2"]["rallies"] == row["misses"]
    assert run.session_name(job) == "still.straight.stim.s4"


def test_seed_lists_parse_and_finished_sessions_are_skipped(tmp_path):
    assert run.parse_seeds("1-3,9") == [1, 2, 3, 9]
    out = tmp_path / "sessions.jsonl"
    args = ["--brains", "still", "--conditions", "stim", "--seeds", "1-2", "--out", str(out), "--root", str(tmp_path),
            "--workers", "1", "--pilot-tics", "2000"]
    assert run.main(args) == 0 and len(out.read_text().splitlines()) == 2
    assert run.main(args) == 0 and len(out.read_text().splitlines()) == 2      # nothing replayed
    args[5] = "1-3"
    assert run.main(args) == 0
    assert sorted(json.loads(x)["seed"] for x in out.read_text().splitlines()) == [1, 2, 3]


def test_a_player_without_a_brain_leaves_the_same_per_tic_record_and_plays_the_same(tmp_path):
    import numpy as np

    job = dict(brain="noise", config="straight", condition="stim", seed=3, tics=3000)
    plain = run.run_baseline(job)
    traced = run.run_baseline({**job, "root": str(tmp_path)})
    assert traced == plain
    tics = np.load(tmp_path / "traces" / "noise.straight.stim.s3.npz")["tics"]
    assert tics.shape == (3000, 7)
    assert int((tics[:, 6] == 1).sum()) == plain["hits"] and int((tics[:, 6] == 2).sum()) == plain["misses"]
    assert int(tics[:, 3].sum()) == plain["spikes_up"] and int(tics[:, 4].sum()) == plain["spikes_down"]
    assert not list(tmp_path.glob("weights/*"))
    # in time order: the hits and the rally ends are on the tics the row says
    assert (np.flatnonzero(tics[:, 6] == 1) + 1).tolist() == plain["hit_tics"]
    assert (np.flatnonzero(tics[:, 6] == 2) + 1).tolist() == [end for end, _ in plain["rallies"]]
    from dives.pong.session import CONDITIONS, Play
    again = Play(CONDITIONS["stim"], 3, 1.0, trace=True)
    for up, down in tics[:500, 3:5]:
        again.tic(int(up), int(down))
    assert np.array_equal(np.array(again.trace, dtype=np.int16), tics[:500])       # ball and paddle, tic by tic
