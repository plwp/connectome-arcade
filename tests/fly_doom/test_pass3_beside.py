"""What is reported beside the third learning pass's tests: per replicate, and how often a brain stepped."""

import pytest

pytest.importorskip("numba")

from dives.fly_doom import pass3_beside as B  # noqa: E402


def _row(arm, rep, seed, survived, left=0, right=0, phase="test"):
    return dict(arm=arm, phase=phase, rep=rep, seed=seed, survived=survived, left=left, right=right,
                stay=survived - left - right)


def test_each_replicate_is_scored_on_its_own_and_training_games_are_left_out():
    rows = [_row("worm_dish3", 0, 1, 100), _row("worm_dish3", 0, 2, 200), _row("worm_dish3", 1, 1, 400),
            _row("worm_dish3", 0, 6001, 999, phase="train"), _row("reflex", 0, 1, 300, phase="relog")]
    assert B.per_replicate(rows) == {"reflex": {"0": 300.0}, "worm_dish3": {"0": 150.0, "1": 400.0}}


def test_the_share_of_tics_stepped_counts_both_sides_over_all_tics_survived():
    rows = [_row("fly_dish3", 0, 1, 100, left=10, right=5), _row("fly_dish3", 0, 2, 300, left=0, right=25),
            _row("fly_dish3", 0, 6001, 100, left=100, phase="matched")]
    assert B.stepped(rows) == {"fly_dish3": dict(share=0.1, left=10, right=30, each={"0": dict(left=10, right=30)})}


def test_steps_are_counted_away_from_and_toward_the_warning_only_on_tics_that_carry_one(tmp_path):
    import gzip
    import json

    from dives.fly_doom.play import ENERGY_FLOOR, LEFT, RIGHT, STAY

    loud, quiet = ENERGY_FLOOR * 4, 0.0
    tics = [[RIGHT, loud, quiet], [LEFT, loud, quiet], [STAY, loud, quiet], [LEFT, quiet, loud],    # warned: 2 away, 1 toward
            [RIGHT, quiet, quiet], [STAY, quiet, quiet]]                                             # no warning
    with gzip.open(tmp_path / "worm_dish3.r0.s1-10.jsonl.gz", "wt") as f:
        f.write(json.dumps(dict(arm="worm_dish3", rep=0, seed=1, survived=6, tics=tics)) + "\n")
    one = dict(warned=4, away=2, toward=1, away_share=0.5, toward_share=0.25, aim=0.667, unwarned=2, stepped_unwarned=1)
    assert B.away(tmp_path) == {"worm_dish3": dict(one, each={"0": one})}


def test_each_replicate_is_tested_against_its_own_untrained_brain_and_its_own_training_games():
    def game(arm, phase, rep, seed, survived, episode=0):
        return dict(arm=arm, phase=phase, rep=rep, seed=seed, survived=survived, episode=episode)

    rows = []
    for rep, gain in ((0, 0), (1, 60)):
        for e in range(30):                                   # training: replicate 1 pulls away from its twin, 0 does not
            rows.append(game("culture_dish3", "train", rep, 6000 + 1000 * rep + e, 200 + (gain if e >= 20 else 0), e))
            rows.append(game("culture_dish3", "matched", rep, 6000 + 1000 * rep + e, 200, e))
        for seed in range(1, 11):
            rows.append(game("culture_dish3", "test", rep, seed, 250 + seed + 40 * rep))
            rows.append(game("culture_frozen", "test", rep, seed, 250 + seed))
            rows.append(game("worm_dish3", "test", rep, seed, 230))
            rows.append(game("worm_lateral_dish3", "test", rep, seed, 200 + 20 * rep))
        rows.append(game("worm_frozen", "test", 0, rep + 1, 190))
    rows += [game("worm_frozen", "test", 0, seed, 190) for seed in range(3, 11)]
    got = B.each_replicate(rows)
    assert [got["culture_dish3"][r]["L1"]["verdict"] for r in "01"] == ["no change shown", "rises"]
    assert [got["culture_dish3"][r]["L2"]["mean_difference"] for r in "01"] == [0.0, 40.0]
    assert [got["worm_dish3"][r]["L2"]["mean_difference"] for r in "01"] == [40.0, 40.0]      # one untrained worm for both
    assert {k: v["mean_difference"] for k, v in got["worm_dish3"]["0"]["L3"].items()} == {"0": 30.0, "1": 10.0}
    assert "L1" not in got["worm_dish3"]["0"]                # no training games in these rows
