"""Scoring the games played through the eyes: arms side by side on the same seeds, and what training did."""

import json

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import eye_score as S  # noqa: E402
from dives.fly_doom.analyse import paired  # noqa: E402


def _rows(path, arm, survived, first=201, **more):
    with open(path, "a") as fh:
        for k, v in enumerate(survived):
            row = dict(arm=arm, seed=first + k, survived=v, left=1, stay=2, right=3, **more)
            if more.get("phase") == "train":
                row = dict(dict(game=k, events=[]), **row)
            fh.write(json.dumps(row) + "\n")


def test_rows_are_gathered_by_arm_and_phase(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _rows(a, "eyes", [100, 200])
    _rows(a, "still", [50, 60])
    _rows(b, "eyes_rstdp", [300, 100], first=6001, phase="train")
    _rows(b, "eyes_rstdp", [150, 250], phase="test")
    played = S.load([a, b])
    assert sorted(played) == ["eyes", "eyes_rstdp", "still"]                 # rows without a phase are games played frozen
    assert [played["eyes_rstdp"][s]["survived"] for s in (201, 202)] == [150, 250]
    assert [r["survived"] for r in S.load([b], "train")["eyes_rstdp"].values()] == [300, 100]
    _rows(b, "eyes_rstdp", [1], phase="test")
    with pytest.raises(ValueError, match="twice"):
        S.load([b])


def test_arms_are_compared_on_the_seeds_they_share(tmp_path):
    a = tmp_path / "a.jsonl"
    _rows(a, "eyes", [100, 200, 300, 250])
    _rows(a, "still", [50, 60, 70, 500])
    _rows(a, "other", [1, 2])
    got = S.score(S.load([a]), (("eyes", "still"), ("eyes", "missing")))
    assert got["arms"]["eyes"] == dict(games=4, mean=212.5, median=225.0, least=100, most=300, left=1.0, stay=2.0, right=3.0)
    assert got["arms"]["other"]["games"] == 2
    assert got["comparisons"] == [dict(first="eyes", second="still", **paired(np.array([100, 200, 300, 250]), np.array([50, 60, 70, 500])))]
    with pytest.raises(ValueError, match="seeds differ"):
        S.score(S.load([a]), (("eyes", "other"),))


def test_the_training_curve_is_set_against_the_frozen_brain_on_the_same_games(tmp_path):
    t, c = tmp_path / "t.jsonl", tmp_path / "c.jsonl"
    trained = [100, 110, 120, 130, 140, 150]
    frozen = [100, 100, 100, 100, 100, 100]
    _rows(t, "eyes_rstdp", trained, first=6001, phase="train", hits=2, goods=3)
    _rows(c, "eyes", frozen, first=6001)
    got = S.curve(S.load([t], "train")["eyes_rstdp"], S.load([c])["eyes"])
    assert got["games"] == 6 and got["trained"] == trained and got["frozen"] == frozen
    assert got["thirds"] == [5.0, 25.0, 45.0]                                # trained minus frozen: first, middle and last third
    assert got["slope_per_game"] == pytest.approx(10.0) and got["goods"] == 18 and got["hits"] == 12
    assert got["all"] == paired(np.array(trained), np.array(frozen))
    assert got["last_third"] == paired(np.array(trained[4:]), np.array(frozen[4:]))
    with pytest.raises(ValueError, match="seeds differ"):
        S.curve(S.load([t], "train")["eyes_rstdp"], {6001: dict(survived=1)})


def test_the_pulses_an_arm_was_given_are_counted_from_what_reached_it():
    def game(k, survived, events):
        return dict(seed=6001 + k, game=k, survived=survived, events=events)
    own = {6001: game(0, 50, [[34, 1], [49, -1]]), 6002: game(1, 90, [[34, 1], [69, 1], [89, -1]]), 6003: game(2, 20, [[19, -1]])}
    sham = {6001: game(0, 70, []), 6002: game(1, 10, []), 6003: game(2, 40, [])}
    training = dict(eyes_rstdp=own, eyes_rstdp_sham=sham, eyes_stdp=own)
    assert S.given("eyes_rstdp", training) == dict(rewards=3, hits=3, punishments=12)
    # the control gets the next game's outcomes (the last gets the first's), and only those before its own game ended
    assert S.given("eyes_rstdp_sham", training) == dict(rewards=3, hits=0, punishments=0)
    assert S.given("eyes_stdp", training) == dict(rewards=0, hits=0, punishments=0)
    with pytest.raises(ValueError, match="seed order"):
        S.given("eyes_rstdp", dict(eyes_rstdp={6001: game(1, 5, []), 6002: dict(game(0, 5, []), seed=6002)}))


def test_main_writes_one_file(tmp_path):
    a, t, out = tmp_path / "a.jsonl", tmp_path / "t.jsonl", tmp_path / "out.json"
    _rows(a, "eyes", [100, 200])
    _rows(a, "still", [50, 60])
    _rows(a, "eyes", [90, 95, 80], first=6001)
    _rows(t, "eyes_rstdp", [100, 99, 98], first=6001, phase="train", hits=1, goods=0)
    _rows(t, "eyes_rstdp", [150, 250], phase="test")
    (tmp_path / "t.json").write_text(json.dumps(dict(arm="eyes_rstdp", connections=5, moved=2)))
    assert S.main(["--rows", str(a), str(t), "--weights", str(tmp_path / "t.json"), "--out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["test_seeds"] == [201, 202] and got["train_seeds"] == [6001, 6003]
    assert sorted(got["arms"]) == ["eyes", "eyes_rstdp", "still"] and got["arms"]["eyes"]["mean"] == 150.0
    assert [(c["first"], c["second"]) for c in got["comparisons"]] == [("eyes", "still"), ("eyes_rstdp", "eyes")]
    assert got["training"]["eyes_rstdp"]["trained"] == [100, 99, 98] and got["training"]["eyes_rstdp"]["frozen"] == [90, 95, 80]
    assert got["training"]["eyes_rstdp"]["given"] == dict(rewards=0, hits=0, punishments=0)
    assert got["weights"] == {"eyes_rstdp": dict(connections=5, moved=2)}
