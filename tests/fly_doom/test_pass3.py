"""The third learning pass (README amendment 8): its arms, its saves and the job that runs it to its end."""

from pathlib import Path

import pytest

pytest.importorskip("numba")

from dives.fly_doom import learn, train_job  # noqa: E402
from dives.spiking import brains  # noqa: E402


def test_every_third_pass_arm_trains_with_exact_scaling_and_the_reward_arms_spare_the_input():
    assert len(learn.PASS3) == 12
    for name, spec in learn.PASS3.items():
        rule = brains.RULES[spec["mode"]]
        assert rule.exact_scaling, name
        assert rule.punish_spares_input == (spec["protocol"] == "reward"), name
        assert learn.ARMS[name] is spec and learn.frozen_arm(name) in learn.ARMS


def test_the_fly_saves_more_often_and_its_last_save_is_the_one_scored():
    assert learn.segment_of("fly_reward3") == 5 and learn.segment_of("worm_reward3") == 10
    assert learn.segment_of("fly_dish3") == learn.segment_of("fly_lateral_dish3") == 3      # A8.7
    assert learn.final_weights(Path("r"), "fly_dish3", 0) == Path("r/weights/fly_dish3.r0.160.npy")
    assert learn.segment_of("fly_rstdp") == 10                       # the second run's arms are as they ran
    assert learn.final_weights(Path("r"), "fly_reward3", 0) == Path("r/weights/fly_reward3.r0.96.npy")
    assert learn.final_weights(Path("r"), "worm_dish3", 1) == Path("r/weights/worm_dish3.r1.96.npy")
    assert learn.final_weights(Path("r"), "worm_dish", 1) == Path("r/weights/worm_dish.r1.6.npy")


def test_training_never_touches_the_registered_seeds_and_replicates_do_not_share_games():
    a, b = (set(learn.train_seeds("culture_reward3", r)) for r in (0, 1))
    assert len(a) == len(b) == 960 and not a & b and min(a | b) > 50


def test_a_stopped_fly_arm_resumes_from_its_last_whole_save(tmp_path):
    import json

    seeds = learn.train_seeds("fly_reward3", 0)
    out = tmp_path / "rows.jsonl"
    rows = [dict(arm="fly_reward3", phase="train", rep=0, seed=s) for s in seeds[:12]]     # two saves and two games
    rows += [dict(arm="worm_dish3", phase="train", rep=1, seed=s) for s in learn.train_seeds("worm_dish3", 1)[:10]]
    rows += [dict(arm="fly_reward3", phase="test", rep=0, seed=1)]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert learn.drop_part_segments(out, ["fly_reward3", "worm_dish3"]) == 2
    kept = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["seed"] for r in kept if r["arm"] == "fly_reward3" and r["phase"] == "train"] == seeds[:10]
    assert sum(r["arm"] == "worm_dish3" for r in kept) == 10 and sum(r["phase"] == "test" for r in kept) == 1
    assert learn.drop_part_segments(out, ["fly_reward3", "worm_dish3"]) == 0               # nothing more to drop
    done = {(r["arm"], r["phase"], r["rep"], r["seed"]) for r in kept}
    (job,) = learn.jobs_for("train", ["fly_reward3"], Path("."), Path("x"), done, [])
    assert job["first"] == 10 and len(job["seeds"]) == 480
    # the games the job plays next are exactly the ones whose rows went: no game can be on file twice
    assert not {(job["arm"], "train", 0, s) for s in job["seeds"][job["first"]:]} & done
    matched = learn.jobs_for("matched", ["fly_dish3"], Path("."), Path("x"), set(), [])
    assert len(matched) == 160 and all(len(j["seeds"]) == 3 for j in matched)


def test_training_is_a_chain_of_saves_each_starting_from_the_one_before(tmp_path, monkeypatch):
    import json

    played = []

    def block(job):
        played.append((job["first"], tuple(job["seeds"])))
        return [dict(arm=job["arm"], phase="train", rep=0, seed=s) for s in job["seeds"]]

    monkeypatch.setattr(learn, "run_block", block)
    out = tmp_path / "rows.jsonl"
    seeds = learn.train_seeds("fly_dish3", 0)[:9]
    learn.run_chain(dict(arm="fly_dish3", phase="train", rep=0, seeds=seeds, first=3, out=str(out), root="r"))
    assert played == [(3, tuple(seeds[3:6])), (6, tuple(seeds[6:9]))]
    assert [json.loads(line)["seed"] for line in out.read_text().splitlines()] == seeds[3:]


def test_the_job_trains_then_baselines_then_scores_every_arm_and_ends():
    steps = train_job.steps(Path("out.jsonl"), Path("root"), workers=2)
    phases = [s[s.index("--phase") + 1] for s in steps]
    assert phases == ["train", "matched", "test", "relog"]
    arms = {p: set(s[s.index("--arms") + 1].split(",")) for p, s in zip(phases, steps)}
    assert arms["train"] == arms["matched"] == set(learn.PASS3)
    assert arms["test"] == set(learn.PASS3) | {"fly_frozen", "worm_frozen", "generic_frozen", "culture_frozen"}
    assert arms["relog"] == {"cl_random", "reflex"}
    relog = steps[-1]
    assert relog[relog.index("--relog-draws") + 1] == "5"
    assert all(s[s.index("--workers") + 1] == "2" and s[s.index("--out") + 1] == "out.jsonl" for s in steps)


def _pass(trained_gain=0, rising=0.0, first_draw=0):
    """A whole pass's rows. Every brain scores 200 on every seed; trained arms score `trained_gain` more,
    and beat their matched baseline by `rising` tics more with every training game."""
    from dives.fly_doom import analyse_pass3 as A

    rows = []
    for arm, spec in learn.PASS3.items():
        for rep in range(spec["replicates"]):
            for i, seed in enumerate(learn.train_seeds(arm, rep)):
                wob = (seed * 7 + rep) % 11
                rows.append(dict(arm=arm, phase="matched", rep=rep, seed=seed, episode=i, survived=200 + wob))
                rows.append(dict(arm=arm, phase="train", rep=rep, seed=seed, episode=i,
                                 survived=200 + wob + round(rising * i) + (seed % 3)))
    scored = {arm: (learn.ARMS[arm]["replicates"], trained_gain if arm in learn.PASS3 else 0)
              for arm in [*learn.PASS3, *train_job.FROZEN]}
    scored.update(cl_random=(train_job.DRAWS, -20), reflex=(1, 150))
    for arm, (reps, gain) in scored.items():
        for rep in range(reps):
            for seed in range(1, 51):
                rows.append(dict(arm=arm, phase="relog" if arm in ("cl_random", "reflex") else "test", rep=rep, seed=seed,
                                 survived=200 + gain + (seed * 13 + rep * 5) % 17 + (first_draw if arm == "cl_random" and rep == 0 else 0),
                                 left=1, stay=1, right=1,
                                 spikes_left=3, spikes_right=4))
    return A, rows


def _summary(tmp_path, A, rows):
    import json

    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return A.summarise(*A.load(path))


def test_a_pass_where_nothing_changes_is_scored_as_nothing_learned(tmp_path):
    A, rows = _pass()
    s = _summary(tmp_path, A, rows)
    assert len(s["said"]) == 8 and not any(v["learns_to_survive_longer"] for v in s["said"].values())
    assert {t["test"] for t in s["tests"]} == {"L1", "L2", "L3", "L4", "L5", "G", "F"}
    assert all(v["beats_the_random_source"] for v in s["said"].values())      # every brain is 20 above the source
    assert len(s["cl_random_draws"]) == 5 and s["arms"]["cl_random"]["replicates"] == 5


def test_learning_needs_the_rise_and_the_beat_together(tmp_path):
    A, rows = _pass(trained_gain=30, rising=0.0)
    s = _summary(tmp_path, A, rows)
    l2 = [t for t in s["tests"] if t["test"] == "L2" and t["first"] == "worm_reward3"][0]
    assert l2["verdict"] == "higher" and l2["resampling_sessions"]["sessions"] == 5
    assert not s["said"]["worm_reward3"]["learns_to_survive_longer"]          # no rise over training
    A, rows = _pass(trained_gain=0, rising=0.05)
    s = _summary(tmp_path, A, rows)
    l1 = [t for t in s["tests"] if t["test"] == "L1" and t["first"] == "worm_reward3"][0]
    assert l1["verdict"] == "rises"
    assert not any(v["learns_to_survive_longer"] for v in s["said"].values())   # a rise that beats nothing
    A, rows = _pass(trained_gain=30, rising=0.05)
    s = _summary(tmp_path, A, rows)
    assert all(v["learns_to_survive_longer"] for v in s["said"].values())
    assert not any(v["its_real_wiring_is_why"] for v in s["said"].values())   # the scrambled twins learned as well


def test_an_unfinished_pass_is_not_scored(tmp_path):
    A, rows = _pass()
    short = [r for r in rows if not (r["arm"] == "fly_dish3" and r["phase"] == "train" and r["episode"] >= 470)]
    with pytest.raises(ValueError, match="fly_dish3: 470 of 480 training games"):
        _summary(tmp_path, A, short)
    one_draw = [r for r in rows if not (r["arm"] == "cl_random" and r["rep"] == 4)]
    with pytest.raises(ValueError, match="cl_random"):
        _summary(tmp_path, A, one_draw)


def test_the_random_source_is_the_mean_of_its_five_draws_not_the_first(tmp_path):
    A, rows = _pass(first_draw=60)             # one lucky draw 60 up; the mean of five is 8 below every brain
    s = _summary(tmp_path, A, rows)
    assert all(v["beats_the_random_source"] for v in s["said"].values())
    A, rows = _pass(first_draw=-400)           # one dreadful draw must not hand every brain a win either way
    s = _summary(tmp_path, A, rows)
    l4 = [t for t in s["tests"] if t["test"] == "L4"][0]
    assert 90 < l4["mean_difference"] < 110


def test_a_pass_with_the_right_number_of_the_wrong_games_is_not_scored(tmp_path):
    A, rows = _pass()
    moved = [dict(r, seed=r["seed"] + 100) if r["arm"] == "fly_reward3" and r["phase"] == "test" else r for r in rows]
    with pytest.raises(ValueError, match="fly_reward3: scored games are not seeds 1 to 50"):
        _summary(tmp_path, A, moved)
    no_baseline = [r for r in rows if not (r["arm"] == "worm_dish3" and r["phase"] == "matched" and r["rep"] == 1)]
    with pytest.raises(ValueError, match="worm_dish3: 960 of 1920 matched baseline games"):
        _summary(tmp_path, A, no_baseline)
    other = [dict(r, seed=r["seed"] + 5000) if r["arm"] == "culture_dish3" and r["phase"] == "train" else r for r in rows]
    with pytest.raises(ValueError, match="culture_dish3: training games are not the registered"):
        _summary(tmp_path, A, other)
    twice = [dict(r, rep=0) if r["arm"] == "cl_random" and r["rep"] == 4 and r["seed"] > 25 else r for r in rows]
    with pytest.raises(ValueError):
        _summary(tmp_path, A, twice)
