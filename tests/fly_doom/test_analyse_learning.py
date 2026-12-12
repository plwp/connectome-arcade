"""Scoring the learning arms: the L1 rule, the paired tests, the checks and the replay files."""

import gzip
import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("vizdoom")

from dives.fly_doom import analyse_learning as al  # noqa: E402


def _row(arm, phase, rep, seed, survived, episode=0, **kw):
    return dict(arm=arm, phase=phase, rep=rep, seed=seed, survived=survived, episode=episode, left=10, stay=20,
                right=10, pulses=5, spikes_left=3, spikes_right=4, hits=1, goods=2, held=0, **kw)


def test_l1_is_last_third_minus_first_third_of_trained_minus_frozen_on_the_same_games():
    train, control = [], []
    for rep in (0, 1):
        for e in range(60):
            seed = 6001 + 1000 * rep + e
            base = 200 + (e * 7) % 31
            control.append(_row("worm_rstdp", "control", rep, seed, base))
            train.append(_row("worm_rstdp", "train", rep, seed, base + (0 if e < 20 else 30 if e < 40 else 60), e))
    r = al.rise(train, control)
    assert (r["first_third"], r["last_third"], r["change"]) == (0.0, 60.0, 60.0)
    assert r["n_first"] == r["n_last"] == 40 and r["verdict"] == "rises" and r["ci_low"] == 60.0
    flat = al.rise([dict(t, survived=c["survived"]) for t, c in zip(train, control)], control)
    assert flat["change"] == 0 and flat["verdict"] == "no change shown"
    assert al.rise(train, []) is None                       # no learning-off baseline, no L1


def _write(tmp_path, learning, first):
    (tmp_path / "episodes_learning.jsonl").write_text("\n".join(json.dumps(r) for r in learning) + "\n")
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in first))


def test_summarise_scores_the_mean_over_replicates_seed_by_seed_against_the_first_run(tmp_path):
    seeds = range(1, 51)
    first = [dict(arm=a, seed=s, survived=v + s, left=1, stay=2, right=1)
             for a, v in (("cl_random", 250), ("reflex", 380), ("fly", 270)) for s in seeds]
    learning = [_row("worm_frozen", "test", 0, s, 200 + s) for s in seeds]
    learning += [_row("worm_rstdp", "test", rep, s, 300 + s + 20 * rep) for rep in (0, 1) for s in seeds]
    learning += [_row("worm_lateral_rstdp", "test", rep, s, 210 + s + (s % 7)) for rep in (0, 1) for s in seeds]
    learning += [_row("fly_frozen", "test", 0, s, 270 + s + (2 if s == 9 else 0)) for s in seeds]
    learning += [_row("cl_random", "relog", 0, s, 250 + s) for s in seeds]
    _write(tmp_path, learning, first)
    per, train, control = al.load(tmp_path)
    out = al.summarise(per, train, control)
    assert out["arms"]["worm_rstdp"]["mean"] == 335.5 and out["arms"]["worm_rstdp"]["replicates"] == 2
    tests = {(t["test"], t["first"]): t for t in out["tests"]}
    assert tests[("L2", "worm_rstdp")]["mean_difference"] == 110 and tests[("L2", "worm_rstdp")]["verdict"] == "higher"
    assert tests[("L4", "worm_rstdp")]["mean_difference"] == 60 and tests[("L4", "worm_rstdp")]["second"] == "cl_random"
    assert tests[("L5", "worm_rstdp")]["verdict"] == "lower"
    assert tests[("L3", "worm_rstdp")]["verdict"] == "higher"
    assert ("L1", "worm_rstdp") not in tests                 # no training rows in this file
    assert ("L2", "culture_rstdp") not in tests              # arms that were not played are not tested
    check = out["checks"]["fly_frozen_reproduces_first_run_fly"]
    assert (check["seeds_identical"], check["of"], check["largest_difference"]) == (49, 50, 2)
    assert out["checks"]["cl_random_relog_reproduces_first_run"]["seeds_identical"] == 50


def test_load_refuses_a_duplicate_episode_and_uneven_replicates(tmp_path):
    rows = [_row("worm_rstdp", "test", 0, s, 100) for s in range(1, 51)]
    _write(tmp_path, rows + [rows[0]], [])
    with pytest.raises(ValueError):
        al.load(tmp_path)
    _write(tmp_path, rows + [_row("worm_rstdp", "test", 1, 1, 100)], [])
    per, _, _ = al.load(tmp_path)
    with pytest.raises(ValueError):
        al.scores(per, "worm_rstdp")


def test_labels_say_what_each_arm_is():
    assert al.label("worm_lateral_dish") == "Worm model, sides scrambled: trained, DishBrain"
    assert al.label("culture_frozen") == "Simulated culture: learning off"
    assert al.label("fly") == "Fly model (first run)"


def test_replay_keeps_three_seeds_of_replicate_zero(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    for rep in (0, 1):
        with gzip.open(traces / f"worm_rstdp.r{rep}.s1-10.jsonl.gz", "wt") as fh:
            for seed in range(1, 11):
                fh.write(json.dumps(dict(arm="worm_rstdp", rep=rep, seed=seed, survived=2,
                                         tics=[[0, 0.0, 0.0, 0, 0, 0, 0, 0, 100, []]] * 2)) + "\n")
    assert al.replay(traces, tmp_path / "out") == 1
    doc = json.loads((tmp_path / "out" / "worm_rstdp.json").read_text())
    assert [e["seed"] for e in doc["episodes"]] == [1, 2, 3] and {e["rep"] for e in doc["episodes"]} == {0}
    assert len(doc["fields"]) == len(doc["episodes"][0]["tics"][0]) == 10


def test_weight_changes_measures_saved_weights_against_a_fresh_brain(tmp_path):
    pytest.importorskip("numba")
    from dives.fly_doom import learn
    from dives.spiking import brains

    net = brains.build("toy").net
    w = net.w0.copy()
    w[:5] *= 2.0          # five of twenty stronger
    w[5:7] = 0.0          # two silenced
    w[7] = net.p_max[7]   # one at its ceiling
    path = learn.weights_path(tmp_path, "toy_rstdp", 0)
    path.parent.mkdir()
    np.save(f"{path}.2.npy", w)
    out = al.weight_changes(tmp_path, ["toy_rstdp"])["toy_rstdp.r0"]
    assert out["plastic"] == 20 and out["share_stronger"] == 0.3 and out["share_weaker"] == 0.1
    assert out["share_at_zero"] == 0.1 and out["share_at_ceiling"] == 0.05
    # every toy connection leaves a neuron the pulses land on
    assert out["input_connections"] == 20
    assert out["input_strength_left"] == round(float(w.sum() / net.w0.sum()), 3)
    assert al.weight_changes(tmp_path, ["worm_rstdp"]) == {}        # no saved weights, no entry


def test_extra_draws_of_the_random_source_are_kept_apart_and_pooled_seed_by_seed(tmp_path):
    seeds = range(1, 51)
    first = [dict(arm=a, seed=s, survived=v + s, left=1, stay=2, right=1)
             for a, v in (("cl_random", 260), ("reflex", 380), ("fly", 270)) for s in seeds]
    learning = [_row("cl_random", "relog", rep, s, v + s) for rep, v in ((0, 200), (1, 230), (2, 210)) for s in seeds]
    learning += [_row("worm_frozen", "test", 0, s, 240 + s) for s in seeds]
    _write(tmp_path, learning, first)
    per, train, control = al.load(tmp_path)
    out = al.summarise(per, train, control)
    assert out["checks"]["cl_random_relog_reproduces_first_run"]["mean_new"] == 225.5      # replay = draw 0 only
    ex = out["exploratory"]
    assert ex["cl_random_draws"] == {"cl_random": 285.5, "cl_random_relog": 225.5, "cl_random_draw1": 255.5,
                                     "cl_random_draw2": 235.5}
    assert ex["cl_random_all_draws_mean"] == 250.5
    rows = {r["first"]: r for r in ex["against_all_draws"]}
    assert rows["worm_frozen"]["mean_difference"] == 15 and rows["fly"]["mean_difference"] == 45
    assert "extra draw 2" in out["arms"]["cl_random_draw2"]["label"]
    # the registered L4-style comparison still uses the first run's draw alone
    assert {(t["test"], t["first"]): t for t in out["tests"]}[("F", "worm_frozen")]["mean_difference"] == -20


def test_training_gap_is_the_paired_difference_over_every_training_game(tmp_path):
    learning = []
    for e in range(60):
        learning.append(_row("worm_dish", "control", 0, 6001 + e, 200 + e % 5))
        learning.append(_row("worm_dish", "train", 0, 6001 + e, 240 + e % 5, e))
    _write(tmp_path, learning, [])
    per, train, control = al.load(tmp_path)
    gap = al.summarise(per, train, control)["training"]["worm_dish"]["gap_all_games"]
    assert gap["mean_difference"] == 40 and gap["verdict"] == "higher" and gap["n"] == 60


def test_collect_merges_phase_files_and_refuses_conflicting_copies(tmp_path):
    a = _row("worm_frozen", "test", 0, 1, 200)
    b = _row("worm_rstdp", "train", 0, 6001, 150)
    (tmp_path / "episodes_test.jsonl").write_text(json.dumps(a) + "\n")
    (tmp_path / "episodes_train.jsonl").write_text(json.dumps(b) + "\n" + json.dumps(a) + "\n")
    out = tmp_path / "all.jsonl"
    assert al.collect(tmp_path, out) == 2
    assert [json.loads(x)["phase"] for x in out.read_text().splitlines()] == ["train", "test"]
    (tmp_path / "episodes_zz.jsonl").write_text(json.dumps(dict(a, survived=201)) + "\n")
    with pytest.raises(ValueError, match="differs"):
        al.collect(tmp_path, out)


def test_relog_jobs_cover_each_draw_of_the_random_source_only():
    from pathlib import Path

    from dives.fly_doom import learn

    jobs = learn.jobs_for("relog", ["reflex", "cl_random"], Path("."), Path("x"), {("cl_random", "relog", 0, 1)},
                          list(range(1, 21)), draws=3)
    assert sorted((j["arm"], j["rep"], len(j["seeds"])) for j in jobs) == [
        ("cl_random", 0, 9), ("cl_random", 0, 10), ("cl_random", 1, 10), ("cl_random", 1, 10),
        ("cl_random", 2, 10), ("cl_random", 2, 10), ("reflex", 0, 10), ("reflex", 0, 10)]


def test_resampling_sessions_keeps_the_mean_and_uses_five_blocks():
    a = np.arange(50, dtype=float) + 30
    b = np.arange(50, dtype=float)
    r = al.paired_by_session(a, b)
    assert r == dict(mean_difference=30.0, ci_low=30.0, ci_high=30.0, verdict="higher", sessions=5)
    noisy = al.paired_by_session(np.r_[np.full(10, 100.0), np.zeros(40)], np.zeros(50))
    assert noisy["mean_difference"] == 20 and noisy["verdict"] == "no difference shown"


def test_matched_baseline_and_carry_are_reported_as_exploratory(tmp_path):
    learning = []
    for e in range(60):
        seed = 6001 + e
        learning.append(_row("worm_dish", "train", 0, seed, 250, e))
        learning.append(_row("worm_dish", "control", 0, seed, 190))
        learning.append(_row("worm_dish", "matched", 0, seed, 200, e))
        learning.append(_row("worm_dish", "carry", 0, seed, 240, e))
    _write(tmp_path, learning, [])
    per, train, control = al.load(tmp_path)
    assert len(control["worm_dish"]) == 60                      # matched and carry rows are not the registered control
    out = al.summarise(per, train, control, al.load_extra(tmp_path))
    assert out["training"]["worm_dish"]["gap_all_games"]["mean_difference"] == 60
    m = out["exploratory"]["matched_baseline"]["worm_dish"]
    assert m["gap_all_games"]["mean_difference"] == 50 and m["l1"]["verdict"] == "no change shown" and m["games"] == 60
    c = out["exploratory"]["carry"]["worm_dish"]
    assert c["against_never_trained_same_feedback"]["mean_difference"] == 40
    assert c["learning_on_against_carry"]["mean_difference"] == 10


def test_movement_counts_commanded_steps_that_went_nowhere(tmp_path):
    tic = lambda a, y: [a, 0.0, 0.0, 0, 0, 0, 0, y, 100, []]                          # noqa: E731
    game = dict(arm="worm_frozen", rep=0, seed=1, survived=5,
                tics=[tic(1, 0), tic(1, 8), tic(1, 8), tic(0, 8), tic(-1, 8), tic(0, 0)])
    extra = dict(game, arm="cl_random", rep=2)
    with gzip.open(tmp_path / "worm_frozen.r0.s1-10.jsonl.gz", "wt") as fh:
        fh.write(json.dumps(game) + "\n" + json.dumps(extra) + "\n")
    out = al.movement(tmp_path)
    assert out == {"worm_frozen": dict(tics=5, share_step_commanded=0.8, share_of_steps_rounded_position_unchanged=0.5)}


def test_matched_and_carry_jobs_follow_trainings_ten_game_sessions():
    from pathlib import Path

    from dives.fly_doom import learn

    done = {("fly_dish", "matched", 0, s) for s in range(6001, 6011)}
    jobs = learn.jobs_for("matched", ["fly_dish"], Path("."), Path("x"), done, [])
    assert [(j["first"], j["seeds"][0], len(j["seeds"])) for j in jobs] == [(10, 6011, 10), (20, 6021, 10)]
    assert len(learn.jobs_for("carry", ["worm_dish"], Path("."), Path("x"), set(), [])) == 12
