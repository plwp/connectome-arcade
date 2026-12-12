"""The exploration harness: a brain stepped directly against the registered game."""

import json

import numpy as np
import pytest

from dives.pong import explore as E
from dives.pong import explore_rounds as R

pytest.importorskip("numba")
try:
    NAMES = E.worm_names()
except Exception:                     # the worm's wiring table lives in the archive, outside git
    pytest.skip("the worm wiring table is not on this machine", allow_module_level=True)


def test_a_class_name_stands_for_both_its_cells():
    assert E.expand(("ASH", "DA1"), NAMES) == ["ASHL", "ASHR", "DA1"]
    assert E.expand(("IL1D",), NAMES) == ["IL1DL", "IL1DR"]
    assert E.expand(("ASHL", "SMDDR"), NAMES) == ["ASHL", "SMDDR"]          # a cell's own name is itself
    with pytest.raises(ValueError):
        E.expand(("NOPE",), NAMES)


def test_a_variant_is_wired_as_it_says_and_bad_ones_are_refused():
    c = E.CONDITIONS["stim"]
    w = E.wire(E.Variant("registered"), 1, True, c)
    assert len(w.sites) == 8 and [NAMES[i] for i in w.sites[0]] == ["ADFL", "ADFR"]
    assert [NAMES[i] for i in w.up] == ["SMDDL", "SMDDR", "RMDDL", "RMDDR"] and w.net.plasticity.mode == "stdp"
    assert [NAMES[i] for i in w.down] == ["SMDVL", "SMDVR", "RMDVL", "RMDVR"]
    assert [[NAMES[i] for i in pool] for pool in w.sites][5:] == [["ASHL", "ASHR"], ["ASIL", "ASIR"], ["ASJL", "ASJR"]]
    assert E.wire(E.Variant("registered"), 1, False, c).net.plasticity.mode == "off"
    assert E.wire(E.Variant("x", rule_changes=(("rate", 0.01),)), 1, True, c).net.plasticity.rate == 0.01
    assert E.wire(E.Variant("x"), 1, True, E.CONDITIONS["reward"]).net.plasticity.mode == "rstdp"
    body = E.wire(E.Variant("b", up=R.BODY_UP, down=R.BODY_DOWN), 1, True, c)
    assert len(body.up) == 16 and len(body.down) == 23
    with pytest.raises(ValueError):
        E.wire(E.Variant("x", sites=(("ASH",),) * 7), 1, True, c)
    with pytest.raises(ValueError):
        E.wire(E.Variant("x", up=("SMDD",), down=("SMDDL",)), 1, True, c)


def test_a_session_is_the_same_twice_and_the_learning_off_twin_keeps_its_connections():
    v = E.Variant("registered")
    a, b = E.play(v, "stim", 9400, tics=3000), E.play(v, "stim", 9400, tics=3000)
    assert a == b and a["rules"] == 2 and a["condition"] == "stim" and a["connections_moved"] > 0
    off = E.play(v, "stim", 9400, tics=3000, learning=False)
    assert off["condition"] == "frozen" and off["played_as"] == "stim" and off["connections_moved"] == 0.0
    assert off["pulses"] > 0 and off["spikes_up"] + off["spikes_down"] > 0
    # the twin is played under the condition it is the twin of
    for name in ("silent", "swap"):
        twin = E.play(v, name, 9400, tics=3000, learning=False)
        assert twin["played_as"] == name and twin["pulses"] != off["pulses"]
    assert E.play(v, "silent", 9400, tics=3000, learning=False)["pulses"] < E.play(v, "swap", 9400, tics=3000, learning=False)["pulses"] < off["pulses"]


class _Counting:
    """A network that fires nothing and writes down which neurons were kicked on which tick."""
    n = 10
    w0 = np.array([])

    def __init__(self):
        self.plasticity = type("P", (), {"mode": "off"})()
        self.tick, self.kicks = 0, []

    def kick(self, pool):
        self.kicks.append((self.tick, tuple(int(i) for i in pool)))

    def run(self, steps):
        self.tick += 1
        return steps, np.array([], dtype=int), np.array([], dtype=int)

    def plastic_weights(self):
        return self.w0


def _counted(monkeypatch, condition, seed=9400, tics=4000, learning=False):
    net = _Counting()
    monkeypatch.setattr(E, "wire", lambda *a: E.Wired(net, [np.array([i]) for i in range(8)], np.array([8]), np.array([9])))
    row = E.play(E.Variant("count"), condition, seed, tics=tics, learning=learning)
    return row, net.kicks


def _game_alone(condition, seed=9400, tics=4000):
    """What the game asks for, tick by tick, from a paddle no neuron moves."""
    from dives.pong.session import Play
    p, asked = Play(E.condition_of(condition), seed, 1.0, rules=2), []
    for t in range(tics):
        asked += [(t, kind, site, pulses) for kind, site, pulses, _ in p.tic(0, 0)]
    return p.row(), asked


def test_each_pulse_goes_to_its_own_sites_neurons_one_tick_after_the_game_asks(monkeypatch):
    row, kicks = _counted(monkeypatch, "silent")
    game, asked = _game_alone("silent")
    assert row["rallies"] == game["rallies"] and row["pulses"] == game["pulses"] == len(kicks) > 100
    assert kicks == [(t + 1, (site,)) for t, kind, site, _ in asked if t + 1 < 4000]
    assert len({site for _, (site,) in kicks}) > 2          # the ball visited several sites, each told apart


def test_the_ball_reaches_the_neurons_of_its_site_and_a_burst_fires_the_motor_neurons_more():
    quiet = E.play(E.Variant("registered"), "rest", 9400, tics=2000, learning=False)
    assert quiet["pulses"] == 0 and quiet["spikes_up"] == 0
    sites = R.sided(R.SENSE_DOWN, R.SENSE_UP)
    one = E.play(E.Variant("dv", sites=sites), "silent", 9400, tics=6000, learning=False)
    three = E.play(E.Variant("dv3", sites=sites, pulses=3), "silent", 9400, tics=6000, learning=False)
    assert three["spikes_up"] + three["spikes_down"] > 5 * (one["spikes_up"] + one["spikes_down"]) > 0
    assert three["travel"] > one["travel"] > 0


def test_premotor_picks_are_one_sided_and_outside_the_motor_pools():
    down, up = R.premotor(R.HEAD_UP, R.HEAD_DOWN)
    assert len(down) == len(up) == 3 and not set(down) & set(up)
    assert not (set(down) | set(up)) & set(R.HEAD_UP + R.HEAD_DOWN)
    from dives.spiking import wormdata
    w = wormdata.load()
    index = {n: i for i, n in enumerate(w.names)}
    onto = lambda name, pool: sum(c for a, b, c in zip(w.pre, w.post, w.signed_count) if a == index[name] and w.names[b] in pool)
    assert all(onto(n, R.HEAD_UP) > onto(n, R.HEAD_DOWN) for n in up)           # the wiring table decides, not the order of names
    assert all(onto(n, R.HEAD_DOWN) > onto(n, R.HEAD_UP) for n in down)
    assert onto(up[0], R.HEAD_UP) - onto(up[0], R.HEAD_DOWN) >= onto(up[2], R.HEAD_UP) - onto(up[2], R.HEAD_DOWN)
    sites = R.sided(down, up)
    assert len(sites) == 8 and sites[0] == sites[2] == down and sites[5] == sites[7] == up and sites[3] == sites[4] == R.QUIET
    names = [v.name for v in R.round1()]
    assert len(set(names)) == len(names) == 9 and names[0] == "registered"


def test_exploration_keeps_to_its_own_seeds_and_resumes(tmp_path, monkeypatch):
    out = tmp_path / "rows.jsonl"
    for seeds in ([201], [9000], [1]):
        with pytest.raises(ValueError):
            E.screen([E.Variant("registered")], ["stim"], seeds, out)
    with pytest.raises(ValueError):
        E.screen([E.Variant("a"), E.Variant("a")], ["stim"], [9400], out)
    played, shares = [], set()

    class Pool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def imap_unordered(self, fn, jobs, chunksize):
            for v, condition, seed, share, learning in jobs:
                played.append((v.name, condition, seed, learning))
                shares.add(share)
                yield dict(variant=v.name, condition=condition if learning else "frozen", seed=seed, spec=E.spec_of(v))

    monkeypatch.setattr(E, "get_context", lambda kind: type("C", (), {"Pool": Pool}))
    monkeypatch.setattr(E, "hearing_share", lambda v: 0.5)
    E.screen([E.Variant("a")], ["stim", "silent"], [9400, 9401], out)
    assert sorted(played) == sorted([("a", "stim", s, False) for s in (9400, 9401)] + [("a", c, s, True) for c in ("stim", "silent") for s in (9400, 9401)])
    played.clear()
    E.screen([E.Variant("a")], ["stim", "silent"], [9400, 9401, 9402], out)
    assert sorted(played) == [("a", "silent", 9402, True), ("a", "stim", 9402, False), ("a", "stim", 9402, True)]
    assert len(out.read_text().splitlines()) == 9 and shares == {0.5}       # every session hears the calibrated share
    # a file is not resumed under a changed definition with the same name, nor one that recorded none
    played.clear()
    for changed in (E.Variant("a", pulses=5), E.Variant("a", listen=0.25), E.Variant("a", rule_changes=(("rate", 0.01),)),
                    E.Variant("a", sites=(("ASH",),) * 8)):
        with pytest.raises(ValueError, match="another definition"):
            E.screen([changed], ["stim", "silent"], [9400, 9401, 9402, 9403], out)
    E.screen([E.Variant("a", note="a note is not part of the definition")], ["stim", "silent"], [9400, 9401, 9402], out)
    old = tmp_path / "old.jsonl"
    old.write_text(json.dumps(dict(variant="a", condition="stim", seed=9400)) + "\n")
    with pytest.raises(ValueError, match="another definition"):
        E.screen([E.Variant("a")], ["stim"], [9400, 9401], old)
    assert not played


def test_a_worker_plays_the_session_it_was_given(monkeypatch):
    seen = []
    monkeypatch.setattr(E, "play", lambda v, condition, seed, listen, learning: seen.append((v.name, condition, seed, listen, learning)) or {})
    E._job((E.Variant("a"), "silent", 9401, 0.3, False))
    assert seen == [("a", "silent", 9401, 0.3, False)]


def _row(variant, condition, seed, hits, misses, late_hits=0):
    rallies = [[1000 * (i + 1), 0] for i in range(misses)]
    hit_tics = [500 + 1000 * i for i in range(hits)] + [100_000 + i for i in range(late_hits)]
    return dict(variant=variant, condition=condition, seed=seed, rallies=rallies, hit_tics=hit_tics, hits=hits + late_hits,
                misses=misses, tics=120_000, spikes_up=1200, spikes_down=600, travel=50.0, listen=1.0, connections_moved=0.1)


def test_the_table_sets_each_learning_session_beside_its_own_twin():
    rows = []
    for s in range(9400, 9410):
        rows += [_row("a", "frozen", s, 40, 60), _row("a", "stim", s, 40, 60, late_hits=10 + s % 3)]
    (line,) = E.table(rows)
    assert line["seeds"] == 10 and line["frozen_returned"] == 0.4 and line["side_balance"] == 0.67 and line["spikes_a_tick"] == 0.008
    x = line["conditions"]["stim"]
    assert x["returned_against_frozen"]["verdict"] == "higher" and x["late_returned_against_frozen"]["verdict"] == "higher"
    assert x["returned"] > 0.4 and "a: hears 1.0" in E.show([line])
    # paired seed by seed: twins that differ between seeds, each learner exactly ten points above its own
    paired = []
    for k, seed in enumerate(range(9400, 9410)):
        paired += [_row("p", "frozen", seed, 20 + 5 * k, 80 - 5 * k), _row("p", "stim", seed, 30 + 5 * k, 70 - 5 * k)]
    d = E.table(paired)[0]["conditions"]["stim"]["returned_against_frozen"]
    assert d["mean"] == d["ci_low"] == d["ci_high"] == pytest.approx(0.1)
    varied = []
    for k, seed in enumerate(range(9400, 9410)):
        twin = _row("v", "frozen", seed, 40, 60, late_hits=3 * k)
        varied += [twin, dict(twin, condition="stim")]
    x = E.table(varied)[0]["conditions"]["stim"]
    for key in ("gain_against_frozen", "hit_rate_gain_against_frozen", "late_returned_against_frozen"):
        assert x[key]["mean"] == x[key]["ci_low"] == x[key]["ci_high"] == 0.0, key
    same = E.table([r for r in rows if r["condition"] == "frozen"] + [dict(r, condition="stim") for r in rows if r["condition"] == "frozen"])
    assert same[0]["conditions"]["stim"]["returned_against_frozen"]["verdict"] == "no difference shown"


def test_the_culture_can_be_laid_out_by_position_and_bad_electrodes_are_refused():
    c = E.CONDITIONS["stim"]
    reg = E.wire(E.Variant("c", brain="culture"), 3, False, c)
    near = E.wire(E.Variant("n", brain="culture", sites=R.NEAR_SITES, up=R.NEAR_UP, down=R.NEAR_DOWN), 3, False, c)
    assert len(near.sites) == 8 and len(near.up) > 100 and len(near.down) > 100 and not set(near.up) & set(near.down)
    assert not np.array_equal(reg.up, near.up)
    assert not any(np.array_equal(a, b) for a, b in zip(reg.sites, near.sites))       # the sites asked for, not the registered
    one = E.wire(E.Variant("o", brain="culture", sites=(("31",),) + (("24",),) * 7), 3, False, c)
    assert np.array_equal(one.sites[0], near.sites[7]) and np.array_equal(one.sites[1], near.sites[0])
    assert R.NEAR_SITES[0] == ("24",) and R.NEAR_SITES[7] == ("31",) and R.NEAR_DOWN[:4] == ("32", "33", "34", "35") and R.NEAR_UP[-1] == "47"
    with pytest.raises(ValueError):
        E.wire(E.Variant("x", brain="culture", up=("0",), down=("33",)), 3, False, c)       # electrode 0 is not usable
    with pytest.raises(ValueError):
        E.wire(E.Variant("x", brain="culture", up=("32",), down=("32",)), 3, False, c)
    fast = E.wire(E.Variant("f", brain="culture", rule_changes=(("rate", 0.001),)), 3, True, c)
    assert fast.net.plasticity.rate == 0.001 and fast.net.plasticity.exact_scaling
    assert [v.name for v in R.round3()][:2] == ["culture_registered", "culture_near"]


def test_each_condition_can_have_its_own_learning_off_twin(tmp_path, monkeypatch):
    played = []

    class Pool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def imap_unordered(self, fn, jobs, chunksize):
            for v, condition, seed, share, learning in jobs:
                played.append((condition, learning))
                yield dict(variant=v.name, condition=condition if learning else "frozen", played_as=condition, seed=seed, spec=E.spec_of(v))

    monkeypatch.setattr(E, "get_context", lambda kind: type("C", (), {"Pool": Pool}))
    monkeypatch.setattr(E, "hearing_share", lambda v: 1.0)
    out = tmp_path / "r.jsonl"
    E.screen([E.Variant("a")], ["stim", "silent", "hit_only"], [9400], out, twins="each")
    assert sorted(played) == sorted([(c, l) for c in ("stim", "silent", "hit_only") for l in (False, True)])
    played.clear()
    E.screen([E.Variant("a")], ["stim", "silent", "hit_only"], [9400], out, twins="each")
    assert not played
    assert E.condition_of("hit_only").on_hit == "predictable" and E.condition_of("hit_only").on_miss == ""
    assert E.condition_of("miss_only").on_miss == "unpredictable" and E.condition_of("stim") is E.CONDITIONS["stim"]
    # the table sets a condition beside its own twin where there is one
    rows = []
    for s in range(9400, 9410):
        rows += [dict(_row("a", "frozen", s, 40, 60), played_as="stim"), dict(_row("a", "frozen", s, 60, 40), played_as="silent"),
                 dict(_row("a", "stim", s, 50, 50), played_as="stim"), dict(_row("a", "silent", s, 60, 40), played_as="silent")]
    (line,) = E.table(rows)
    assert line["frozen_returned"] == 0.4
    assert line["conditions"]["stim"]["returned_against_frozen"]["mean"] == pytest.approx(0.1)
    assert line["conditions"]["silent"]["twin"] == "its own" and line["conditions"]["silent"]["returned_against_frozen"]["mean"] == pytest.approx(0.0)
    assert line["conditions"]["silent"]["twin_returned"] == 0.6


def test_yoked_stimulation_comes_on_its_own_clock_and_the_game_answers_nothing(monkeypatch):
    """Counted pulse by pulse on a network that fires nothing, so the game is the same under every condition."""
    silent, quiet = _counted(monkeypatch, "silent", tics=12_000)
    yoked, kicks = _counted(monkeypatch, "yoked", tics=12_000)
    game, asked = _game_alone("yoked", tics=12_000)
    assert {kind for _, kind, _, _ in asked} == {"site"}                         # the game sends the ball's place and nothing else
    assert yoked["rallies"] == silent["rallies"] and yoked["pulses"] == silent["pulses"] == game["pulses"]
    assert silent["extra_pulses"] == 0 and yoked["extra_pulses"] > 300
    per_tick = lambda ks: np.bincount([t for t, _ in ks], minlength=12_001)
    added = per_tick(kicks) - per_tick(quiet)                                    # what the clock added, tick by tick
    assert added.min() >= 0 and added.sum() > 0
    # every pulse the row counts was delivered: a burst kicks all eight sites at once, a random pulse one site
    sites_kicked = sum(len(pool) for _, pool in kicks) - sum(len(pool) for _, pool in quiet)
    assert sites_kicked == yoked["extra_pulses"]
    # the clock is the seed's own: the same extra pulses on the same ticks in a different game (no reset after a miss)
    nofb, kicks_nofb = _counted(monkeypatch, "yoked_nofb", tics=12_000)
    _, plain_nofb = _counted(monkeypatch, "nofb", tics=12_000)
    assert nofb["rallies"] != yoked["rallies"] and nofb["extra_pulses"] == yoked["extra_pulses"]
    assert np.array_equal(per_tick(kicks_nofb) - per_tick(plain_nofb), added)
    # ... and not the game's: nothing lines up with hits or misses
    ends = [t for t, _ in yoked["rallies"]]
    after_miss = sum(int(added[t:t + 400].sum()) for t in ends) / (400 * len(ends))
    assert after_miss < 3 * added.mean() + 0.05
    assert E.condition_of("yoked") == E.Condition() and E.condition_of("yoked_nofb") == E.Condition(reset=False)
    # a learner and its twin are stimulated alike, pulse for pulse
    learner, learner_kicks = _counted(monkeypatch, "yoked", tics=12_000, learning=True)
    assert learner_kicks == kicks and learner["extra_pulses"] == yoked["extra_pulses"] and learner["condition"] == "yoked"
    # each session has a clock of its own
    other, other_kicks = _counted(monkeypatch, "yoked", seed=9401, tics=12_000)
    _, other_quiet = _counted(monkeypatch, "silent", seed=9401, tics=12_000)
    assert not np.array_equal(per_tick(other_kicks) - per_tick(other_quiet), added)


def test_yoked_stimulation_moves_the_real_worms_connections_and_silence_does_not():
    v = E.Variant("dv", sites=R.sided(R.SENSE_DOWN, R.SENSE_UP))
    yoked = E.play(v, "yoked", 9400, tics=20_000, learning=False)
    silent = E.play(v, "silent", 9400, tics=20_000, learning=False)
    assert yoked["spikes_up"] + yoked["spikes_down"] > 3 * (silent["spikes_up"] + silent["spikes_down"])
    assert yoked == E.play(v, "yoked", 9400, tics=20_000, learning=False)
    assert E.play(v, "yoked", 9400, tics=20_000)["connections_moved"] > 10 * E.play(v, "silent", 9400, tics=20_000)["connections_moved"]


_SPECS = {v.name: E.spec_of(v) for v in R.confirm()}


def _confirming(right, crossed):
    """Made-up rows: `right`/`crossed` map (condition, learning) to (hits, misses)."""
    rows = []
    for name, spec in (("dv_fast", right), ("dv_crossed_fast", crossed)):
        for (cond, learning), (hits, misses) in spec.items():
            for seed in range(9700, 9720):
                r = _row(name, cond if learning else "frozen", seed, hits + seed % 3, misses)
                r.update(played_as=cond, spec=_SPECS[name], rules=2)
                rows.append(r)
    return rows


_AS_EXPLORED = {("stim", False): (63, 37), ("stim", True): (90, 10), ("yoked", False): (72, 28), ("yoked", True): (92, 8),
                ("yoked_nofb", False): (66, 34), ("yoked_nofb", True): (89, 11),
                ("silent", False): (71, 29), ("silent", True): (70, 30)}
_CROSSED = {("stim", False): (32, 68), ("stim", True): (33, 67), ("yoked", False): (40, 60), ("yoked", True): (41, 59),
            ("yoked_nofb", False): (40, 60), ("yoked_nofb", True): (41, 59),
            ("silent", False): (41, 59), ("silent", True): (42, 58)}


def test_the_confirming_run_is_judged_on_the_six_predictions_written_beforehand():
    verdict = E.confirm(_confirming(_AS_EXPLORED, _CROSSED))
    assert verdict["confirmed"] and all(c["held"] for c in verdict["checks"].values())
    assert list(verdict["checks"]) == ["stim_improves", "yoked_improves", "unmarked_improves", "silence_does_not", "yoked_as_good_as_stim", "crossed_not_mended"]
    # learning that needs the game: yoked stimulation does nothing
    needs_game = dict(_AS_EXPLORED) | {("yoked", True): (72, 28)}
    v = E.confirm(_confirming(needs_game, _CROSSED))
    assert not v["confirmed"] and not v["checks"]["yoked_improves"]["held"] and not v["checks"]["yoked_as_good_as_stim"]["held"]
    v = E.confirm(_confirming(dict(_AS_EXPLORED) | {("yoked_nofb", True): (66, 34)}, _CROSSED))
    assert not v["confirmed"] and not v["checks"]["unmarked_improves"]["held"] and v["checks"]["yoked_improves"]["held"]
    # each prediction decides on its own: break one at a time
    v = E.confirm(_confirming(dict(_AS_EXPLORED) | {("stim", True): (63, 37)}, _CROSSED))
    assert [k for k, c in v["checks"].items() if not c["held"]] == ["stim_improves"] and not v["confirmed"]
    v = E.confirm(_confirming(dict(_AS_EXPLORED) | {("silent", True): (55, 45)}, _CROSSED))          # silence that harms
    assert [k for k, c in v["checks"].items() if not c["held"]] == ["silence_does_not"] and not v["confirmed"]
    v = E.confirm(_confirming(dict(_AS_EXPLORED) | {("yoked", True): (80, 20)}, _CROSSED))           # yoked helps, but less
    assert [k for k, c in v["checks"].items() if not c["held"]] == ["yoked_as_good_as_stim"] and not v["confirmed"]
    # crossed: above half without a gain fails; a gain of ten points while under half fails
    v = E.confirm(_confirming(_AS_EXPLORED, dict(_CROSSED) | {("stim", False): (55, 45), ("stim", True): (56, 44)}))
    assert [k for k, c in v["checks"].items() if not c["held"]] == ["crossed_not_mended"] and not v["confirmed"]
    v = E.confirm(_confirming(_AS_EXPLORED, dict(_CROSSED) | {("stim", False): (20, 80), ("stim", True): (40, 60)}))
    assert [k for k, c in v["checks"].items() if not c["held"]] == ["crossed_not_mended"] and not v["confirmed"]
    def remade(counts, variant="dv_fast"):
        """`counts` maps (condition, learning) to the (hits, misses) every seed's session gets."""
        rows = _confirming(_AS_EXPLORED, _CROSSED)
        for r in rows:
            key = (r["played_as"], r["condition"] != "frozen")
            if r["variant"] == variant and key in counts:
                h, m = counts[key](r["seed"]) if callable(counts[key]) else counts[key]
                r.update(hits=h, misses=m)
        return E.confirm(rows)["checks"]

    # intervals with two different ends, astride each cutoff: the right end decides
    odd = lambda a, b: (lambda seed: (b, 100 - b) if seed % 2 else (a, 100 - a))
    for cond, check in (("stim", "stim_improves"), ("yoked", "yoked_improves"), ("yoked_nofb", "unmarked_improves")):
        c = remade({(cond, False): (50, 50), (cond, True): odd(60, 40)})[check]            # gains of +0.10 and -0.10
        assert not c["held"] and c["learning_against_twin"]["ci_low"] < 0 < c["learning_against_twin"]["ci_high"], cond
    c = remade({("silent", False): (50, 50), ("silent", True): odd(50, 59)})["silence_does_not"]       # 0 and +0.09
    assert not c["held"] and 0 < c["learning_against_twin"]["ci_low"] < 0.05 < c["learning_against_twin"]["ci_high"]
    c = remade({("silent", False): (50, 50), ("silent", True): odd(50, 41)})["silence_does_not"]       # 0 and -0.09
    assert not c["held"] and c["learning_against_twin"]["ci_low"] < -0.05 < c["learning_against_twin"]["ci_high"] < 0
    c = remade({("stim", True): (90, 10), ("yoked", True): odd(92, 80)})["yoked_as_good_as_stim"]      # +0.02 and -0.10
    assert not c["held"] and c["yoked_minus_stim_with_learning"]["ci_low"] < -0.05 < c["yoked_minus_stim_with_learning"]["ci_high"]
    c = remade({("stim", False): (20, 80), ("stim", True): odd(20, 38)}, "dv_crossed_fast")["crossed_not_mended"]   # 0 and +0.18
    assert not c["held"] and c["returned_with_learning"] < 0.5 and c["learning_against_twin"]["ci_low"] < 0.10 < c["learning_against_twin"]["ci_high"]

    # the lower ends too. A gain of 0.000025 in every pair is above zero, though it prints as 0.0
    for cond, check in (("stim", "stim_improves"), ("yoked", "yoked_improves"), ("yoked_nofb", "unmarked_improves")):
        c = remade({(cond, False): (99, 100), (cond, True): (100, 101)})[check]
        assert c["held"] and c["learning_against_twin"]["ci_low"] == 0.0, cond
    # silence 0.04997 below its twin, and yoked 0.04997 below the paper's feedback: inside five points, printed as -0.05
    c = remade({("silent", False): (50000, 50000), ("silent", True): (45003, 54997)})["silence_does_not"]
    assert c["held"] and c["learning_against_twin"]["ci_low"] == -0.05
    c = remade({("stim", True): (90000, 10000), ("yoked", True): (85003, 14997)})["yoked_as_good_as_stim"]
    assert c["held"] and c["yoked_minus_stim_with_learning"]["ci_low"] == -0.05
    c = remade({("silent", False): (50000, 50000), ("silent", True): (54997, 45003)})["silence_does_not"]
    assert c["held"] and c["learning_against_twin"]["ci_high"] == 0.05
    close = _confirming(_AS_EXPLORED, _CROSSED)             # a gain of 0.09997: under ten points, though it prints as 0.1
    for r in close:
        if r["variant"] == "dv_crossed_fast" and r["played_as"] == "stim":
            h, m = (13, 38) if r["condition"] == "stim" else (11, 60)
            r.update(hits=h, misses=m)
    c = E.confirm(close)["checks"]["crossed_not_mended"]
    assert c["held"] and c["learning_against_twin"]["ci_high"] == 0.1 and "high" not in c["learning_against_twin"]
    # decided on the numbers as they are, not as they are printed
    edge = _confirming(_AS_EXPLORED, _CROSSED)
    for r in edge:
        if r["variant"] == "dv_crossed_fast" and r["played_as"] == "stim":
            h = {9700: 59, 9701: 61}.get(r["seed"], 60)
            r.update(hits=h, misses=60)
    assert E.confirm(edge)["checks"]["crossed_not_mended"]["held"]
    # learning that mends crossed wiring
    v = E.confirm(_confirming(_AS_EXPLORED, dict(_CROSSED) | {("stim", True): (70, 30)}))
    assert not v["confirmed"] and not v["checks"]["crossed_not_mended"]["held"]
    # silence that teaches
    v = E.confirm(_confirming(dict(_AS_EXPLORED) | {("silent", True): (85, 15)}, _CROSSED))
    assert not v["confirmed"] and not v["checks"]["silence_does_not"]["held"]


def test_the_confirming_run_wants_exactly_its_sessions():
    rows = _confirming(_AS_EXPLORED, _CROSSED)
    with pytest.raises(ValueError):
        E.confirm(rows[:-1])
    with pytest.raises(ValueError):
        E.confirm(rows + [dict(_row("dv_fast", "stim", 9400, 50, 50), spec=_SPECS["dv_fast"], rules=2)])
    with pytest.raises(ValueError, match="320 sessions"):
        E.confirm(rows + rows[:1])                                    # the same session twice
    for field, value in (("spec", E.spec_of(E.Variant("dv_fast"))), ("tics", 3000), ("rules", 1)):
        with pytest.raises(ValueError, match="not a registered session"):
            E.confirm(rows[:5] + [dict(rows[5], **{field: value})] + rows[6:])
    for at in (5, len(rows) - 5):                                      # one session of either wiring
        with pytest.raises(ValueError, match="hear a share"):
            E.confirm(rows[:at] + [dict(rows[at], listen=0.5)] + rows[at + 1:])
    for share in (0.0, None, 2.0):                                     # or all of them alike
        with pytest.raises(ValueError, match="hear a share"):
            E.confirm([dict(r, listen=share) for r in rows])
    assert E.confirm(rows)["confirmed"]


def test_the_confirming_runs_variants_are_the_explored_ones_unchanged():
    by = {v.name: v for v in R.round4()}
    for v in R.confirm():
        assert v == by[v.name].__class__(**{**by[v.name].__dict__, "note": v.note})
    assert [v.name for v in R.confirm()] == list(E.CONFIRM_VARIANTS)


def test_the_stored_confirming_run_gives_the_stored_verdict():
    from pathlib import Path
    data = Path(__file__).resolve().parents[2] / "dives" / "2026-dishbrain-pong" / "findings" / "data"
    rows = [json.loads(line) for line in (data / "confirm_a2.jsonl").read_text().splitlines()]
    verdict = E.confirm(rows)
    assert verdict == json.loads((data / "confirm_a2_verdict.json").read_text()) and verdict["confirmed"]
    specs = {v.name: E.spec_of(v) for v in R.confirm()}
    assert all(r["spec"] == specs[r["variant"]] and r["tics"] == 120_000 and r["rules"] == 2 for r in rows)


def test_recording_a_session_for_the_viewer_changes_nothing_and_holds_every_spike(monkeypatch):
    v = E.Variant("dv", sites=R.sided(R.SENSE_DOWN, R.SENSE_UP), rule_changes=(("rate", 0.0003),))
    record, fired = {}, []
    wire = E.wire

    def listening(*a):                   # the network's own account of who fired, taken where the network is stepped
        w = wire(*a)
        run = w.net.run
        w.net.run = lambda steps: (lambda out: (fired.append(np.array(out[1])), out)[1])(run(steps))
        return w

    monkeypatch.setattr(E, "wire", listening)
    row = E.play(v, "stim", 9400, tics=6000, record=record)
    monkeypatch.setattr(E, "wire", wire)
    assert row == E.play(v, "stim", 9400, tics=6000)
    trace, spikes = record["trace"], record["spikes"]
    assert len(fired) == 6000 and all(np.array_equal(a, b) for a, b in zip(spikes, fired))
    assert sum(len(s) for s in spikes) > 10 * int(trace[:, 3:5].sum())               # far more than the paddle's neurons
    assert [[int(i) for i in pool] for pool in record["roles"]["sites"]] == [[int(i) for i in pool] for pool in wire(v, 9400, True, E.CONDITIONS["stim"]).sites]
    assert trace.shape == (6000, 7) and len(spikes) == 6000
    assert (np.flatnonzero(trace[:, 6] == 1) + 1).tolist() == row["hit_tics"] and int((trace[:, 6] == 2).sum()) == row["misses"] > 0
    up, down = record["roles"]["up"], record["roles"]["down"]
    assert [int(np.isin(s, up).sum()) for s in spikes] == trace[:, 3].tolist()        # the paddle's own counts, tick by tick
    assert [int(np.isin(s, down).sum()) for s in spikes] == trace[:, 4].tolist()
    ball = int((trace[:, 5] >= 0).sum())
    assert ball + int(np.unpackbits(record["random"]).sum()) + 80 * row["hits"] == row["pulses"]
    since = np.full(6000, 10**6)
    last = -10**6
    for i, e in enumerate(trace[:, 6]):
        last = i if e == 2 else last
        since[i] = i - last
    assert record["random"].any() and not record["random"][since >= 400].any()
    # the random pulses on the sites the game drew, tick by tick: its own stream, made again from the events
    from dives.pong.session import UNPREDICTABLE_HZ, UNPREDICTABLE_TICS
    rng, left, again = np.random.default_rng([9400, 5]), 0, np.zeros(6000, np.uint8)
    for i, e in enumerate(trace[:, 6]):
        left = UNPREDICTABLE_TICS if e == 2 else left
        if left:
            left -= 1
            again[i] = sum(1 << k for k in range(8) if rng.random() < UNPREDICTABLE_HZ / 100)
    assert np.array_equal(record["random"], again)


def test_a_scrambled_session_sends_each_ball_pulse_to_a_site_drawn_by_a_die(monkeypatch):
    v = E.Variant("registered")          # eight sites, no two alike, so a pulse sent to the wrong one shows
    kicked, wire = [], E.wire

    def listening(*a):                   # every pool the network is kicked on, and the tick it happens in
        w = wire(*a)
        kick, run = w.net.kick, w.net.run
        w.net.kick = lambda pool: (kicked[-1].append([int(i) for i in pool]), kick(pool))[1]
        w.net.run = lambda steps: (lambda out: (kicked.append([]), out)[1])(run(steps))
        return w

    with pytest.raises(ValueError):
        E.play(v, "stim", 9400, tics=10, learning=False, scramble=True)
    plain, record = {"delivered": "left from another session"}, {}
    E.play(v, "stim", 9400, tics=3000, learning=False, record=plain)
    assert "delivered" not in plain
    kicked.append([])
    monkeypatch.setattr(E, "wire", listening)
    E.play(v, "stim", 9400, tics=3000, learning=False, record=record, scramble=True)
    asked, delivered = record["trace"][:, 5], record["delivered"]
    assert delivered.shape == (3000,) and ((delivered >= 0) == (asked >= 0)).all() and (asked >= 0).sum() > 100
    dice = np.random.default_rng([9400, 29])
    assert delivered[asked >= 0].tolist() == [int(dice.integers(8)) for _ in range(int((asked >= 0).sum()))]
    assert (delivered != asked).mean() > 0.5 * (asked >= 0).mean()                       # so mostly not where the game asked
    sites = [[int(i) for i in pool] for pool in record["roles"]["sites"]]
    assert len({tuple(pool) for pool in sites}) == 8 and len(set(delivered[asked >= 0].tolist())) == 8
    for t in np.flatnonzero(asked >= 0)[:-1]:                                            # kicked at the start of the next tick, there and nowhere else
        if not record["random"][t]:
            assert kicked[t + 1] == [sites[delivered[t]]]


def test_a_probe_session_is_learning_off_scrambled_and_carries_its_variant_s_definition(monkeypatch):
    from dives.pong import path_probe
    v = E.Variant("dv_probe", sites=R.sided(R.SENSE_DOWN, R.SENSE_UP))
    monkeypatch.setattr(R, "ROUNDS", {"a": lambda: [v]})
    seen, play = {}, E.play

    def watched(*a, **k):
        seen.update(k, args=a)
        return play(*a, **k)

    monkeypatch.setattr(E, "play", watched)
    monkeypatch.setattr(E, "hearing_share", lambda variant: 0.5)
    row = path_probe.probe(("dv_probe", 9800, 3000))
    assert seen["listen"] == 0.5 and row["listen"] == 0.5          # the session is played at the share it is reported at
    assert seen["args"] == (v, "stim", 9800) and seen["learning"] is False and seen["scramble"] is True and seen["tics"] == 3000
    assert row["spec"] == E.spec_of(v) and row["variant"] == "dv_probe" and row["tics"] == 3000
    delivered = seen["record"]["delivered"]
    assert row["pulses"] == [int((delivered[:-3] == k).sum()) for k in range(8)] and sum(row["pulses"]) > 100
    assert len(row["steer_lags"]) == 3 and row["steer"] == row["steer_lags"][0]
    assert row["steer_long"] == [round(x, 4) for x in path_probe.evoked(seen["record"], 30)["steer_lags"]]
    assert path_probe.summary([row, dict(row, steer_long=[x + 2 for x in row["steer_long"]])])["dv_probe"]["steer_long"] == pytest.approx([x + 1 for x in row["steer_long"]])
    two = path_probe.summary([row, dict(row, steer_long=[x + 2 for x in row["steer_long"]])])["dv_probe"]
    assert two["long_sum"] == pytest.approx(sum(row["steer_long"]) + 30)
    assert two["long_sum_interval"] == pytest.approx(path_probe.interval([sum(row["steer_long"]), sum(row["steer_long"]) + 60]))
    json.dumps(row)
