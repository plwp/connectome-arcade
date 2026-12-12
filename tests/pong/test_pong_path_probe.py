"""Does the ball's place reach the paddle's motor neurons? The probe's arithmetic, on records made by hand."""

import numpy as np
import pytest

from dives.pong import path_probe


def _record(sites, up, down, n_up=3, n_down=2):
    """A record like `explore.play` fills: the trace's column 5 is the site pulsed (asked for in this tick,
    delivered in the next), and each tick's spikes are neuron numbers; neurons 0..n_up-1 are "up"."""
    trace = np.zeros((len(sites), 7), np.int16)
    trace[:, 5] = sites
    spikes = [np.array([k % n_up for k in range(u)] + [n_up + k % n_down for k in range(d)], np.int32) for u, d in zip(up, down)]
    return dict(trace=trace, spikes=spikes, roles=dict(sites=[[9]] * 8, up=list(range(n_up)), down=list(range(n_up, n_up + n_down))))


def test_motor_counts_are_read_from_the_spikes_by_role():
    rec = _record([-1, -1], [3, 0], [1, 4])               # every neuron of a region counts, and a neuron in neither does not
    rec["spikes"][1] = np.append(rec["spikes"][1], 7).astype(np.int32)
    assert set(rec["spikes"][0].tolist()) == {0, 1, 2, 3} and set(rec["spikes"][1].tolist()) == {3, 4, 7}
    up, down = path_probe.motor_counts(rec)
    assert up.tolist() == [3, 0] and down.tolist() == [1, 4]


def test_the_response_to_a_pulse_is_read_in_the_tick_it_is_delivered():
    #          tick: 0   1   2   3   4   5   6   7   8   9
    sites = [6, -1, -1, -1, 1, -1, -1, -1, -1, -1]
    up =    [0,  5,  1,  0, 0,  1,  0,  0,  2,  0]
    down =  [0,  1,  0,  0, 0,  4,  2,  0,  0,  0]
    got = path_probe.evoked(_record(sites, up, down), lags=2)
    # site 6 (ball beyond the paddle's centre: the paddle should go up): up - down = 4 in the tick after, 1 the next
    assert got["by_site"][6] == pytest.approx([4.0, 1.0])
    assert got["by_site"][1] == pytest.approx([-3.0, -2.0])
    assert got["pulses"][6] == 1 and got["pulses"][1] == 1 and got["pulses"][0] == 0
    assert np.isnan(got["by_site"][0]).all()
    # steering: high sites less low sites, at the first lag and summed over both
    assert got["steer"] == pytest.approx(4.0 - -3.0)
    assert got["steer_sum"] == pytest.approx((4.0 + 1.0) - (-3.0 + -2.0))
    # quiet ticks are those with no pulse delivered in them or in the lag before: ticks 0, 3, 4, 7, 8, 9
    assert got["quiet_ticks"] == 6
    assert got["spread"] == pytest.approx(np.std([0, 0, 0, 0, 2, 0]))          # "up less down" over the quiet ticks


def test_a_pulse_too_near_the_end_to_be_followed_is_left_out():
    got = path_probe.evoked(_record([-1, 5, -1, 5], [0, 0, 3, 0], [0, 0, 0, 0]), lags=2)
    assert got["pulses"][5] == 1 and got["by_site"][5] == pytest.approx([3.0, 0.0])
    # the first pulse that cannot be followed for both ticks is the one two from the end
    edge = path_probe.evoked(_record([-1, 5, 5, -1], [0, 0, 3, 1], [0, 0, 0, 0]), lags=2)
    assert edge["pulses"][5] == 1 and edge["by_site"][5] == pytest.approx([3.0, 1.0])


def test_steering_is_the_mean_over_a_side_s_sites_and_is_given_tick_by_tick():
    #          tick: 0   1   2   3   4   5   6   7   8   9  10  11
    sites = [4, -1, -1, 7, -1, -1, 0, -1, -1, 3, -1, -1]
    up =    [0,  6,  1,  0, 2,  3,  0, 0,  0,  0, 0,  0]
    down =  [0,  0,  0,  0, 0,  0,  0, 1,  2,  0, 3,  0]
    got = path_probe.evoked(_record(sites, up, down, n_up=4, n_down=3), lags=2)
    assert got["steer_lags"] == pytest.approx([(6 + 2) / 2 - (-1 - 3) / 2, (1 + 3) / 2 - (-2 + 0) / 2])
    assert got["steer"] == pytest.approx(got["steer_lags"][0]) and got["steer_sum"] == pytest.approx(sum(got["steer_lags"]))


def test_sites_count_alike_however_many_pulses_each_had_and_each_tick_is_its_own():
    #          tick: 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
    sites = [4, -1, -1, -1, 4, -1, -1, -1, 6, -1, -1, -1, 1, -1, -1, -1]
    up =    [0,  2,  5,  9,  0, 4,  7,  1,  0, 8,  0,  3,  0, 0,  0,  0]
    down =  [0,  0,  0,  0,  0, 0,  0,  0,  0, 0,  0,  0,  0, 1,  2,  6]
    got = path_probe.evoked(_record(sites, up, down, n_up=9, n_down=6), lags=3)
    assert got["pulses"] == [0, 1, 0, 0, 2, 0, 1, 0]
    assert got["by_site"][4] == pytest.approx([3.0, 6.0, 5.0]) and got["by_site"][6] == pytest.approx([8.0, 0.0, 3.0])
    # site 4 had two pulses and site 6 one: the side's figure is the mean of the two sites, not of the three pulses
    assert got["steer_lags"] == pytest.approx([(3 + 8) / 2 + 1, (6 + 0) / 2 + 2, (5 + 3) / 2 + 6])
    assert got["quiet_total"] == pytest.approx(0.0) and got["quiet_ticks"] == 4           # ticks 0, 4, 8 and 12


def test_every_later_tick_is_read_where_it_falls():
    sites = [5] + [-1] * 9 + [2] + [-1] * 9
    up =    [0, 1, 2, 3, 0, 0, 0, 0, 0, 0] + [0] * 10
    down =  [0, 0, 0, 0, 4, 5, 6, 0, 0, 0] + [0, 7, 0, 0, 0, 0, 1, 0, 0, 0]
    got = path_probe.evoked(_record(sites, up, down, n_up=3, n_down=7), lags=6)
    assert got["steer_lags"] == pytest.approx([1 + 7, 2, 3, -4, -5, -6 + 1])          # a push, then a swing back, tick by tick
    assert path_probe.LAGS == 3 and path_probe.LONG == 30


def test_motor_regions_are_the_neurons_named_wherever_they_sit_and_delivered_sites_are_followed():
    n = 12
    trace = np.zeros((n, 7), np.int16)
    trace[:, 5] = -1
    trace[[0, 6], 5] = [1, 6]                              # what the game asked for: the other side each time
    delivered = np.full(n, -1, np.int8)
    delivered[[0, 6]] = [5, 2]
    spikes = [np.array([], np.int32) for _ in range(n)]
    spikes[1] = np.array([7, 2, 2, 5], np.int32)           # up is neurons 7 and 2; down is 0 and 9; 5 is neither
    spikes[7] = np.array([0, 9, 9, 1], np.int32)
    spikes[4] = np.array([7, 0, 0, 3], np.int32)           # a quiet tick: one up, two down
    rec = dict(trace=trace, spikes=spikes, delivered=delivered, roles=dict(up=[7, 2], down=[0, 9]))
    up, down = path_probe.motor_counts(rec)
    assert up.tolist() == [0, 3, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0] and down.tolist() == [0, 0, 0, 0, 2, 0, 0, 3, 0, 0, 0, 0]
    got = path_probe.evoked(rec, lags=2)
    assert got["pulses"] == [0, 0, 1, 0, 0, 1, 0, 0] and got["steer"] == pytest.approx(3.0 - -3.0)
    del rec["delivered"]
    assert path_probe.evoked(rec, lags=2)["steer"] == pytest.approx(-6.0)
    assert got["quiet_ticks"] == 8 and got["quiet_total"] == pytest.approx(3 / 8)


def test_the_spread_the_paddle_hears_adds_the_coins_own_noise():
    assert path_probe.heard_spread(10.0, 8.0, 1.0) == pytest.approx(10.0)
    assert path_probe.heard_spread(0.0, 10.0, 0.02) == pytest.approx(np.sqrt(0.02 * 0.98 * 10))      # steady regions still rattle when sampled
    assert path_probe.heard_spread(10.0, 8.0, 0.5) == pytest.approx(np.sqrt(25 + 2))
    rng = np.random.default_rng(1)
    up, down = rng.poisson(6, 200_000) + 3 * (rng.random(200_000) < 0.3), rng.poisson(4, 200_000)
    heard = rng.binomial(up, 0.1) - rng.binomial(down, 0.1)
    assert path_probe.heard_spread((up - down).std(), (up + down).mean(), 0.1) == pytest.approx(heard.std(), rel=0.02)


def test_the_site_a_pulse_was_delivered_to_is_used_when_the_session_says():
    """The reviewer's case: motor activity that swings on its own moves the paddle, and so decides which
    site the game asks for. Sorting by the site asked for then shows "steering" with no pulse delivered;
    sorting by a site drawn by a die does not."""
    from dives.pong.session import CONDITIONS, Play
    game = Play(CONDITIONS["stim"], 9800, 1, rules=2, listen=0.02, trace=True)
    dice = np.random.default_rng(3)
    spikes, delivered = [], []
    for t in range(30_000):
        up, down = (5, 0) if t % 2000 < 1000 else (0, 5)
        asked = game.tic(up, down)                                   # nothing asked for is ever delivered
        spikes.append(np.array([0] * up + [1] * down, np.int32))
        delivered.append(int(dice.integers(8)) if game.trace[-1][5] >= 0 else -1)
    rec = dict(trace=np.array(game.trace), spikes=spikes, roles=dict(up=[0], down=[1]))
    assert abs(path_probe.evoked(rec)["steer"]) > 2.0
    rec["delivered"] = np.array(delivered, np.int8)
    assert abs(path_probe.evoked(rec)["steer"]) < 0.5


def test_wrong_way_round_wiring_gives_a_negative_steer():
    sites = [7, -1, 0, -1] * 50
    up = [0, 0, 0, 2] * 50
    down = [0, 2, 0, 0] * 50
    got = path_probe.evoked(_record(sites, up, down), lags=1)
    assert got["steer"] == pytest.approx(-4.0)


def test_summary_gives_each_variant_its_own_mean_over_seeds_with_intervals():
    rows = [dict(variant="v", seed=s, steer_lags=[x, 3 * x], spread=10.0, listen=0.5, quiet_total=8.0) for s, x in enumerate([1.0, 2.0, 3.0, 2.0])]
    rows += [dict(variant="w", seed=s, steer_lags=[-5.0 + s, 0.0], spread=2.0, listen=1.0) for s in range(9)]
    both = path_probe.summary(rows)
    out = both["v"]
    assert out["seeds"] == 4 and both["w"]["seeds"] == 9
    assert out["steer"] == pytest.approx(2.0) and out["steer_lags"] == pytest.approx([2.0, 6.0])
    half = 3.182 * 0.8165 / 2                                 # a t interval on four seeds
    assert out["steer_interval"] == pytest.approx((2.0 - half, 2.0 + half), abs=0.01)
    assert out["steer_lag_intervals"][1] == pytest.approx((6.0 - 3 * half, 6.0 + 3 * half), abs=0.03)
    assert out["steer_sum"] == pytest.approx(8.0) and out["steer_sum_interval"] == pytest.approx((8 - 4 * half, 8 + 4 * half), abs=0.04)
    assert out["peak_lag"] == 2 and out["steer_over_spread"] == pytest.approx(0.6)
    assert out["steer_heard"] == pytest.approx(3.0)           # half of the spikes are heard
    assert out["spread"] == pytest.approx(10.0)
    assert out["spread_heard"] == pytest.approx(np.sqrt(27)) and out["heard_over_spread"] == pytest.approx(3.0 / np.sqrt(27))
    assert "spread_heard" not in both["w"]
    w = both["w"]                                             # nine seeds: any count has an interval; the larger tick may be negative
    assert w["steer"] == pytest.approx(-1.0) and w["peak_lag"] == 1 and w["steer_over_spread"] == pytest.approx(-0.5)
    assert w["steer_interval"] == pytest.approx((-1 - 2.306 * np.std(range(9), ddof=1) / 3, -1 + 2.306 * np.std(range(9), ddof=1) / 3), abs=0.01)
    with pytest.raises(ValueError):
        path_probe.interval([1.0])
    assert path_probe.interval(np.arange(31.0))[1] == pytest.approx(15 + 2.042 * np.std(range(31), ddof=1) / np.sqrt(31))
    with pytest.raises(ValueError):
        path_probe.interval(np.arange(32.0))
    assert len(path_probe.T_975) == 30 and list(path_probe.T_975) == sorted(path_probe.T_975, reverse=True)


def test_a_variant_is_found_by_name_in_any_round_and_an_unknown_one_is_refused(monkeypatch):
    from types import SimpleNamespace

    from dives.pong import explore_rounds
    one, two, three = SimpleNamespace(name="one"), SimpleNamespace(name="two"), SimpleNamespace(name="three")
    monkeypatch.setattr(explore_rounds, "ROUNDS", {"a": lambda: [one], "b": lambda: [two, three]})
    assert path_probe.find("three") is three and path_probe.find("one") is one
    with pytest.raises(KeyError):
        path_probe.find("no_such_variant")

    def needs_the_archive():
        raise FileNotFoundError("the worm wiring table")

    monkeypatch.setattr(explore_rounds, "ROUNDS", {"a": needs_the_archive, "b": lambda: [two]})
    assert path_probe.find("two") is two                   # a round that cannot be built here does not hide the others
    with pytest.raises(KeyError):
        path_probe.find("one")


def test_the_write_up_quotes_the_stored_probe():
    import json
    import re
    from pathlib import Path

    dive = Path(__file__).resolve().parents[2] / "dives" / "2026-dishbrain-pong" / "findings"
    stored = json.loads((dive / "data" / "path_probe.json").read_text())
    assert stored["summary"] == json.loads(json.dumps(path_probe.summary(stored["rows"])))
    assert sorted({r["seed"] for r in stored["rows"]}) == list(path_probe.SEEDS) and len(stored["rows"]) == 40
    text = (dive / "exploration.md").read_text()
    section = text[text.index("## A probe after round three"):text.index("## The confirming run")]
    lines = [[c.strip() for c in line.strip("|").split("|")] for line in section.splitlines()
             if line.startswith("| ") and " to " in line and "interval" not in line]
    labels = {"Culture, registered layout": "culture_registered",
              "Culture, each site beside its side's motor region": "culture_near",
              "The same, a tenth of the background input": "culture_near_quiet",
              "The same at full background, bursts of three": "culture_near_burst3",
              "Worm wired by its head sensors (`dv_fast`)": "dv_fast"}
    quoted = r"([+-]?[\d.]+) \(([+-]?[\d.]+) to ([+-]?[\d.]+)\)"

    def agrees(cell, want):
        places = len(cell.split(" ")[0].split(".")[1])
        got = [float(x) for x in re.fullmatch(quoted, cell).groups()] if "(" in cell else [float(cell)]
        return got == [round(x, places) + 0.0 for x in want]

    first, second = [c for c in lines if len(c) == 8], [c for c in lines if len(c) == 4]
    assert len(first) + len(second) == len(lines)
    assert [labels[c[0]] for c in first] == [labels[c[0]] for c in second] == list(path_probe.VARIANTS)
    for cells in first:
        s = stored["summary"][labels[cells[0]]]
        assert s["seeds"] == 8
        for k in range(3):
            assert agrees(cells[1 + k], [s["steer_lags"][k], *s["steer_lag_intervals"][k]]), (cells[0], k)
        assert abs(float(cells[4]) - s["spread"]) < 0.06
        assert abs(float(cells[5].rstrip("%")) / 100 - s["steer_over_spread"]) < 0.006
        if cells[6] != "all":
            assert abs(float(cells[6].rstrip("%")) / 100 - s["listen"]) < 0.0006
        else:
            assert s["listen"] == 1.0
        assert abs(float(cells[7].rstrip("%")) / 100 - s["heard_over_spread"]) < 0.006
    for cells in second:
        s = stored["summary"][labels[cells[0]]]
        assert len(s["steer_long"]) == path_probe.LONG == 30
        assert agrees(cells[1], [sum(s["steer_long"][:4])]) and agrees(cells[2], [sum(s["steer_long"][4:])]), cells[0]
        assert agrees(cells[3], [s["long_sum"], *s["long_sum_interval"]]), cells[0]
