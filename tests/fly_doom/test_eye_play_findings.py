"""The write-up of the games played through the eyes quotes the stored data, and the stored scores follow from the stored rows."""

import json
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import eye_score as S  # noqa: E402

DIVE = Path(__file__).resolve().parents[2] / "dives" / "2026-fly-connectome-doom"
DATA = DIVE / "findings" / "data"
ESCAPE = ("DNp02", "DNp03", "DNp04", "DNp05", "DNp11")
STIMULI = ("loom", "recede", "bar_back", "bar_front", "bar_up")
ARMS = ("eyes_rstdp", "eyes_rstdp_sham", "eyes_stdp")


def _rows(text, heading):
    part = text[text.index(heading):]
    lines = part[part.index("\n|"):].lstrip("\n").split("\n\n")[0].splitlines()
    return [[c.strip() for c in line.strip("|").split("|")] for line in lines[1:]]


def _signed(x):
    return f"{x:+.1f}".replace("-", "−")


def _diff(c):
    return f"{_signed(c['mean_difference'])} ({_signed(c['ci_low'])} to {_signed(c['ci_high'])})"


def test_the_stored_scores_follow_from_the_stored_rows(tmp_path):
    stored = json.loads((DATA / "eye_play.json").read_text())
    out = tmp_path / "again.json"
    weights = []
    for arm in ARMS:
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps(dict(arm=arm, **stored["weights"][arm])))
        weights.append(str(path))
    assert S.main(["--rows", str(DATA / "eye_play_rows.jsonl"), "--weights", *weights, "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == stored
    assert stored["test_seeds"] == [201, 250] and stored["train_seeds"] == [6001, 6030]
    assert all(a["games"] == 50 for a in stored["arms"].values()) and len(stored["arms"]) == 14
    assert all(t["games"] == 30 for t in stored["training"].values()) and sorted(stored["training"]) == sorted(ARMS)


def test_the_write_up_quotes_the_stored_games():
    stored = json.loads((DATA / "eye_play.json").read_text())
    text = (DIVE / "findings" / "eye_play.md").read_text()
    arms, comps = stored["arms"], {(c["first"], c["second"]): c for c in stored["comparisons"]}
    table = _rows(text, "| arm | what sees | mean tics |")
    assert len(table) == 11 and sorted(float(r[2]) for r in table) == [float(r[2]) for r in table]          # in order of the mean
    assert sorted(float(r[2]) for r in table) == sorted(a["mean"] for k, a in arms.items() if k not in ARMS)
    by_mean = {a["mean"]: a for k, a in arms.items() if k not in ARMS}
    assert len(by_mean) == 10                                                                              # two arms share a mean: both never step
    label = dict(eyes="**through the eyes**", still="stands still", random="random steps", reflex="software reflex, no neurons",
                 eyes_shuffled="through the eyes, wiring shuffled", eyes_swapped="through the eyes, steps reversed",
                 fly="hand-fired detectors, DNa02 read-out (the registered fly arm)", fly_escape="hand-fired detectors, escape read-out",
                 fly_escape_swapped="hand-fired detectors, escape read-out, steps reversed",
                 fly_shuffled_escape="hand-fired detectors, wiring shuffled, escape read-out",
                 fly_steer4="hand-fired detectors, four steering types read (registered, secondary)")
    assert {r[0]: float(r[2]) for r in table} == {label[k]: a["mean"] for k, a in arms.items() if k not in ARMS}
    for r in table:
        a = by_mean[float(r[2])]
        assert float(r[3]) == a["median"]
        if a["mean"] != arms["still"]["mean"]:
            assert r[4] == f"{a['left']} / {a['stay']} / {a['right']}"
    for pair in (("eyes", "still"), ("eyes", "eyes_shuffled"), ("eyes", "eyes_swapped"), ("eyes", "random"), ("eyes", "fly"), ("eyes", "fly_escape"),
                 ("eyes", "reflex"), ("eyes_swapped", "random"), ("fly_escape", "fly"), ("fly_escape", "fly_escape_swapped"), ("fly_escape", "still"),
                 ("fly_escape", "fly_steer4"), ("fly_escape", "reflex")):
        assert _diff(comps[pair]) in text, pair
    assert comps[("eyes", "still")]["verdict"] == comps[("eyes", "eyes_shuffled")]["verdict"] == comps[("eyes", "eyes_swapped")]["verdict"] == "higher"
    assert comps[("eyes", "fly_escape")]["verdict"] == comps[("eyes", "reflex")]["verdict"] == "lower"
    assert comps[("fly_escape", "fly_steer4")]["verdict"] == "no difference shown" and "Not shown to differ." in text
    c = comps[("eyes", "still")]
    assert f"In {c['seeds_first_higher']} of the 50 games it outlived\n  standing still, and in the other {c['seeds_equal']} it did exactly the same." in text
    assert c["seeds_first_higher"] + c["seeds_equal"] == 50
    assert f"the model survives {arms['fly_escape']['mean']} tics against {arms['fly']['mean']}." in text
    assert f"the model survives {arms['eyes']['mean']} tics**\n   against {arms['still']['mean']} standing still, {arms['eyes_shuffled']['mean']} with its wiring shuffled and {arms['eyes_swapped']['mean']} with its steps reversed." in text
    assert arms["fly_shuffled_escape"]["mean"] == arms["still"]["mean"] and arms["fly_shuffled_escape"]["left"] == arms["fly_shuffled_escape"]["right"] == 0
    assert arms["eyes_shuffled"]["left"] + arms["eyes_shuffled"]["right"] < 1


def test_the_write_up_quotes_the_stored_training():
    stored = json.loads((DATA / "eye_play.json").read_text())
    text = (DIVE / "findings" / "eye_play.md").read_text()
    arms, comps = stored["arms"], {(c["first"], c["second"]): c for c in stored["comparisons"]}
    table = _rows(text, "| what teaches | first ten games |")
    assert [r[0] for r in table] == ["reward and punishment", "another game's reward and punishment", "timing alone"]
    for r, arm in zip(table, ARMS):
        t = stored["training"][arm]
        assert r[1:4] == [_signed(x) for x in t["thirds"]] and r[4] == _diff(t["all"])
        assert float(r[5]) == arms[arm]["mean"] and r[6] == _diff(comps[(arm, "eyes")])
    assert stored["training"]["eyes_rstdp"]["trained"] != stored["training"]["eyes_rstdp_sham"]["trained"]
    assert stored["training"]["eyes_rstdp"]["frozen"] == stored["training"]["eyes_stdp"]["frozen"]
    w = stored["weights"]
    assert len({w[a]["connections"] for a in ARMS}) == 1 and f"{w['eyes_rstdp']['connections']} connections" in text
    assert f"{w['eyes_rstdp']['into_read_out']['connections']} of them into the escape neurons" in text
    assert _diff(comps[("eyes_rstdp", "eyes_rstdp_sham")]) in text
    # what each arm was given, and the claims made of it
    T = stored["training"]
    own, sham = T["eyes_rstdp"]["given"], T["eyes_rstdp_sham"]["given"]
    assert f"{sham['rewards']} rewards and {sham['hits']} hits' worth of\n  punishment, against {own['rewards']} and {own['hits']} for the arm above." in text
    assert own == dict(rewards=T["eyes_rstdp"]["goods"], hits=T["eyes_rstdp"]["hits"], punishments=4 * T["eyes_rstdp"]["hits"])
    assert 0.6 < sham["hits"] / own["hits"] < 0.72                                  # "about a third less punishment"
    assert T["eyes_stdp"]["given"] == dict(rewards=0, hits=0, punishments=0)
    assert f"Untrained it steps {arms['eyes']['left']} times left and {arms['eyes']['right']} right in a game. After\n  this training, {arms['eyes_rstdp']['left']} and {arms['eyes_rstdp']['right']}." in text
    assert f"{arms['eyes_rstdp_sham']['mean']} tics, and {arms['eyes_rstdp_sham']['left']} and\n  {arms['eyes_rstdp_sham']['right']} steps." in text
    assert f"and {T['eyes_stdp']['all']['seeds_equal']} of the thirty training\n  games ended on exactly the tic" in text
    assert f"down from {arms['eyes']['mean']}." in text and f"did most of the same harm ({arms['eyes_rstdp_sham']['mean']})." in text
    assert f"A rule with no reward in it changed nothing ({arms['eyes_stdp']['mean']})." in text and comps[("eyes_stdp", "eyes")]["verdict"] == "no difference shown"
    assert comps[("eyes_rstdp", "eyes")]["verdict"] == comps[("eyes_rstdp_sham", "eyes")]["verdict"] == "lower"
    r = lambda a, part: f"{w[a][part]['smallest_ratio']} to {w[a][part]['largest_ratio']}"      # noqa: E731
    assert f"between {w['eyes_rstdp']['into_read_out']['smallest_ratio']} and {w['eyes_rstdp']['into_read_out']['largest_ratio']} of their starting strength ({r('eyes_rstdp_sham', 'into_read_out')} with another game's pulses, {r('eyes_stdp', 'into_read_out')}\n" in text
    assert f"({r('eyes_rstdp_sham', 'before_it')}, and {r('eyes_stdp', 'before_it')})" in text
    assert w["eyes_stdp"]["moved"] > max(w["eyes_rstdp"]["moved"], w["eyes_rstdp_sham"]["moved"])      # "timing alone moved more connections than either"
    assert min(w[a]["mean_ratio"] for a in ARMS) == w["eyes_rstdp"]["mean_ratio"] > 0.999 and f"stayed at {w['eyes_rstdp']['mean_ratio']} or above" in text


def test_the_write_up_quotes_the_stored_showings():
    d = json.loads((DATA / "eye_looming.json").read_text())
    text = (DIVE / "findings" / "eye_play.md").read_text()

    def spikes(setting, stimulus, name, side="right"):
        s = d["showings"][f"{setting}:{stimulus}"]["spikes"]
        return sum(s.get(f"{t} {side}", 0) for t in ESCAPE) if name == "escape" else s.get(f"{name} {side}", 0)

    table = _rows(text, "| fired by software | counted | growing disc |")
    assert len(table) == 15
    for row, (setting, name) in zip(table, [(s, n) for s in d["settings"] for n in ("LPLC2", "LC4", "escape")]):
        assert [int(x) for x in row[2:]] == [spikes(setting, s, name) for s in STIMULI], (setting, name)
    assert list(d["settings"]) == ["motion_150", "motion_400", "motion_1000", "dimming_200", "game"]
    assert d["settings"]["game"] == dict(motion_hz=400.0, dimming_hz=400.0, dimming_gain=12.0) and d["side"] == "right"
    # the claims made of the table
    assert all(spikes(s, x, n, "left") == 0 for s in d["settings"] for x in STIMULI for n in ("LC4", "escape"))
    assert all(spikes(s, x, "escape") == 0 for s in ("motion_150", "motion_400") for x in STIMULI)
    assert all(spikes(s, x, "LC4") <= 1 for s in ("motion_150", "motion_400") for x in STIMULI)
    assert all(spikes(s, "bar_up", "LPLC2") > spikes(s, "loom", "LPLC2") > spikes(s, "recede", "LPLC2") for s in ("motion_400", "motion_1000"))
    assert spikes("dimming_200", "recede", "LC4") == 0 and all(spikes("dimming_200", x, "LPLC2") == 0 for x in STIMULI)
    assert all(spikes("dimming_200", x, "LC4") > spikes("dimming_200", "loom", "LC4") for x in STIMULI[2:])
    assert f"({spikes('motion_400', 'loom', 'LPLC2')} spikes against {spikes('motion_400', 'recede', 'LPLC2')})" in text
    both = lambda stimulus: spikes("motion_400", stimulus, "DNp01") + spikes("motion_400", stimulus, "DNp01", "left")      # noqa: E731
    assert f"({both('loom')} spikes and {both('recede')}\n  at 400, both sides together)" in text and both("recede") == 0
    assert f"{spikes('dimming_200', 'loom', 'LC4')} LC4 spikes and {spikes('dimming_200', 'loom', 'escape')} escape\n  spikes for the growing disc" in text
    assert f"new here, {d['dimming_cells']} \"dimming\" cells" in text
    lay = d["layout"]
    offsets = _rows(text, "| motion cells that prefer | offset towards the back |")
    for row, name in zip(offsets, "abcd"):
        o = lay["LPLC2"]["offsets"][name]
        assert [float(row[1]), float(row[2]), int(row[3])] == [o["back"], o["up"], o["cells"]]
    o = lay["LPLC2"]["offsets"]
    assert o["a"]["back"] > 10 and o["b"]["back"] < -10 and o["c"]["up"] > 10 and o["d"]["up"] < -10       # each from the side it points away from
    assert f"the right eye's {lay['LPLC2']['cells']} LPLC2 cells" in text
    assert f"about {lay['LPLC2']['from_motion_cells']:g} of its {lay['LPLC2']['synapses_in']:g} input synapses" in text
    assert f"({lay['LC4']['from_motion_cells']:g} of {lay['LC4']['synapses_in']:g}\nsynapses)" in text
    assert all(abs(v["back"]) < 2 and abs(v["up"]) < 2 for k, v in lay["LC4"]["offsets"].items() if v["cells"] >= 20)
    assert re.search(r"\[README\s+source 21\]", text)
