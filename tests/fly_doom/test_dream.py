"""The dream: feedback neurons fired with the eyes shown nothing, the columns read, and the sheep looked for."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import dream as M  # noqa: E402

HERE = Path(__file__).resolve().parent
DIVE = HERE.parents[1] / "dives" / "2026-fly-connectome-doom"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = _load("eye_probe_tests_for_dream", HERE / "test_eye_probe.py")


def test_cells_are_fired_at_random_at_the_rate_asked_and_the_model_is_left_as_it_was():
    net = T.Net(10, {0: (7,), 1: (8, 8)})
    who = M.drive(net, np.array([0, 1, 2]), hz=250.0, ms=400, seed=3)
    assert net.resets == 1 and net.steps == [M.STEPS] * 200 and (net._rfc == 7).all() and sorted(net.unrested.tolist()) == [0, 1, 2]
    own = [int((who == c).sum()) for c in (0, 1, 2)]
    assert all(70 <= k <= 130 for k in own)                               # 250 a second for 0.4 s: about 100 each
    assert int((who == 7).sum()) == own[0] and int((who == 8).sum()) == 2 * own[1] and set(who.tolist()) <= {0, 1, 2, 7, 8}
    assert (M.drive(T.Net(10), np.array([0, 1, 2]), 250.0, 400, seed=3) == who[who < 3]).all()       # a seed's dice are its own
    assert len(M.drive(T.Net(10), np.array([0]), 0.0, 100)) == 0 and (M.STEP_MS, M.STEPS) == (2, 10)
    assert M.GENTLE == (100.0, 300) and M.HARD == (400.0, 500)


def test_the_picture_is_each_column_s_mi1():
    eyes = dict(left=SimpleNamespace(mi1=np.array([5, 3, 9]), columns=3), right=SimpleNamespace(mi1=np.array([2, 7]), columns=2))
    got = M.picture(eyes, np.array([3, 3, 9, 7, 1, 12, 3]))
    assert got["left"].tolist() == [0, 3, 1] and got["right"].tolist() == [0, 1]
    assert M.picture(eyes, np.zeros(0, np.int64))["left"].tolist() == [0, 0, 0]


def test_the_sheep_has_a_body_a_head_four_legs_and_a_tail():
    az, el = np.meshgrid(np.arange(-20.0, 161.0), np.arange(-60.0, 61.0))
    s = M.sheep(az, el)
    at = lambda a, e: bool(s[int(e + 60), int(a + 20)])        # noqa: E731
    assert at(70, 6) and at(100, 16) and at(41, 10) and not at(70, 40) and not at(120, 16)          # body, head, tail; not above, not ahead of it
    assert all(at(70 + x, -20) for x in (-18, -8, 8, 18)) and not at(70, -20) and not at(70 + 18, -35)    # four legs, and the gaps between
    m = M.sheep(az, el, mirror=True)
    assert bool(m[int(16 + 60), int(40 + 20)]) and not bool(m[int(16 + 60), int(100 + 20)])         # facing the other way
    big, moved = M.sheep(az, el, size=1.3), M.sheep(az, el, centre=(50.0, 10.0))
    assert big.sum() > 1.5 * s.sum() and bool(moved[int(16 + 60), int(50 + 20)])
    o = M.oval(az, el)
    assert bool(o[60, 90]) and not bool(o[60 - 28, 90 + 18]) and at(70 + 18, -28) and 0.6 < o.sum() / s.sum() < 1.6     # no legs; about as large


def test_likeness_is_one_for_the_same_picture_and_nothing_for_a_blank_one():
    a = np.array([1, 1, 0, 0, 1, 0], bool)
    assert M.likeness(a, a) == pytest.approx(1.0) and M.likeness(a, ~a) == pytest.approx(-1.0)
    assert M.likeness(np.zeros(6, bool), a) == 0.0 and M.likeness(a, np.ones(6, bool)) == 0.0
    assert abs(M.likeness(np.array([1, 0, 1, 0], bool), np.array([1, 1, 0, 0], bool))) < 1e-9


def test_the_best_sheep_is_found_wherever_it_is_and_chance_is_the_same_search_on_dealt_out_columns():
    rng = np.random.default_rng(0)
    az, el = rng.uniform(-150, 150, 1500), rng.uniform(-60, 60, 1500)
    assert len(M.placements()) == 12 * 3 * 3 * 2
    drawn = M.sheep(az, el, centre=(-50.0, 20.0), size=1.3, mirror=True)
    noise = rng.random(1500) < 0.3
    got = M.best_sheep(az, el, dict(noise=noise, drawn=drawn))
    assert got["picture"] == "drawn" and got["likeness"] == 1.0 and got["centre"] == (-50.0, 20.0) and got["size"] == 1.3 and got["mirror"] is True
    assert got["columns_in_sheep"] == int(drawn.sum())
    scattered = M.best_sheep(az, el, dict(noise=noise))
    assert scattered["likeness"] < 0.15
    eye = az < 0
    chance = M.by_chance(az, el, dict(drawn=drawn), eye, shuffles=5, seed=1)
    assert len(chance) == 5 and max(chance) < 0.35 and chance == M.by_chance(az, el, dict(drawn=drawn), eye, shuffles=5, seed=1)
    # dealt out within each eye: each eye keeps its number lit, so one eye brighter than the other is not a likeness
    half = dict(half=eye & (rng.random(1500) < 0.5))
    whole = M.best_sheep(az, el, half)["likeness"]
    assert abs(np.median(M.by_chance(az, el, half, eye, shuffles=9, seed=2)) - whole) < 0.05
    # the best is the best: a later placement that ties to three places does not replace it
    first = next(w for w in M.placements() if M.sheep(az, el, **w).sum() >= 10)
    assert {k: M.best_sheep(az, el, dict(a=M.sheep(az, el, **first)))[k] for k in first} == first
    assert M.best_sheep(az, el, dict(drawn=drawn), M.oval)["likeness"] < 0.9                         # an oval is not the sheep


def test_the_write_up_quotes_the_stored_dream():
    d = json.loads((DIVE / "findings" / "data" / "dream.json").read_text())
    text = (DIVE / "findings" / "dream.md").read_text()
    lit = lambda k: (d[k]["left"]["columns_lit"], d[k]["right"]["columns_lit"])      # noqa: E731
    assert d["feedback_neurons"] == 524 and f"{d['feedback_neurons']} neurons" in text and f"{d['central_neurons']:,} neurons" in text
    assert d["gentle"] == dict(hz=100.0, ms=300) and d["hard"] == dict(hz=400.0, ms=500)
    assert sum(lit("gentle_feedback")) == 4 and sum(lit("gentle_central")) == 1 and "4 of the 1,580 columns" in text and "lit 1 column" in text
    assert d["columns"]["left"] + d["columns"]["right"] == 1580
    assert f"{lit('hard_feedback')[0]} of the left eye's {d['columns']['left']} columns and {lit('hard_feedback')[1]} of the right eye's {d['columns']['right']}" in text
    again = d["hard_feedback_again"]
    assert f"{again['same_columns']['left']} of the {lit('hard_feedback')[0]}" in text and f"{again['same_columns']['right']} of the {lit('hard_feedback')[1]}" in text
    assert f"{d['hard_feedback']['others_firing']:,} other neurons" in text
    assert lit("hard_without_painters") == (0, 0) and len(d["painters"]["neurons"]) == 4 and "four" in text and d["painters"]["type"] == "OA-AL2b2"
    assert sorted(n["side"] for n in d["painters"]["neurons"]) == ["left", "left", "right", "right"]
    all4 = d["sets"]["0+1+2+3"]
    assert f"{all4['left']['columns_lit']} and {all4['right']['columns_lit']}" in text and all4["left"]["columns_lit"] > lit("hard_feedback")[0]
    for s in ("left", "right"):
        syn = d["painters"]["synapses"][s]
        assert f"{syn['lit_median']:g} against {syn['unlit_median']:g}" in text
    assert f"{lit('hard_shuffled_wiring')[0]} and {lit('hard_shuffled_wiring')[1]}" in text
    singles = [d["sets"][k] for k in "0123"]
    assert max(max(x["left"]["columns_lit"], x["right"]["columns_lit"]) for x in singles) == 85 and "between 27 and 85" in text
    assert min(min(x["left"]["columns_lit"], x["right"]["columns_lit"]) for x in singles) == 27
    for k, n in zip("0123", d["painters"]["neurons"]):                                           # each lights more of its own side's eye
        other = "right" if n["side"] == "left" else "left"
        assert d["sets"][k][n["side"]]["columns_lit"] > d["sets"][k][other]["columns_lit"]
    sh = d["sheep"]
    assert sh["sets"] == 15 == len(d["sets"]) and sh["placements"] == 216 and sh["shuffles"] == 200
    assert f"**{sh['best']['likeness']}**" in text and f"{sh['plain_oval']['likeness']}" in text and f"{sh['one_whole_eye']}" in text
    assert sh["plain_oval"]["likeness"] >= sh["best"]["likeness"] and sh["best"]["likeness"] < 0.25
    assert f"{sh['chance_at_least_as_alike']} of the 200 was at least as" in text and f"{sh['chance_most']}" in text and f"{sh['chance_median']}" in text
    assert sh["chance_at_least_as_alike"] <= 10 and sh["best"]["likeness"] < sh["chance_most"]       # at the edge of what scatter gives
    assert f"{sh['lit_in_sheep']} of the sheep's {sh['best']['columns_in_sheep']} columns were lit, where {sh['lit_in_its_eye']} of that eye's {sh['columns_in_its_eye']}" in text
    assert sh["lit_in_sheep"] / sh["best"]["columns_in_sheep"] > sh["lit_in_its_eye"] / sh["columns_in_its_eye"]     # thicker in the middle
    assert sh["best"]["centre"][0] < 0 and sh["best"]["picture"] == "0+2" and [d["painters"]["neurons"][i]["side"] for i in (0, 2)] == ["left", "left"]
    assert "predicted transmitter for all\n  four is acetylcholine" in text
    assert (DIVE / "findings" / "charts" / "dream.png").stat().st_size > 20000 and "charts/dream.png" in text


# ---- the film and its page

def _toy():
    # neurons 0-3 feedback (2 and 3 the painters), 4-6 the left eye's Mi1, 7-8 the right eye's, 9-11 others
    kind = np.array(["cM05", "cM07", "OA-AL2b2", "OA-AL2b2", "Mi1", "Mi1", "Mi1", "Mi1", "Mi1", "x", "x", "x"], dtype=object)
    group = np.array(["visual_centrifugal"] * 4 + ["optic"] * 5 + ["central"] * 3, dtype=object)
    eyes = dict(left=SimpleNamespace(mi1=np.array([6, 4, 5]), columns=3, azimuth=np.array([-90.0, -80.0, -70.0]), elevation=np.array([0.0, 5.0, 10.0])),
                right=SimpleNamespace(mi1=np.array([7, 8]), columns=2, azimuth=np.array([60.0, 70.0]), elevation=np.array([0.0, -5.0])))
    wired = {0: (9,), 2: (4, 7), 3: (5,)}              # only the painters reach a column; a painter fires columns of both eyes
    return kind, group, eyes, wired, np.arange(36, dtype=float).reshape(12, 3)


def test_by_step_is_the_same_firing_cut_into_its_steps():
    net = T.Net(10, {0: (7,)})
    steps = M.drive(net, np.array([0, 1]), 250.0, 40, seed=3, by_step=True)
    assert len(steps) == 20 and (np.concatenate(steps) == M.drive(T.Net(10, {0: (7,)}), np.array([0, 1]), 250.0, 40, seed=3)).all()


def test_the_film_keeps_three_showings_step_by_step():
    kind, group, eyes, wired, at = _toy()
    a, facts = M.film(T.Net(12, wired), eyes, kind, group, at)
    assert M.SHOWINGS == ("gentle", "hard", "four") and M.PAINT == ("other", "feedback", "four", "column")
    assert a["group"].tolist() == [1, 1, 2, 2, 3, 3, 3, 3, 3, 0, 0, 0] and a["place"].shape == (12, 3)
    assert facts["feedback"] == 4 and facts["four"] == 2 and facts["step_ms"] == 2 and facts["neurons"] == 12
    for name, cells, (hz, ms) in (("gentle", [0, 1, 2, 3], M.GENTLE), ("hard", [0, 1, 2, 3], M.HARD), ("four", [2, 3], M.HARD)):
        f, start, who = facts["showings"][name], a[f"{name}.start"], a[f"{name}.who"]
        assert (f["hz"], f["ms"], f["frames"], f["fired"]) == (hz, ms, ms // 2, len(cells)) and len(start) == f["frames"] + 1 and start[-1] == len(who) == f["spikes"]
        assert (who == M.drive(T.Net(12, wired), np.array(cells), hz, ms)).all()                   # the dice of the experiment itself
        assert f["left"]["columns_lit"] == 2 and f["right"]["columns_lit"] == 1 and f["left"]["spikes"] == int(np.isin(who, [4, 5]).sum())
        assert f["neurons_firing"] == len(np.unique(who))
    assert 9 in a["hard.who"] and 9 not in a["four.who"]


def _page():
    template = (DIVE / "eye" / "dream_template.html").read_text()
    page = (DIVE / "eye" / "dream.html").read_text()
    head, tail = template.split("/*DATA*/null")
    assert page.startswith(head) and page.endswith(tail)
    return json.loads(page[len(head):len(page) - len(tail)])


def _raw(text, kind):
    import base64
    import gzip
    return np.frombuffer(gzip.decompress(base64.b64decode(text)), kind)


def test_the_page_builder_packs_a_film(tmp_path):
    B = _load("eye_build_dream_view", DIVE / "eye" / "build_dream_view.py")
    kind, group, eyes, wired, at = _toy()
    a, facts = M.film(T.Net(12, wired), eyes, kind, group, at)
    np.savez(tmp_path / "d.npz", **a)
    (tmp_path / "dream_film.json").write_text(json.dumps(facts))
    result = dict(sheep=dict(best=dict(likeness=0.2, centre=[-80.0, 0.0], size=1.0, mirror=False), plain_oval=dict(likeness=0.3), chance_most=0.4, sets=3, placements=216))
    (tmp_path / "dream.json").write_text(json.dumps(result))
    got = B.data(tmp_path / "d.npz", tmp_path / "dream.json")
    assert got["order"] == ["gentle", "hard", "four"] and got["paint"] == list(M.PAINT) and got["neurons"] == got["drawn"] == 12 and got["step_ms"] == 2
    assert got["sheep"] == dict(likeness=0.2, oval=0.3, chance_most=0.4, sets=3, placements=216) and (got["feedback"], got["four"]) == (4, 2)
    assert _raw(got["group"], np.uint8).tolist() == a["group"].tolist() and _raw(got["place"], "<i2").reshape(12, 3).tolist() == a["place"].tolist()
    for name in M.SHOWINGS:
        s, f = got["showings"][name], facts["showings"][name]
        start, who = _raw(s["start"], "<u4"), _raw(s["who"], "<u4")
        assert start.tolist() == a[f"{name}.start"].tolist() and who.tolist() == a[f"{name}.who"].tolist() and s["columns"] == dict(left=2, right=1)
        # each column's first frame: the left eye's columns are neurons 6, 4, 5, and 6 never fires
        first = _raw(s["lit"]["left"], "<u2")
        frame = np.repeat(np.arange(f["frames"]), np.diff(start.astype(int)))
        assert first[0] == 65535 and first[1] == frame[who == 4].min() and first[2] == frame[who == 5].min()
        assert _raw(s["lit"]["right"], "<u2")[1] == 65535
    assert got["eyes"]["left"]["sheep"] == np.flatnonzero(M.sheep(eyes["left"].azimuth, eyes["left"].elevation, centre=(-80.0, 0.0))).tolist() != []
    assert got["eyes"]["right"]["sheep"] == [] and got["eyes"]["right"]["azimuth"] == [60.0, 70.0]
    bad = dict(facts, showings=dict(facts["showings"], hard=dict(facts["showings"]["hard"], left=dict(columns_lit=3, spikes=0))))
    (tmp_path / "dream_film.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="not the ones counted"):
        B.data(tmp_path / "d.npz", tmp_path / "dream.json")


def test_the_committed_page_is_the_stored_dream():
    inside = _page()
    d = json.loads((DIVE / "findings" / "data" / "dream.json").read_text())
    f = json.loads((DIVE / "findings" / "data" / "dream_film.json").read_text())
    lit = lambda x: dict(left=x["left"]["columns_lit"], right=x["right"]["columns_lit"])      # noqa: E731
    # the film's three showings are the experiment's: the same columns counted
    assert lit(f["showings"]["gentle"]) == lit(d["gentle_feedback"]) and lit(f["showings"]["hard"]) == lit(d["hard_feedback"])
    assert lit(f["showings"]["four"]) == lit(d["sets"]["0+1+2+3"]) and f["feedback"] == d["feedback_neurons"] == inside["feedback"] and inside["four"] == 4
    for name in M.SHOWINGS:
        s = inside["showings"][name]
        assert s["columns"] == lit(f["showings"][name]) and s["spikes"] == f["showings"][name]["spikes"] == len(_raw(s["who"], "<u4"))
        for side in ("left", "right"):
            first = _raw(s["lit"][side], "<u2")
            assert len(first) == d["columns"][side] == inside["eyes"][side]["columns"] and int((first < 65535).sum()) == s["columns"][side]
            assert first[first < 65535].max() < s["frames"]
    group, hard = _raw(inside["group"], np.uint8), inside["showings"]["hard"]
    assert inside["neurons"] == 138639 and inside["drawn"] == len(group) and int((group == 1).sum()) + int((group == 2).sum()) == 524 and int((group == 2).sum()) == 4
    assert int((group == 3).sum()) == 1580 and int(np.isin(group[_raw(hard["who"], "<u4")], (1, 2)).sum()) > 0.3 * hard["spikes"]
    four = _raw(inside["showings"]["four"]["who"], "<u4")
    assert int((group[four] == 1).sum()) < 0.02 * len(four)             # with the four alone, the other feedback neurons are all but silent
    sh = d["sheep"]
    assert inside["sheep"] == dict(likeness=sh["best"]["likeness"], oval=sh["plain_oval"]["likeness"], chance_most=sh["chance_most"], sets=15, placements=216)
    assert sum(len(inside["eyes"][s]["sheep"]) for s in ("left", "right")) == sh["best"]["columns_in_sheep"]
    text = (DIVE / "eye" / "dream_template.html").read_text()
    assert "fifteen" in text and "FRAME_MS=40" in text and "predicts a fast transmitter" in text and "Much the same columns lit on a second try" in text


def test_the_dream_page_steps_and_turns_as_the_tested_pages_do():
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node on this machine")
    old = (DIVE / "eye" / "doom_template.html").read_text().splitlines()
    for name in ("dream_template.html", "dream.html"):
        page = (DIVE / "eye" / name).read_text().splitlines()
        assert next(x for x in page if x.startswith("function turn(yaw,pitch)")) == next(x for x in old if x.startswith("function turn(yaw,pitch)")), name
        line = next(x for x in page if x.startswith("function advance(ms)"))
        script = ("var t=0,owed=0,N=250,FRAME_MS=40;" + line + "for(var i=0;i<60;i++)advance(1000/60);var a=t;t=248;owed=0;advance(40);advance(40);advance(40);"
                  "console.log(JSON.stringify([a,t,advance(5000)]))")
        assert json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout) == [25, 1, 8], name   # 25 frames a second; off the end, round again
        loop = next(x for x in page if x.startswith("function frame(now)")) + next(x for x in page if x.strip().startswith("if(spin&&ready)"))
        strict = ("'use strict';var t=0,owed=0,last=0,N=250,FRAME_MS=40,playing=true,ready=true,spin=true,yaw=0,drawn=0;function draw(){drawn++}function requestAnimationFrame(){}" +
                  line + loop + "for(var i=1;i<=60;i++)frame(i*1000/60);console.log(JSON.stringify([t,drawn,yaw>0,typeof moved]))")
        assert json.loads(subprocess.run([node, "-e", strict], capture_output=True, text=True, check=True).stdout) == [25, 60, True, "undefined"], name
        brain = "".join(next(x for x in page if x.startswith(s)) for s in ("function lightBrain(tick)", "function brainTo(x)"))
        show = ("var cur={start:new Uint32Array([0,1,1,3]),who:new Uint32Array([2,0,3])},lit=new Float32Array(4),brainAt=-1,out=[];" + brain +
                "[0,1,2].forEach(function(x){brainTo(x);out.push(Array.from(lit).map(function(v){return Math.round(v*1e3)/1e3}))});console.log(JSON.stringify(out))")
        got = json.loads(subprocess.run([node, "-e", show], capture_output=True, text=True, check=True).stdout)
        assert got == [[0, 0, 1, 0], [0, 0, 0.6, 0], [1, 0, 0.36, 1]], name
