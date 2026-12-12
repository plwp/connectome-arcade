"""The replay viewer's games are the scored third-run games, tic for tic, and the page draws the decoder's
own counts and describes the third run."""

import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

DIVE = Path(__file__).resolve().parents[2] / "dives" / "2026-fly-connectome-doom"
VIEWER = DIVE / "viewer"
ARMS, FLY_ARMS, SEEDS = ("fly", "fly_lateral", "reflex"), ("fly", "fly_lateral"), (25, 29)
KEYS = [f"{arm}_{seed}" for arm in ARMS for seed in SEEDS]
FLY_KEYS = [f"{arm}_{seed}" for arm in FLY_ARMS for seed in SEEDS]


def _manifest():
    text = (VIEWER / "data" / "manifest.js").read_text()
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def _game(key):
    text = (VIEWER / "data" / f"{key}.js").read_text()
    return json.loads(text[text.index("]=") + 2: text.rindex(";")])


def _scored():
    rows = [json.loads(line) for line in (DIVE / "findings" / "data" / "episodes_published.jsonl").open()]
    return {(r["arm"], r["seed"]): r for r in rows}


def test_manifest_lists_the_six_games_with_their_scored_lengths():
    scored, episodes = _scored(), _manifest()["episodes"]
    assert sorted(e["key"] for e in episodes) == sorted(KEYS)
    for e in episodes:
        assert e["key"] == f"{e['arm']}_{e['seed']}"
        assert e["n"] == e["first"] == scored[(e["arm"], e["seed"])]["survived"], e["key"]
        assert e["same_row"] is True, e["key"]


@pytest.mark.parametrize("key", KEYS)
def test_recorded_steps_are_the_scored_row(key):
    d = _game(key)
    assert d["key"] == key == f"{d['arm']}_{d['seed']}"
    assert f"window.FLYDATA[{json.dumps(key)}]=" in (VIEWER / "data" / f"{key}.js").read_text()
    row = _scored()[(d["arm"], d["seed"])]
    assert d["row"] == row and d["n"] == row["survived"]
    assert len(d["act"]) == len(d["health"]) == len(d["px"]) == len(d["balls"]) == d["n"]
    assert {"left": d["act"].count(-1), "stay": d["act"].count(0), "right": d["act"].count(1)} == {
        k: row[k] for k in ("left", "stay", "right")}


@pytest.mark.parametrize("key", FLY_KEYS)
def test_recorded_decoder_counts_give_the_recorded_steps(key):
    d = _game(key)
    assert sum(d["sL"]) + sum(d["sR"]) == d["row"]["pulses"]
    assert (sum(d["dL"]), sum(d["dR"])) == (d["row"]["spikes_left"], d["row"]["spikes_right"])
    for i in range(d["n"]):
        lo = max(0, i - 3)
        total = sum(d["dR"][lo:i + 1]) - sum(d["dL"][lo:i + 1])
        assert total == d["total"][i], (key, i)
        assert d["act"][i] == (total > 0) - (total < 0), (key, i)


@pytest.mark.parametrize("key", KEYS)
def test_every_frame_sheet_is_there(key):
    d = _game(key)
    assert d["sheets"] == [f"{key}_{k}.webp" for k in range((d["n"] + 99) // 100)]
    image = pytest.importorskip("PIL.Image")
    for k, name in enumerate(d["sheets"]):
        with image.open(VIEWER / "data" / name) as im:
            frames = min(100, d["n"] - 100 * k)
            assert im.size == (3200, 240 * ((frames + 9) // 10)), name
            dark, bright = im.convert("L").getextrema()
            assert dark < 60 and bright > 150, name      # a game frame, not a blank sheet


def test_never_moves_bars_are_the_scored_values():
    scored = _scored()
    assert _manifest()["still_first"] == {str(s): scored[("still", s)]["survived"] for s in SEEDS}
    page = (VIEWER / "index.html").read_text()
    assert "var still = M.still_first[S.seed]" in page
    assert "style=\"width:' + (100 * still / mx).toFixed(1) + '%\"></i></span><span class=\"val\">' + still + ' tics" in page


def test_page_describes_the_third_run():
    page = (VIEWER / "index.html").read_text()
    assert "first run" not in page and "17%" not in page
    assert "8 December 2026" in page and "published rules" in page
    m = _manifest()
    assert (m["n_model"], m["n_dna02"]) == (138639, 2) and "model of 138,639 neurons" in page
    flags = {k: base64.b64decode(m[k]) for k in ("active", "group", "side")}
    assert {len(v) for v in flags.values()} == {m["n_drawn"]} and len(base64.b64decode(m["pos"])) == 6 * m["n_drawn"]
    assert sum(flags["active"]) == m["n_active"]
    assert (flags["group"].count(1), flags["group"].count(2)) == (m["n_loom"], m["n_dna02"])
    # drawn: every neuron in a named group or that fired, and a fixed number of the rest, which never fired
    assert m["n_drawn"] == m["n_silent"] + sum(1 for g, a in zip(flags["group"], flags["active"]) if g or a) < 25000
    faint = sum(1 for g, a in zip(flags["group"], flags["active"]) if g == 0 and not a)
    assert m["n_silent"] == faint == 20000 and m["n_rest"] == 135938 and m["n_special"] == sum(1 for g in flags["group"] if g) == 1613
    assert "and a random ' + M.n_silent" in page and "of the other ' + M.n_rest" in page and "Not every neuron is drawn" in page
    places = np.frombuffer(base64.b64decode(m["pos"]), "<i2").reshape(-1, 3)
    assert len(np.unique(places, axis=0)) > 0.99 * m["n_drawn"] and np.abs(places.astype(float).mean(axis=0)).max() < 400          # each at its own place, about their middle
    rows = [r for r in _scored().values() if r["arm"] == "fly"]
    share = sum(r["left"] + r["right"] for r in rows) / sum(r["survived"] for r in rows)
    assert f"stepped on about {round(share * 100)}% of tics" in page


@pytest.mark.parametrize("key", FLY_KEYS)
def test_page_steering_meter_shows_the_decoders_window(key):
    """Run the page's own prep() under node: the meter at a tic is the count the recorded step was decided from."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = r"""
const fs=require('fs'),vm=require('vm'),v=process.argv[1]+'/',key=process.argv[2];
global.window={}; global.Image=class {};
for (const f of ['manifest',key]) vm.runInThisContext(fs.readFileSync(v+'data/'+f+'.js','utf8'));
var M=window.FLYMANIFEST,eps={},S={};
const h=fs.readFileSync(v+'index.html','utf8');
vm.runInThisContext(h.slice(h.indexOf('function b64('),h.indexOf('function secs(')));
vm.runInThisContext(h.slice(h.indexOf('function prep('),h.indexOf('function choose(')));
const e=prep(key);
console.log(JSON.stringify({wL:Array.from(e.wL),wR:Array.from(e.wR),dL:Array.from(e.dL),dR:Array.from(e.dR),count:Array.from(e.count)}));
"""
    out = subprocess.run([node, "-e", script, str(VIEWER), key], capture_output=True, text=True, check=True).stdout
    meter, d = json.loads(out), _game(key)
    assert len(meter["wL"]) == d["n"]
    for i in range(d["n"]):
        lo = max(0, i - 3)
        assert (meter["wL"][i], meter["wR"][i]) == (sum(d["dL"][lo:i + 1]), sum(d["dR"][lo:i + 1])), (key, i)
        assert meter["wR"][i] - meter["wL"][i] == d["total"][i], (key, i)
    # the dots: a spike is drawn on the frame it answers, one tic before the loop read it
    assert meter["dL"][:-1] == d["dL"][1:] and meter["dR"][:-1] == d["dR"][1:]
    assert sum(meter["count"]) == d["n_spikes"]
