"""The replay viewer's recordings are scored sessions, tic for tic, and the builder lines spikes up exactly."""

import base64
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

DIVE = Path(__file__).resolve().parents[2] / "dives" / "2026-dishbrain-pong"
VIEWER = DIVE / "viewer"
SHOWN = ("culture.straight.stim.s201", "culture.straight.frozen.s201", "worm.straight.stim.s201")
# not registered sessions: the head-sensor worm of the confirming run (README amendment A2), learning off and on
TINKERED = ("worm.headsensors.frozen.s9700", "worm.headsensors.stim.s9700")

try:                                   # read as the module loads, as tests/pong/test_pong_explore.py does: the wiring table is in the archive
    from dives.pong import explore as _explore
    WORM_NAMES = _explore.worm_names()
except Exception:
    WORM_NAMES = None

_spec = importlib.util.spec_from_file_location("pong_make_data", VIEWER / "build" / "make_data.py")
make_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_data)


def _recording(name):
    text = (VIEWER / "data" / f"{name}.js").read_text()
    return json.loads(text[text.index("]=") + 2: text.rindex(";")])


def _array(d, key, dtype):
    return np.frombuffer(gzip.decompress(base64.b64decode(d[key])), dtype=dtype)


def _scored():
    rows = [json.loads(line) for line in (DIVE / "findings" / "data" / "sessions_pass2.jsonl").open()]
    return {f"{r['brain']}.{r['config']}.{r['condition']}.s{r['seed']}": r for r in rows}


def test_every_recording_and_manifest_entry_says_which_session_it_is():
    text = (VIEWER / "data" / "manifest.js").read_text()
    for m in json.loads(text[text.index("["): text.rindex("]") + 1]):
        d = _recording(m["name"])
        assert d["name"] == m["name"] == f"{d['brain']}.{d['config']}.{d['condition']}.s{d['seed']}"
        assert all(d[k] == v for k, v in m.items()), m["name"]
        assert f'window.PONG["{m["name"]}"]=' in (VIEWER / "data" / f"{m['name']}.js").read_text()[:120]


_RACE = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8'), order=process.argv[2];
const rec=(name,cond)=>({name:name,tics:2,shown:1,neurons:1,brain:'worm',condition:cond,seed:1,hits:0,misses:0});
const store={a:rec('a','stim'),b:Object.assign(rec('b','frozen'),{body:{junctions:[]}})};
global.window={PONG:order==='scripts'?{}:{a:store.a,b:store.b}};
const buttons=['a','b'].map(name=>({dataset:{name},setAttribute(k,v){this[k]=v}}));
const nodes={};
global.document={querySelectorAll:()=>buttons};
global.$=id=>nodes[id]||(nodes[id]={});
global.LABEL={};global.COND={};
global.S=null;global.playing=false;global.glow=null;global.t=0;global.played=0;global.applied=0;global.shownT=-1;global.wires=null;
for(const k of ['back','belly','bend']) global[k]=new Float32Array(24);
global.drawTimeline=()=>{};global.render=()=>{};let recalls=0;global.recall=()=>{recalls++};
/* the first choice's work is held back until the second choice is on screen: its arrays, or its script */
let release;const gate=new Promise(r=>release=r);let calls=0;
global.unpack=(x,Type)=>(order==='arrays'&&++calls<=10?gate:Promise.resolve()).then(()=>new Type(2));
global.loadScript=src=>{const n=src.slice(5,-3);return (n==='a'?gate:Promise.resolve()).then(()=>{window.PONG[n]=store[n]})};
const src=html.slice(html.indexOf('var asked=0;'),html.indexOf('function stimNow(i){'));
if(src.indexOf('function open(name)')<0) throw new Error('open() not found');
vm.runInThisContext(src);
(async()=>{const at=[];const first=open('a');at.push(recalls);const second=open('b');at.push(recalls);const b=await second;at.push(recalls);release();const a=await first;at.push(recalls);
const hiddenForWorm=nodes.letout.hidden; if(order!=='scripts'){await open('a')} const hiddenForCulture=order==='scripts'?true:nodes.letout.hidden; if(order!=='scripts'){await open('b')}
console.log(JSON.stringify({selected:buttons.find(b=>b['aria-pressed']).dataset.name,displayed:S.d.name,first_shown:a,second_shown:b,recalls:at,settled:settled,asked:asked,button_hidden:hiddenForWorm,button_hidden_for_culture:hiddenForCulture}))})();
"""


@pytest.mark.parametrize("order", ["arrays", "scripts"])
def test_the_page_drops_a_load_that_finishes_after_a_later_choice(order):
    """Choose one session, then another before the first has loaded (its arrays, or its script not yet
    fetched): the first must not replace the second, and must say it was not shown, so that the page's
    start-up seek does not move the second. A loose worm is called back at once on each choice, and again
    when the chosen session goes on screen (it could not be let out in between: see the crawl tests), but
    not by the load that was dropped. The session shown, a worm, offers the button that lets it out."""
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not on this machine")
    out = subprocess.run([node, "-e", _RACE, "--", str(VIEWER / "index.html"), order], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == {"selected": "b", "displayed": "b", "first_shown": False, "second_shown": True,
                                      "recalls": [1, 2, 3, 3], "settled": 4 if order == "arrays" else 2, "asked": 4 if order == "arrays" else 2,
                                      "button_hidden": False, "button_hidden_for_culture": True}


def test_the_start_up_seek_runs_only_for_the_load_that_was_shown():
    """The page's own start-up callback, run on a dropped load and on a shown one, with ?t=7 in the address."""
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not on this machine")
    script = r"""
const html=require('fs').readFileSync(process.argv[1],'utf8');
const from=html.indexOf('open(first()).then(')+'open(first()).then('.length, to=html.indexOf(');\nwindow.addEventListener(\'hashchange\'');
if(from<20||to<from) throw new Error('start-up callback not found');
global.location={search:'?t=7'};
const sought=[];global.seek=x=>sought.push(x);
const after=eval('('+html.slice(from,to)+')');
after(false);const dropped=sought.slice();
after(true);
console.log(JSON.stringify({dropped:dropped,shown:sought}));
"""
    out = subprocess.run([node, "-e", script, "--", str(VIEWER / "index.html")], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == {"dropped": [], "shown": [7]}


def test_the_manifest_lists_the_recordings_shown():
    text = (VIEWER / "data" / "manifest.js").read_text()
    manifest = json.loads(text[text.index("["): text.rindex("]") + 1])
    assert [m["name"] for m in manifest] == list(SHOWN) + list(TINKERED)
    assert [m.get("source") for m in manifest] == [None] * 3 + ["confirm"] * 2


@pytest.mark.parametrize("name", SHOWN)
def test_a_recording_is_its_scored_session_tic_for_tic(name):
    d, row = _recording(name), _scored()[name]
    event = _array(d, "event", "u1")
    assert len(event) == d["tics"] == row["tics"]
    hit_tics = (np.flatnonzero(event == 1) + 1).tolist()
    assert hit_tics == row["hit_tics"]
    rallies, hits = [], 0
    for tic, e in enumerate(event, start=1):
        if e == 1:
            hits += 1
        elif e == 2:
            rallies.append([tic, hits])
            hits = 0
    assert rallies == row["rallies"]
    for side in ("up", "down"):
        counts = _array(d, side, "u1")
        capped = int((counts == 255).sum())          # a trace holds at most 255 spikes a tic; a burst can pass it
        short = row[f"spikes_{side}"] - int(counts.sum())
        assert short == 0 if not capped else 0 <= short and capped < 50, (side, short, capped)


@pytest.mark.parametrize("name", SHOWN)
def test_a_recording_holds_a_spike_list_for_every_tic_and_only_drawn_neurons(name):
    d = _recording(name)
    count, who = _array(d, "spike_count", "<u2"), _array(d, "spike_who", "<u2")
    assert len(count) == d["tics"] and int(count.sum()) == len(who) == d["spikes_shown"] <= d["spikes_all"]
    assert who.max() < d["shown"] == len(d["x"]) == len(d["y"]) == len(d["role"]) == len(d["site"])
    assert set(d["role"]) == {0, 1, 2, 3}


def test_spikes_are_lined_up_by_the_paddles_own_counts_or_not_at_all():
    rng = np.random.default_rng(0)
    tics, start = 500, 201
    who = rng.integers(0, 10, 4000)
    frames = np.sort(rng.integers(0, (tics + start) * 250, 4000))
    up, down = np.array([0, 1]), np.array([2, 3])
    tic = frames // 250 - start
    inside = (tic >= 0) & (tic < tics)
    want_up = np.bincount(tic[inside & np.isin(who, up)], minlength=tics)
    want_down = np.bincount(tic[inside & np.isin(who, down)], minlength=tics)
    assert np.array_equal(make_data.line_up(frames, who, up, down, want_up, want_down), tic)
    burst = np.concatenate([frames, np.full(300, (start + 40) * 250 + 7)])     # 300 "up" spikes in one tic
    burst_who = np.concatenate([who, np.zeros(300, dtype=who.dtype)])
    capped = want_up.copy()
    capped[40] = 255                                                           # the trace stops counting at 255
    assert make_data.line_up(burst, burst_who, up, down, capped, want_down)[-1] == 40
    wrong = want_up.copy()
    wrong[250] += 1
    with pytest.raises(ValueError):
        make_data.line_up(frames, who, up, down, wrong, want_down)


def _worm_names():
    table = (VIEWER / "build" / "worm_soma.csv").read_text().splitlines()
    return [line.split(",")[0] for line in table if line and not line.startswith(("#", "name"))]


def test_the_worm_is_drawn_from_published_positions_and_to_scale_along_its_body():
    names = _worm_names()
    assert len(names) == 303                 # 302 neurons and CANL/CANR counted as the file has them
    s, across = make_data.worm_body(names)
    at = dict(zip(names, zip(s, across)))
    assert 0 < s.min() and s.max() < 1 and abs(across).max() <= 1
    # nose sensors sit ahead of the nerve ring's command cells, which sit ahead of the tail's
    assert at["IL1L"][0] < at["AVAL"][0] < at["VA6"][0] < at["PLML"][0]
    assert np.mean(s < 0.2) > 0.5            # most of a worm's neurons are in its head: no stretching
    assert at["VA6"][1] < 0 and at["DB3"][1] < 0          # the cord's cell bodies are on the belly side
    assert at["RID"][1] > at["AIYL"][1]                   # back above belly in the head
    xy = make_data.worm_shape(names)
    assert xy.min() > 0 and xy.max() < 1 and np.ptp(xy[:, 1]) < 0.08      # a slender animal
    assert float(make_data.half_width(0.5)) == pytest.approx(0.035) and make_data.half_width(0.99) < 0.01


def test_the_wriggle_goes_through_the_published_junctions_onto_muscle():
    names = _worm_names()
    index = {n: i for i, n in enumerate(names)}
    j = make_data.junctions(names)
    by = {}
    for neuron, row, back, belly in j:
        assert 0 <= row < 24
        by.setdefault(names[neuron], []).append((row, back, belly))
    assert all(back > 0 and belly == 0 for _, back, belly in by["DB3"])       # excites the back's muscles
    assert all(belly > 0 and back == 0 for _, back, belly in by["VB8"])       # ... the belly's
    assert all(back < 0 and belly == 0 for _, back, belly in by["DD2"])       # GABA: relaxes the back's
    assert all(belly < 0 and back == 0 for _, back, belly in by["VD4"])
    assert "AVAL" not in by and "ASHL" not in by and index["AVAL"] >= 0       # no junction, no pull
    assert min(r for r, _, _ in by["RMDDL"]) < 6 < 12 < min(r for r, _, _ in by["DB7"])   # head, and far down the body
    assert 80 < len(by) < 130


def test_the_worm_recording_carries_what_the_page_needs_to_bend_it():
    d = _recording("worm.straight.stim.s201")
    body = d["body"]
    assert len(body["s"]) == len(body["across"]) == d["shown"] == 299 and body["rows"] == 24
    assert len(body["junctions"]) > 250 and all(0 <= j[0] < 299 and 0 <= j[1] < 24 for j in body["junctions"])
    assert "body" not in _recording("culture.straight.stim.s201")


def test_the_worms_motor_spikes_sit_on_the_tics_the_paddle_counted_them():
    """Every worm neuron is in the recording, so the spikes of its "up" and "down" neurons, tic by tic, must
    be the counts the game moved the paddle by: a recording with its spikes on the wrong tics fails here."""
    d = _recording("worm.straight.stim.s201")
    count, who = _array(d, "spike_count", "<u2"), _array(d, "spike_who", "<u2")
    tic = np.repeat(np.arange(d["tics"]), count)
    role = np.array(d["role"])
    for side, code in (("up", 2), ("down", 3)):
        mine = np.bincount(tic[role[who] == code], minlength=d["tics"])
        assert np.array_equal(np.minimum(mine, 255), _array(d, side, "u1")), side
    assert int((role == 2).sum()) == int((role == 3).sum()) == 4


@pytest.mark.parametrize("name", SHOWN)
def test_a_recording_shows_the_random_pulses_the_session_sent(name):
    d, row = _recording(name), _scored()[name]
    mask, event = _array(d, "random_sites", "u1"), _array(d, "event", "u1")
    assert len(mask) == d["tics"] and mask.any()
    # full feedback: random pulses only in the four seconds from a miss, and about 160 a miss
    since = np.full(d["tics"], 10**6)
    last = -10**6
    for i, e in enumerate(event):
        if e == 2:
            last = i
        since[i] = i - last
    assert not mask[since >= 400].any()
    per_miss = int(np.unpackbits(mask).sum()) / row["misses"]
    assert 140 < per_miss < 180
    trace = np.column_stack([np.zeros((d["tics"], 5), int), _array(d, "stim_site", "i1"), event])
    assert make_data.pulses_in(trace, mask, d["condition"]) == row["pulses"]
    # and on the sites the session drew, tic by tic
    assert np.array_equal(mask, make_data.random_sites(event, d["condition"], d["seed"]))


@pytest.mark.parametrize("name", TINKERED)
def test_the_head_sensor_worms_recording_is_its_stored_confirming_session(name):
    d = _recording(name)
    rows = [json.loads(line) for line in (DIVE / "findings" / "data" / "confirm_a2.jsonl").open()]
    (row,) = [r for r in rows if r["variant"] == "dv_fast" and r["played_as"] == "stim" and r["seed"] == 9700
              and r["condition"] == d["condition"]]
    assert d["label"] == "Worm, wired by its head sensors" and d["source"] == "confirm" and d["tics"] == row["tics"] == 120_000
    assert d["seed"] == row["seed"] == 9700 and d["config"] == "headsensors" and d["brain"] == "worm"
    assert d["name"] == name == f"worm.headsensors.{d['condition']}.s{d['seed']}"
    event = _array(d, "event", "u1")
    assert (np.flatnonzero(event == 1) + 1).tolist() == row["hit_tics"] and d["hits"] == row["hits"] and d["misses"] == row["misses"]
    assert [[t + 1, 0] for t in np.flatnonzero(event == 2)] == [[t, 0] for t, _ in row["rallies"]]
    count, who = _array(d, "spike_count", "<u2"), _array(d, "spike_who", "<u2")
    assert int(count.sum()) == len(who) == d["spikes_all"] and d["shown"] == d["neurons"] == 299
    tic, role, site = np.repeat(np.arange(d["tics"]), count), np.array(d["role"]), np.array(d["site"])
    for side, code in (("up", 2), ("down", 3)):                       # the motor neurons' spikes are the paddle's counts
        mine = np.bincount(tic[role[who] == code], minlength=d["tics"])
        assert np.array_equal(np.minimum(mine, 255), _array(d, side, "u1")) and int(mine.sum()) == row[f"spikes_{side}"]
    assert int((role == 2).sum()) == int((role == 3).sum()) == 4 and int((role == 1).sum()) == 14
    assert set(site[role == 1]) == {2, 4, 7}                           # six sensors a side and the two that say "stay"
    mask = _array(d, "random_sites", "u1")
    ball = int((_array(d, "stim_site", "i1") >= 0).sum())
    assert ball + int(np.unpackbits(mask).sum()) + 80 * row["hits"] == row["pulses"] and len(d["body"]["junctions"]) > 250
    assert np.array_equal(mask, make_data.random_sites(event, "stim", 9700))      # on the sites the session drew, tic by tic
    # the wiring drawn is the registered confirming wiring, not the crossed one
    if WORM_NAMES is None:
        pytest.skip("the worm wiring table is not on this machine")
    names = WORM_NAMES
    cells = lambda where: sorted(names[i] for i in np.flatnonzero(where))
    assert cells((role == 1) & (site == 7)) == ["CEPVL", "CEPVR", "IL1VL", "IL1VR", "OLQDL", "OLQDR"]      # ball above: "up"
    assert cells((role == 1) & (site == 2)) == ["CEPDL", "CEPDR", "IL1DL", "IL1DR", "OLQVL", "OLQVR"]
    assert cells((role == 1) & (site == 4)) == ["ASJL", "ASJR"]
    assert cells(role == 2) == ["RMDDL", "RMDDR", "SMDDL", "SMDDR"] and cells(role == 3) == ["RMDVL", "RMDVR", "SMDVL", "SMDVR"]
    assert json.loads(row["spec"])["sites"][7] == ["IL1V", "CEPV", "OLQD"] and row["variant"] == "dv_fast"


def test_learning_is_what_tells_the_two_head_sensor_recordings_apart():
    off, on = (_recording(n) for n in TINKERED)
    assert off["condition"] == "frozen" and on["condition"] == "stim" and off["seed"] == on["seed"]
    rate = lambda d: d["hits"] / (d["hits"] + d["misses"])
    assert rate(on) > rate(off) + 0.2
