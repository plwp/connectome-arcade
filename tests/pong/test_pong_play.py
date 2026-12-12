"""The page on which a person plays the worm: its engine against the Python model and game, and its rules."""

import base64
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

PLAY = Path(__file__).resolve().parents[2] / "dives" / "2026-dishbrain-pong" / "play"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="no node on this machine")

PRELUDE = """
const W = require(process.argv[1]);
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const f32 = t => new Float32Array(Uint8Array.from(Buffer.from(t, 'base64')).buffer);
const net = d => new W.Net({n: d.n, indptr: d.indptr, post: d.post, w: f32(d.w), c: f32(d.c), delay: d.delay, refractory: d.refractory, kick: d.kick});
const out = x => console.log(JSON.stringify(x));
"""


def node(script: str, payload=None):
    done = subprocess.run([NODE, "-e", PRELUDE + script, str(PLAY / "engine.js")], input=json.dumps(payload), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _build():
    spec = importlib.util.spec_from_file_location("pong_play_build", PLAY / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def worm():
    pytest.importorskip("numba")
    try:
        from dives.spiking import wormdata
        wormdata.load()
    except Exception:                     # the worm's wiring table lives in the archive, outside git
        pytest.skip("the worm wiring table is not on this machine")
    B = _build()
    d = B.wiring()
    return B, d, dict(n=d["n"], indptr=d["indptr"], post=d["post"], w=d["w"]["wired"], c=d["c"], delay=d["delay"],
                      refractory=d["refractory"], kick=d["kick"])


# ---- the rules of the two-paddle game: no worm needed -------------------------------------------

GAME = """
const serves = input.serves.slice();
const g = new W.Game({human: input.human, pause: input.pause, spin: input.spin, serveTo: input.serveTo, serve: () => serves.shift()});
const rows = [];
for (const [kick, top] of input.steps) { const e = g.step(kick, top); rows.push([e, g.x, g.y, g.dx, g.dy, g.paddle, g.human, g.holdTics, g.score.worm, g.score.human]); }
out(rows);
"""


def game(steps, serves, human=60, pause=5, spin=1, serve_to="loser"):
    return node(GAME, dict(steps=steps, serves=serves, human=human, pause=pause, spin=spin, serveTo=serve_to))


def test_a_ball_past_the_person_s_paddle_is_the_worm_s_point_and_the_next_serve_goes_to_the_person():
    # served level from the middle (y = 300) towards the person, whose paddle (60 tall) is held at the top
    rows = game([[3, 0]] + [[0, 0]] * 159, serves=[0.0, 1.0])              # the worm's paddle is given a push at the start
    events = [r[0] for r in rows]
    assert rows[148][5] == pytest.approx(175 + 3 * (1 - 0.9 ** 149) / 0.1) and [r[5] for r in rows[149:]] == [175] * 11   # put back, and at rest
    assert events[:149] == [None] * 149 and events[149] == "out"            # 300 units at 2 a tic: the 150th tic
    e, x, y, dx, dy, paddle, human, hold, worm, you = rows[149]
    assert (x, y, dx, dy, hold, worm, you) == (300, 300, 2, 1.0, 5, 1, 0)   # served again, towards the loser, and a pause
    assert [r[7] for r in rows[150:156]] == [4, 3, 2, 1, 0, 0] and [r[1] for r in rows[149:156]] == [300] * 6 + [302]
    assert rows[155][2] == 301.0 and rows[0][6] == 0 and rows[0][5] == 178  # the worm's paddle starts in the middle, 175, and was pushed 3


def test_the_person_s_paddle_returns_the_ball_and_bends_it_by_where_they_meet():
    def after(top, dy=0.0, spin=1, human=60):
        rows = game([[0, top]] * 150, serves=[dy], spin=spin, human=human)
        return rows[149][0], rows[149][1], rows[149][3], rows[149][4]
    assert after(270) == ("return", 600, -2, 0.0)                           # met in the middle: straight back
    assert after(300) == ("return", 600, -2, -2.0)                          # at the paddle's top edge: a full serve's angle upward
    assert after(240) == ("return", 600, -2, 2.0)                           # at its bottom edge: downward
    assert after(285) == ("return", 600, -2, -1.0)
    assert after(285, spin=0.5) == ("return", 600, -2, -0.5) and after(285, spin=0) == ("return", 600, -2, 0.0)
    assert after(239.9)[0] == "out" and after(300.1)[0] == "out"            # a hair off either edge
    assert after(175, human=250) == ("return", 600, -2, 0.0) and after(60, human=250)[3] == pytest.approx(1.84)
    # a ball already at an angle is never bent past a serve's steepest: served at 1.5, met low on the paddle
    event, _, _, dy = after(150 * 1.5 + 300 - 60 + 3, dy=1.5)
    assert event == "return" and dy == 2.0
    # a ball a unit past a side wall as it reaches the person's wall is judged where the wall is
    rows = game([[0, 0]] * 150, serves=[-2.0], human=60, spin=0)             # 150 tics at -2: it turns at y = 0 on the last
    assert (rows[148][2], rows[149][0], rows[149][2]) == (2, "return", 0)
    rows = game([[0, 0]] * 151, serves=[-2.0 - 1 / 150], human=60, spin=0)   # a hair steeper: a unit out as it arrives
    assert rows[149][2] == pytest.approx(-1) and rows[149][2] < 0 and rows[149][0] == "return"
    assert rows[149][4] == pytest.approx(2 + 1 / 150) and rows[150][2] == pytest.approx(1 + 1 / 150)       # and it has turned back in
    # in a corner the paddle's bend can point the ball out of the court again: it still comes back in.
    # A level serve met a little off the paddle's middle, the worm's return, then the ball met in the top corner
    steps = [[3 if t == 0 else 0, 270 - (300.5 / 590) * 15 if t < 150 else 540] for t in range(760)]
    rows = game(steps, serves=[0.0], human=60, spin=1)
    assert {k: r[0] for k, r in enumerate(rows) if r[0]} == {149: "return", 444: "hit", 739: "return"}
    assert rows[739][2] == pytest.approx(600.5) and rows[739][4] == pytest.approx(1.4907, abs=1e-4)        # half a unit out, and bent outward
    assert rows[740][2] == pytest.approx(601.9907, abs=1e-4) and rows[740][4] == pytest.approx(-1.4907, abs=1e-4)
    assert [r[2] < q[2] for q, r in zip(rows[740:745], rows[741:746])] == [True] * 5 and rows[742][2] < 600 and rows[759][2] < 575
    # the paddle is kept in the court
    rows = game([[0, -50], [0, 900]], serves=[0.0])
    assert [r[6] for r in rows] == [0, 540]


def test_the_worm_s_side_is_the_registered_game_and_its_miss_is_the_person_s_point():
    # the person returns everything (a paddle the whole wall, no bend); the worm's paddle is never kicked
    steps = [[0, 0]] * 700
    rows = game(steps, serves=[0.0, 2.0, -1.0], human=600, spin=0, pause=7)
    events = {k: r[0] for k, r in enumerate(rows) if r[0]}
    assert events == {149: "return", 444: "hit"}                             # one hit, judged once
    assert rows[445][1] == 12 and rows[445][3] == 2 and rows[446][1] == 14   # it leaves from the paddle's face, ten units off the wall
    assert [r[1] for r in rows[447:450]] == [16, 18, 20] and rows[699][1] == 12 + 2 * 254
    # a kicked paddle keeps nine tenths of its speed a tic and loses it at the wall
    rows = game([[5, 0], [0, 0], [0, 0]] + [[0, 0]] * 60, serves=[0.0], human=600, spin=0)
    assert [r[5] for r in rows[:3]] == [180, 184.5, 188.55] and rows[62][5] == pytest.approx(175 + 5 * (1 - 0.9 ** 63) / 0.1)
    rows = game([[400, 0], [0, 0], [-1, 0]], serves=[0.0], human=600, spin=0)
    assert [r[5] for r in rows] == [350, 350, 349]                           # stopped dead at the wall: one small kick brings it off
    # the worm's paddle pushed to the top wall: the level ball passes under it. The miss shows a tic late, as in the registered game
    steps = [[-400, 0]] + [[0, 0]] * 460
    rows = game(steps, serves=[0.0, 0.5], human=600, spin=0, pause=7)
    events = {k: r[0] for k, r in enumerate(rows) if r[0]}
    assert events == {149: "return", 449: "miss"}
    e, x, y, dx, dy, paddle, human, hold, worm, you = rows[450]
    assert (x, y, dx, dy, paddle, hold, worm, you) == (298, 300.5, -2, 0.5, 175, 7, 0, 1)      # served to the worm, moved once, then the pause
    far = game(steps, serves=[0.0, 0.5], human=600, spin=0, pause=7, serve_to="far")
    assert far[450][3] == 2 and far[450][1] == 302                           # the registered game always serves away from the worm


def test_the_place_and_the_rate_the_worm_is_told():
    got = node("out([input.places.map(p => W.siteOf(p[0], p[1])), input.xs.map(W.rateOf)]);",
               dict(places=[[0, 175], [300, 175], [299.9, 175], [600, 0], [0, 350], [450, 175], [374.9, 175], [375, 175]], xs=[600, 0, 300, -5, 700]))
    from dives.pong.session import rate_of, site_of
    assert got[0] == [site_of(y, p) for y, p in [[0, 175], [300, 175], [299.9, 175], [600, 0], [0, 350], [450, 175], [374.9, 175], [375, 175]]]
    assert got[0] == [0, 4, 3, 7, 0, 6, 4, 5] and got[1] == [rate_of(x) for x in [600, 0, 300, -5, 700]] == [4, 40, 22, 40, 4]


def test_the_worm_hears_the_ball_a_tick_late_nothing_in_a_pause_and_its_spikes_move_its_paddle():
    # three neurons by hand: a sensor that every site pulses, wired strongly to the "up" neuron; a "down" neuron nothing reaches
    f4 = lambda xs: base64.b64encode(np.array(xs, "<f4").tobytes()).decode()
    c = [-52.0, -52.0, -45.0, float(np.exp(-0.2 / 20)), float(np.exp(-0.2 / 5)),
         float(5 / (5 - 20) * (np.exp(-0.2 / 5) - np.exp(-0.2 / 20)))]
    model = dict(n=3, indptr=[0, 1, 1, 1], post=[1], w=f4([400.0]), c=f4(c), delay=9, refractory=11, kick=68.75)
    got = node("""
const m = new W.Match(net(input.model), {sites: [[0],[0],[0],[0],[0],[0],[0],[0]], up: [1], down: [2]},
                      {human: 60, pause: 30, spin: 0, serveTo: "loser", serve: () => 0});
const rows = [];
for (let t = 0; t < 260; t++) { const r = m.tic(0); rows.push([r.event, r.site, r.up, r.down, m.spikes.slice(), m.game.paddle, m.game.x]); }
out(rows);""", dict(model=model))
    from dives.pong.session import rate_of
    carry, due = 0.0, []
    for t in range(1, 150):                             # the ball leaves the middle at 2 a tic: x = 300 + 2t
        carry += rate_of(300 + 2 * t) / 100
        due.append(carry >= 1)
        carry -= due[-1]
    told = [r[1] >= 0 for r in got]
    assert told[:149] == due and sum(due) == 19 and got[149][0] == "out"
    assert told[149:179] == [False] * 30 and got[179][6] == 300 and got[180][6] == 302      # nothing in the pause; then a fresh count,
    carry, again = 0.0, []                              # which starts on the pause's last tick, as the registered session's does
    for t in range(0, 60):
        carry += rate_of(300 + 2 * t) / 100
        again.append(carry >= 1)
        carry -= again[-1]
    assert told[179:239] == again and again.index(True) == due.index(True)
    first = due.index(True)
    sites = [r[1] for r in got if r[1] >= 0]            # level with the paddle's middle at first; under it once the paddle has climbed
    assert sites[0] == sites[19] == 4 and min(sites) < 4 and sites == sorted(sites[:19], reverse=True) + sorted(sites[19:], reverse=True)
    assert got[first][4] == [] and got[first + 1][4] == [0, 1] and got[first + 1][2:4] == [1, 0]      # the pulse lands the tick after
    from dives.pong.session import Kick                 # the registered paddle drive: a spike kicks by 0.2 over its side's running rate
    kick, speed, paddle = Kick(), 0.0, 175.0
    for r in got[:149]:
        speed = 0.9 * speed + kick(r[2], r[3])
        paddle = min(max(paddle + speed, 0.0), 350.0)
        speed = 0.0 if paddle in (0.0, 350.0) else speed
        assert r[5] == paddle
    assert got[first][5] == 175 and got[first + 1][5] == pytest.approx(176, abs=0.01) and got[first + 2][5] == pytest.approx(176.9, abs=0.01)
    assert sum(r[2] for r in got[:150]) == 19 and sum(r[3] for r in got) == 0 and got[148][5] > 180 and got[150][5] == 175


def test_site_nought_is_heard_and_a_kick_in_the_refractory_period_is_not():
    f4 = lambda xs: base64.b64encode(np.array(xs, "<f4").tobytes()).decode()
    c = [-52.0, -52.0, -45.0, float(np.exp(-0.2 / 20)), float(np.exp(-0.2 / 5)),
         float(5 / (5 - 20) * (np.exp(-0.2 / 5) - np.exp(-0.2 / 20)))]
    model = dict(n=3, indptr=[0, 1, 1, 1], post=[1], w=f4([400.0]), c=f4(c), delay=9, refractory=11, kick=68.75)
    got = node("""
const m = new W.Match(net(input.model), {sites: [[0],[2],[2],[2],[2],[2],[2],[2]], up: [1], down: []},
                      {human: 600, pause: 30, spin: 0, serveTo: "loser", serve: () => -2});
const rows = [];
for (let t = 0; t < 150; t++) { const r = m.tic(0); rows.push([r.site, m.spikes.slice()]); }
const n = net(input.model), fired = [];
n.noRefractory([0]);
for (const cells of [[0, 2], [0, 2], [], [], [], [], [], [], [], [], [], [0, 2], [0, 2]]) { n.kick(cells); const o = []; n.run(1, o); fired.push(o); }
out([rows, fired, Array.from(m.net.rfc)]);""", dict(model=model))
    rows, fired, periods = got
    assert periods == [0, 11, 0]                        # the neurons the ball is pulsed into have no refractory period, as in the registered model
    nought = [k for k, r in enumerate(rows) if r[0] == 0]
    assert len(nought) >= 2 and all(rows[k + 1][1][:1] == [0] for k in nought if k + 1 < 150)       # the ball far below the paddle: site 0, heard
    assert all(r[1][:1] != [0] for k, r in enumerate(rows) if k == 0 or rows[k - 1][0] != 0)
    # a neuron told it has no refractory period fires at every kick; another is deaf for 11 steps after it fires
    assert fired[0] == [0, 2] and fired[1] == [0] and fired[11] == [0] and fired[12] == [0, 2] and all(set(x) <= {1} for x in fired[2:11])


def test_the_paddle_s_drive_is_the_registered_one():
    from dives.pong.session import Kick
    rng = np.random.default_rng(1)
    script = [[int(rng.integers(0, 3)), 0] for _ in range(300)] + [[0, 0]] * 2600 + [[1, 1], [0, 2], [3, 0]] + [[0, 0]] * 50 + [[0, 1]]
    kick = Kick()
    want = [kick(u, d) for u, d in script]
    got = node("const d = new W.Drive(); out(input.map(x => d.kick(x[0], x[1])));", script)
    assert got == want and len({round(x, 6) for x in want}) > 100
    quiet = [[0, 0]] * 2600 + [[1, 0], [0, 0], [0, 3]]              # the floor: one spike from a side gone silent kicks by ten, no more
    kick = Kick()
    want = [kick(u, d) for u, d in quiet]
    assert node("const d = new W.Drive(); out(input.map(x => d.kick(x[0], x[1])));", quiet) == want
    assert want[2600] == pytest.approx(0.2 / (0.999 * 0.02 + 0.001)) and 9.5 < want[2600] < 10 and want[2602] == pytest.approx(-0.6 / (0.999 * 0.02 + 0.003))


def test_the_body_s_muscles_are_the_replay_viewer_s():
    junctions = [[0, 0, 3, 0], [0, 1, 2, -1], [1, 1, 0, 4], [2, 5, -2, 0], [2, 5, 0, 1]]        # neuron, row, back, belly
    script = [[0], [], [0, 1], [], [], [2], [1, 1, 2], []] + [[]] * 30 + [[0] * 40]
    got = node("""
const m = new W.Muscles(4, 6, input.junctions), rows = [];
for (const spikes of input.script) { m.tic(spikes); rows.push([Array.from(m.back), Array.from(m.belly), [0, 1, 2, 3, 4, 5].map(g => m.want(g))]); }
m.rest(); rows.push([Array.from(m.back), Array.from(m.belly), []]);
out(rows);""", dict(junctions=junctions, script=script))
    back, belly = np.zeros(6, np.float32), np.zeros(6, np.float32)
    for spikes, (b, v, want) in zip(script, got):
        back *= np.float32(0.905)                       # fades a tic, then this tic's spikes
        belly *= np.float32(0.905)
        for n in spikes:
            for who, row, pull_back, pull_belly in junctions:
                if who == n:
                    back[row] += pull_back
                    belly[row] += pull_belly
        assert b == pytest.approx(back.tolist(), rel=1e-5, abs=1e-6) and v == pytest.approx(belly.tolist(), rel=1e-5, abs=1e-6)
        assert want == pytest.approx((0.3 * np.tanh((np.maximum(back, 0) - np.maximum(belly, 0)) / 150)).tolist(), rel=1e-4, abs=1e-7)
    assert got[0][0][:2] == [3, 2] and got[0][1][1] == -1 and got[5][0][5] == -2 and got[5][2][5] < 0 < got[0][2][0]      # a relaxed back bends towards the belly
    assert got[-2][2][0] == pytest.approx(0.3 * np.tanh(120 / 150), rel=1e-3) and got[-1][:2] == [[0] * 6, [0] * 6]


def test_the_clock_plays_the_game_at_its_own_pace_whatever_the_screen():
    got = node("""
const run = (hz, speed, secs) => { const p = new W.Pacer(12); let n = 0; for (let i = 0; i < hz * secs; i++) n += p.take(1000 / hz, speed); return n; };
const p = new W.Pacer(12); const stall = [p.take(5000, 1), p.take(10, 1), p.take(10, 1)];
p.take(9, 1); p.stop();
out([run(60, 1, 2), run(144, 1, 2), run(30, 2, 2), run(60, 3, 1), stall, p.take(9, 1), p.take(1, 1)]);""")
    assert got[:4] == [200, 200, 400, 300]             # a hundred tics a second of game time at 1x
    assert got[4] == [12, 1, 1] and got[5:] == [0, 1]   # a stall is dropped; stopping forgets what was owed


# ---- the engine against the Python model --------------------------------------------------------

def test_the_browser_s_network_fires_spike_for_spike_as_the_python_model(worm):
    B, d, model = worm
    from dives.pong import explore as X
    from dives.pong.session import CONDITIONS
    w = X.wire(B.variant(), 0, False, CONDITIONS["frozen"])
    rng = np.random.default_rng(3)
    script = [[int(s) for s in rng.choice(8, size=rng.integers(0, 3), replace=False)] for _ in range(400)]      # sites kicked before each tick
    want = []
    w.net.reset()
    for sites in script:
        for s in sites:
            w.net.kick(w.sites[s])
        want.append(w.net.run(X.STEPS_PER_TIC)[1].tolist())
    got = node("""
const n = net(input.model), all = [];
for (const s of input.roles.sites) n.noRefractory(s);
for (const sites of input.script) { for (const s of sites) n.kick(input.roles.sites[s]); const o = []; n.run(W.G.STEPS_PER_TIC, o); all.push(o); }
out(all);""", dict(model=model, roles=d["roles"], script=script))
    assert sum(map(len, want)) > 5000 and len({len(x) for x in want}) > 10
    assert got == want


def test_the_browser_s_match_is_the_python_session_tick_for_tick_when_the_far_wall_returns_everything(worm):
    B, d, model = worm
    from dives.pong import explore as X
    from dives.pong.game import SERVE_DY
    seed, tics = 9700, 30_000
    record = {}
    row = X.play(B.variant(), "silent", seed, tics=tics, listen=1.0, learning=False, record=record)
    serves = np.random.default_rng(seed)
    got = node("""
const serves = input.serves.slice();
const m = new W.Match(net(input.model), input.roles, {human: 600, pause: 821, spin: 0, serveTo: "far", serve: () => serves.shift()});
const rows = [];
for (let t = 0; t < input.tics; t++) { const r = m.tic(0); rows.push([m.game.x, m.game.y, m.game.paddle, r.up, r.down, r.site, {hit: 1, miss: 2}[r.event] || 0]); }
out([rows, m.game.score, serves.length]);""",
               dict(model=model, roles=d["roles"], tics=tics, serves=[float(serves.uniform(-SERVE_DY, SERVE_DY)) for _ in range(40)]))
    rows, score, left = got
    mine = np.array([[round(x), round(y), round(p), min(u, 255), min(dn, 255), s, e] for x, y, p, u, dn, s, e in rows], dtype=np.int16)
    assert (mine == record["trace"]).all()
    assert row["hits"] >= 10 and row["misses"] >= 5 and score == dict(worm=0, human=row["misses"]) and left == 40 - 1 - row["misses"]
    assert int((mine[:, 6] == 1).sum()) == row["hits"]


# ---- the page ------------------------------------------------------------------------------------

def _inside():
    template, page, engine = ((PLAY / n).read_text() for n in ("template.html", "index.html", "engine.js"))
    whole = template.replace("/*ENGINE*/", engine)
    head, tail = whole.split("/*DATA*/null")
    assert page.startswith(head) and page.endswith(tail)
    return json.loads(page[len(head):len(page) - len(tail)])


def test_the_committed_page_holds_the_worm_as_wired_and_as_it_was_after_its_session(worm):
    B, d, model = worm
    inside = _inside()
    assert inside["trial"] == B.trial(inside)
    for key, value in d.items():
        if key == "body":
            # the viewer's placing sorts cells along the worm with an unstable sort, and a cell's height is read off its
            # neighbours in that order: cells at the same point along the worm can land elsewhere across it on another
            # machine (the Mac runner moves a few). The drawing only; what is played does not use it.
            assert {k: v for k, v in inside[key].items() if k != "across"} == {k: v for k, v in value.items() if k != "across"}
            mine, theirs = inside[key]["across"], value["across"]
            assert len(mine) == len(theirs) == 299 and all(-1 <= v <= 1 for v in mine)
            assert sum(a == b for a, b in zip(mine, theirs)) > 0.85 * 299
        elif key != "w":
            assert inside[key] == value, key
    assert inside["w"]["wired"] == d["w"]["wired"] and set(inside["w"]) == {"wired", "practised"}
    from dives.spiking import wormdata
    assert inside["names"] == wormdata.load().names and inside["n"] == 299
    names = inside["names"]
    sites = [sorted(names[i] for i in s) for s in inside["roles"]["sites"]]
    assert sites[0] == sites[1] == sites[2] == sorted(["IL1DL", "IL1DR", "OLQVL", "OLQVR", "CEPDL", "CEPDR"])
    assert sites[5] == sites[6] == sites[7] == sorted(["IL1VL", "IL1VR", "CEPVL", "CEPVR", "OLQDL", "OLQDR"]) and sites[3] == sites[4] and len(sites[3]) == 2
    assert sorted(names[i] for i in inside["roles"]["up"]) == ["RMDDL", "RMDDR", "SMDDL", "SMDDR"]
    assert sorted(names[i] for i in inside["roles"]["down"]) == ["RMDVL", "RMDVR", "SMDVL", "SMDVR"]
    # the practised connections are those of the stored session, played again
    stored = [json.loads(line) for line in (PLAY.parent / "findings" / "data" / "confirm_a2.jsonl").read_text().splitlines()]
    session = next(r for r in stored if r["variant"] == "dv_fast" and r["seed"] == 9700 and r["condition"] == "stim")
    assert inside["practice"] == dict(seed=9700, hits=session["hits"], misses=session["misses"], minutes=20)
    after, row = B.practised()
    assert (row["hits"], row["misses"]) == (session["hits"], session["misses"])
    assert inside["w"]["practised"] == B.pack(after)
    wired, moved = (np.frombuffer(base64.b64decode(inside["w"][k]), "<f4") for k in ("wired", "practised"))
    assert len(wired) == len(moved) == len(inside["post"]) and (moved != wired).mean() > 0.3 and ((moved < 0) == (wired < 0)).all()


PAGE = """
const fs = require('fs'), vm = require('vm');
const handlers = {}, elements = {};
const ctx = new Proxy({}, {get: (o, k) => o[k] || (() => {}), set: (o, k, v) => (o[k] = v, true)});
function el(id) { return elements[id] || (elements[id] = {id: id, children: [], style: {}, tagName: 'CANVAS', textContent: '', attrs: {},
  setAttribute(k, v) { this.attrs[k] = v; }, appendChild(x) { this.children.push(x); }, getContext() { return ctx; },
  getBoundingClientRect() { return {top: 0, height: 600}; }, addEventListener(k, f) { handlers[id + ':' + k] = f; }}); }
let made = 0;
let seed = 1; const dice = Object.create(Math); dice.random = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
const s = {console, Math: dice, atob: x => Buffer.from(x, 'base64').toString('binary'), requestAnimationFrame(f) { s.nextFrame = f; }, addEventListener(k, f) { handlers[k] = f; },
  document: {hidden: false, getElementById: el, createElement: () => el('made' + made++), addEventListener(k, f) { handlers[k] = f; }}};
s.window = s; s.self = s; vm.createContext(s);
for (const m of fs.readFileSync(process.argv[1], 'utf8').matchAll(/<script>([\\s\\S]*?)<\\/script>/g)) vm.runInContext(m[1], s);
const P = s.WORM_PLAY, out = [];
const say = x => out.push(JSON.parse(JSON.stringify(x)));
"""


def page(script: str):
    done = subprocess.run([NODE, "-e", PAGE + script + "\nconsole.log(JSON.stringify(out));", str(PLAY / "index.html")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_page_s_game_has_the_small_paddle_and_the_keys_and_the_pointer_both_move_it():
    got = page("""
say(P.state());
handlers['court:pointerdown']({clientY: 300}); say(P.state());             // a click in the middle starts the game
P.advance(50); P.advance(50); say(P.state());
handlers.keydown({key: 'ArrowUp', preventDefault() {}}); P.advance(50); say(P.state());
handlers.keyup({key: 'ArrowUp'}); P.advance(50); say(P.state());           // let go: it stays where the keys left it
handlers['court:pointermove']({clientY: 60}); P.advance(10); say(P.state());
handlers.keydown({key: 's', preventDefault() {}}); P.advance(20); say(P.state()); handlers.keyup({key: 's'});
// a finger: the paddle moves by how far the finger travels, half as far again, from where the paddle is; the finger's place is nothing
const before = P.state().human;
handlers['court:pointerdown']({pointerType: 'touch', pointerId: 7, clientY: 500}); P.advance(10); say(P.state().human - before);
handlers['court:pointermove']({pointerType: 'touch', pointerId: 7, clientY: 480}); P.advance(10); say(P.state().human - before);
handlers['court:pointermove']({pointerType: 'touch', pointerId: 9, clientY: 100}); P.advance(10); say(P.state().human - before);     // another finger
handlers['pad:pointermove']({pointerType: 'touch', pointerId: 7, clientY: 490}); P.advance(10); say(P.state().human - before);      // the same drag, over the pad
handlers['court:pointerup']({pointerType: 'touch', pointerId: 7});
handlers['court:pointermove']({pointerType: 'touch', pointerId: 7, clientY: 0}); P.advance(10); say(P.state().human - before);      // lifted
handlers['pad:pointerdown']({pointerType: 'touch', pointerId: 8, clientY: 900}); handlers['pad:pointermove']({pointerType: 'touch', pointerId: 8, clientY: 1900});
P.advance(10); say(P.state().human);                                       // dragged far down: stopped at the floor
handlers['pad:pointerdown']({pointerType: 'touch', pointerId: 11, clientY: 0}); handlers['pad:pointerup']({pointerType: 'touch', pointerId: 11});   // a second finger changes nothing
handlers['pad:pointermove']({pointerType: 'touch', pointerId: 8, clientY: 1880}); P.advance(10); say(P.state().human);            // the way back starts at once
handlers['pad:pointermove']({clientY: 300}); handlers['pad:pointerdown']({clientY: 300}); P.advance(10); say(P.state().human);     // a mouse over the pad is nothing
handlers['pad:pointerup']({pointerType: 'touch', pointerId: 8});
say(P.muscles());
elements.sizes.children[0].onclick(); say(P.state());                      // "the worm's size"
elements.worms.children[1].onclick(); say(P.state());
elements.speeds.children[2].onclick(); say(P.state()); say(P.advance(100));
handlers.keydown({key: ' ', target: {tagName: 'BODY'}, preventDefault() {}}); say(P.state().playing);
say([elements.sizes.children.map(b => b.textContent), elements.sizes.children.map(b => b.attrs['aria-pressed']), elements.worms.children.map(b => b.textContent)]);
""")
    start, clicked, played, up, let_go, moved, down, *touch, floor, back_up, moused, muscles, big, practised, fast, tics, paused, labels = got
    assert touch == [0, 30, 30, 15, 15] and floor == 0                       # 20 of the court's 600 pixels up: 20 units, and half again
    assert back_up == 30 and moused == 30                                    # 20 pixels back from the floor: no dead stretch; the pad ignores a mouse
    assert len(muscles) == 2 and len(muscles[0]) == 24
    assert (start["size"], start["pause"], start["spin"], start["serveTo"], start["playing"]) == (60, 100, 1, "loser", False)
    assert start["opt"] == dict(human=60, speed=2, worm="wired") and start["human"] == 270
    assert clicked["playing"] is True and played["tic"] == 20 and played["human"] == 270          # 100 ms at twice the game's pace
    assert up["human"] == 270 + 7 * 10 and up["tic"] == 30 and let_go["human"] == 340 and let_go["tic"] == 40
    assert moved["human"] == 600 - 60 - 30 and down["human"] == 510 - 7 * 4                       # y runs up the screen; "s" is down
    assert big["size"] == 250 and big["tic"] == 0 and big["opt"]["human"] == 250 and big["human"] == 175
    assert practised["opt"]["worm"] == "practised" and practised["size"] == 250
    assert fast["opt"]["speed"] == 3 and fast["tic"] == practised["tic"] and tics == 12           # 30 owed, and twelve at most at once
    assert paused is False
    assert labels == [["the worm's size", "half", "a quarter", "an eighth"], [True, False, False, False], ["as wired", "after practice"]]
    # the practised worm is the other set of connections: it plays differently from the same start
    # (the same serves each time: the page's dice are replaced by a fixed list)
    a, again, b, pulled, rested = page("for (const kind of ['wired', 'wired', 'practised']) { seed = 1; P.set('worm', kind); say(P.run(3000, 'track').tally); } say(P.muscles()); P.set('worm', 'wired'); say(P.muscles());")
    assert max(map(abs, pulled[0] + pulled[1])) > 0.1 and rested == [[0] * 24, [0] * 24]             # its motor neurons pull on the body; a new match starts at rest
    assert a == again and a["spikes"] != b["spikes"] and a["tics"] == b["tics"] == 3000 and a["yourMisses"] == b["yourMisses"] == 0


def test_the_page_s_own_frames_drive_the_game_and_a_key_held_when_the_tab_is_left_is_let_go():
    frames, held, back, blurred = page(
        "s.nextFrame(0); handlers['court:pointerdown']({clientY: 300}); s.nextFrame(50); const a = P.state().tic; s.nextFrame(100); say([a, P.state().tic]);"
        "handlers.keydown({key: 'ArrowUp', preventDefault() {}}); P.advance(10); say(P.state().human);"
        "s.document.hidden = true; handlers.visibilitychange(); s.document.hidden = false; handlers.visibilitychange(); elements.play.onclick(); P.advance(50); say([P.state().human, P.state().playing]);"
        "handlers.keydown({key: 's', preventDefault() {}}); handlers.blur(); P.advance(50); say(P.state().human);")
    assert frames == [10, 20]                                  # 50 ms a frame at twice the game's pace: the frame the browser calls is what plays
    assert back == [held, True] and blurred == held            # leaving the tab, or the window, lets the key go


def test_the_page_draws_the_bend_larger_than_the_viewer_and_says_so():
    strong, usual = node("const j = [[0, 0, 3, 0]], a = new W.Muscles(1, 1, j, 8), b = new W.Muscles(1, 1, j); a.tic([0]); b.tic([0]); out([a.want(0), b.want(0)]);", {})
    assert strong == pytest.approx(0.3 * np.tanh(3 / 8)) and usual == pytest.approx(0.3 * np.tanh(3 / 150))
    for name in ("template.html", "index.html"):
        page = (PLAY / name).read_text()
        assert "FULL=8, muscles=new W.Muscles(D.n,SEGS,D.body.junctions,FULL);" in page and "about twenty times larger than in the replay" in page
        assert '<canvas id="worm" width="720" height="620">' in page and "w.clearRect(0,0,720,620);" in page      # room for the head and its belly label
    assert "a full pull is 8 here, 150\nthere, both set by eye" in (PLAY / "README.md").read_text()


def test_the_page_starts_the_person_with_a_smaller_paddle_and_says_what_it_is():
    page = (PLAY / "index.html").read_text()
    assert 'var opt={human:60, speed:2, worm:"wired"};' in page and "SIZES=[[250," in page
    trial = _inside()["trial"]
    assert trial["practised"]["misses"] <= 2 and trial["practised"]["hits"] > 80 and trial["practised"]["lost"] <= 1
    wired = trial["wired"]
    assert 0.4 < wired["hits"] / (wired["hits"] + wired["misses"]) < 0.8 and "close to a wall: expect to lose to it" in page
    assert "No living worm, and not a result" in page and "nothing from this page was scored" in page
    assert "On this page nothing learns" in page and "the practice did not teach the worm the game" in page
