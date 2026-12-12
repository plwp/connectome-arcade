"""A game through the eyes, recorded: the film is the game that was scored, and what it holds is what happened."""

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from dives.fly_doom import eye_film as F  # noqa: E402
from dives.fly_doom import eye_play as Y  # noqa: E402
from dives.fly_doom.channels import ESCAPE_TYPES  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


YT = _load("eye_play_tests_for_film", HERE / "test_eye_play.py")
ED, T = YT.ED, YT.T


class Game(YT.Game):
    """The same room, with a screen: every pixel is the tic's number."""

    def frame(self):
        return np.full((240, 320), self.t, np.uint8)


def _set_up(side=1.0, tics=12):
    eyes, _ = ED.two_eyes()
    dims, n = YT._dims(eyes)
    watched = {"LC4 left": np.array([n + 2]), "LC4 right": np.array([n + 3]), "escape left": np.array([n]), "escape right": np.array([n + 1])}
    pools = dict(left=watched["escape left"], right=watched["escape right"])
    wired = {**{int(c): (n, n + 2) for c in dims["left"][0]}, **{int(c): (n + 1, n + 3) for c in dims["right"][0]}}
    return eyes, dims, pools, watched, T.Net(n + 4, wired), Game(side, tics), n


def test_the_watched_cells_are_the_detectors_and_the_read_out_by_side():
    kind = np.array(["LC4", "DNp02", "DNp11", "LPLC2", "DNp01", "DNa02", "DNp03", "LC4"], dtype=object)
    side = np.array(["left", "left", "right", "right", "left", "left", "left", "right"], dtype=object)
    got = F.watch(kind, side)
    assert list(got) == ["LPLC2 left", "LPLC2 right", "LC4 left", "LC4 right", "escape left", "escape right", "DNp01 left", "DNp01 right"]
    assert got["escape left"].tolist() == [1, 6] and got["escape right"].tolist() == [2] and got["LC4 right"].tolist() == [7]
    assert F.MEMBERS["escape"] == ESCAPE_TYPES and got["DNp01 left"].tolist() == [4] and got["LPLC2 left"].tolist() == []


def test_being_filmed_changes_nothing_and_the_film_is_the_game():
    eyes, dims, pools, watched, net, game, n = _set_up()
    place = np.arange(3 * (n + 4), dtype=float).reshape(-1, 3)
    a, facts = F.record(net, eyes, dims, pools, watched, game, 7, place)
    eyes2, dims2, pools2, _, net2, game2, _ = _set_up()
    plain = Y.play(net2, eyes2, dims2, pools2, game2, [7], "eyes")[0]
    assert facts["row"] == plain and game.acts == game2.acts and facts["seed"] == 7 and facts["arm"] == "eyes"
    assert facts["frames"] == 12 == plain["survived"] and facts["tick_ms"] == 28 and facts["neurons"] == n + 4
    assert a["steps"].tolist() == game.acts == facts["steps"] and a["health"].tolist() == [100] * 12 and a["balls"].tolist() == [1] * 12
    assert a["frames"].shape == (12, 240, 320) and [int(f[0, 0]) for f in a["frames"]] == list(range(12))      # the screen before each step
    # every spike, in its tic; the read-out's are the ones the game was scored on
    start, who = a["spikes.start"], a["spikes.who"]
    assert len(start) == 13 and start[0] == 0 and start[-1] == len(who) == facts["spikes"]
    names = list(watched)
    assert a["counts"].shape == (12, 4) and facts["counts"] == a["counts"].tolist()
    assert facts["totals"]["escape left"] == plain["spikes_left"] > 5 and facts["totals"]["escape right"] == plain["spikes_right"] == 0
    for t in range(12):
        now = who[start[t]:start[t + 1]]
        assert [int((now == watched[k][0]).sum()) for k in names] == a["counts"][t].tolist()
    # what the software fired, column by column: the cells it kicked, counted where they sit
    group = a["group"]
    assert F.GROUPS == ("other", "motion", "dimming", "LPLC2", "LC4", "escape", "DNp01") and F.FIRED == ("back", "front", "up", "down", "dimming")
    assert int(np.isin(group[who], (1, 2)).sum()) == plain["pulses"] == facts["software"]
    for s in ("left", "right"):
        fired = a[f"{s}.fired"]
        k = eyes[s].columns
        assert fired.shape == (12, 5, k) and a[f"{s}.saw"].shape == (12, k) and facts["fired"][s] == fired.sum(axis=(0, 2)).tolist()
        assert (a[f"{s}.azimuth"] == eyes[s].azimuth).all() and facts["columns"][s] == k
        cells, columns = dims[s]
        for t in (3, 8):
            now = who[start[t]:start[t + 1]]
            want = np.zeros(k, int)
            np.add.at(want, columns[np.searchsorted(cells, now[np.isin(now, cells)])], 1)
            assert fired[t, 4].tolist() == want.tolist()
            motion = np.concatenate(list(eyes[s].t4.values()) + list(eyes[s].t5.values()))
            assert fired[t, :4].sum() == np.isin(now, motion).sum()
    assert facts["fired"]["left"][4] > 0 and a["left.saw"].min() < 128 and a["right.saw"].min() == 255       # the ball is on the left: only that eye darkens
    assert (group[dims["left"][0]] == 2).all() and (group[eyes["right"].t4["T4a"]] == 1).all() and group[n] == 5 and group[n + 2] == 4
    assert a["place"].shape == (n + 4, 3) and a["place"].dtype == np.dtype("<i2")


def test_a_film_is_of_one_game_and_must_be_the_game_scored(monkeypatch):
    eyes, dims, pools, watched, net, game, n = _set_up()
    film = F.Film(net.n, eyes, dims, watched)
    Y.play(net, eyes, dims, pools, game, [7], watch=film)
    with pytest.raises(ValueError, match="one game"):
        film.start(8)
    eyes, dims, pools, watched, net, game, n = _set_up()
    real = Y.play
    monkeypatch.setattr(Y, "play", lambda *a, **k: [dict(real(*a, **k)[0], survived=11)])
    with pytest.raises(ValueError, match="not the game that was scored"):
        F.record(net, eyes, dims, pools, watched, game, 7, np.zeros((n + 4, 3)))


# ---- the page

DIVE = HERE.parents[1] / "dives" / "2026-fly-connectome-doom"


def _raw(text, kind):
    import base64
    import gzip
    return np.frombuffer(gzip.decompress(base64.b64decode(text)), kind)


def _page():
    import json
    template = (DIVE / "eye" / "play_template.html").read_text()
    page = (DIVE / "eye" / "play.html").read_text()
    head, tail = template.split("/*DATA*/null")
    assert page.startswith(head) and page.endswith(tail)
    return json.loads(page[len(head):len(page) - len(tail)])


def test_the_page_builder_packs_a_film(tmp_path):
    import base64
    import io
    import json
    from PIL import Image
    B = _load("eye_build_play_view", DIVE / "eye" / "build_play_view.py")
    eyes, dims, pools, watched, net, game, n = _set_up()
    a, facts = F.record(net, eyes, dims, pools, watched, game, 7, np.arange(3 * (n + 4), dtype=float).reshape(-1, 3))
    np.savez(tmp_path / "f.npz", **a)
    (tmp_path / "f.json").write_text(json.dumps(facts))
    scores = dict(arms=dict(eyes=dict(games=50, mean=274.4), still=dict(mean=152.8)),
                  comparisons=[dict(first="eyes", second="random"), dict(first="eyes", second="still", seeds_equal=10)])
    (tmp_path / "eye_play.json").write_text(json.dumps(scores))
    (tmp_path / "eye_play_rows.jsonl").write_text("\n".join(json.dumps(r) for r in (
        dict(arm="still", seed=7, survived=5), dict(arm="still", seed=8, survived=9), dict(arm="eyes", seed=7, survived=12),
        dict(arm="still", seed=7, survived=99, phase="train"))) + "\n")
    got = B.data(tmp_path / "f.npz", tmp_path / "eye_play.json")
    assert got["seed"] == 7 and got["frames"] == got["survived"] == 12 and got["tick_ms"] == 28 and got["row"] == facts["row"]
    assert got["fifty"] == dict(games=50, mean=274.4, still=152.8, equal=10, still_this=5)
    assert got["steps"] == facts["steps"] and got["health"] == [100] * 12 and got["balls"] == [1] * 12 and got["counts"] == facts["counts"]
    assert got["watched"] == list(watched) and got["software"] == facts["software"] == sum(got["motion"].values()) + sum(got["dimming"].values())
    assert [g["id"] for g in got["groups"]] == ["LC4", "LPLC2", "escape"] and got["brain"]["paint"] == list(F.GROUPS) == list(B.PAINT)
    for s in ("left", "right"):
        e, k = got["eyes"][s], eyes[s].columns
        assert (_raw(e["motion"], np.uint8).reshape(12, 5, k) == a[f"{s}.fired"]).all() and (_raw(e["saw"], np.uint8).reshape(12, k) == a[f"{s}.saw"]).all()
        assert got["dimming"][s] == int(a[f"{s}.fired"][:, 4].sum())
    assert _raw(got["brain"]["start"], "<u4").tolist() == a["spikes.start"].tolist() and got["brain"]["spikes"] == facts["spikes"]
    # the screens: one sheet of twelve frames, ten across, each where the page will cut it
    assert got["sheet"] == [10, 100] and len(got["sheets"]) == 1
    sheet = np.asarray(Image.open(io.BytesIO(base64.b64decode(got["sheets"][0].split(",")[1]))).convert("L")).astype(int)
    assert sheet.shape == (480, 3200)
    for t in (0, 9, 10, 11):
        assert abs(sheet[(t // 10) * 240 + 120, (t % 10) * 320 + 160] - t) <= 3
    assert len(B.sheets(np.zeros((201, 240, 320), np.uint8))) == 3
    (tmp_path / "f.json").write_text(json.dumps(dict(facts, frames=11)))
    with pytest.raises(ValueError, match="not the same length"):
        B.data(tmp_path / "f.npz", tmp_path / "eye_play.json")
    (tmp_path / "f.json").write_text(json.dumps(dict(facts, seed=3)))
    with pytest.raises(ValueError, match="standing still on seed 3"):
        B.data(tmp_path / "f.npz", tmp_path / "eye_play.json")


def test_the_committed_page_is_the_stored_film_of_a_scored_game():
    import json
    inside = _page()
    stored = json.loads((DIVE / "findings" / "data" / "eye_film_207.json").read_text())
    scores = json.loads((DIVE / "findings" / "data" / "eye_play.json").read_text())
    rows = [json.loads(line) for line in (DIVE / "findings" / "data" / "eye_play_rows.jsonl").read_text().splitlines()]
    scored = {r["arm"]: r for r in rows if r["seed"] == 207 and r.get("phase", "test") == "test"}
    # the film is the game that was scored, and the longest of the fifty
    assert {k: stored["row"][k] for k in scored["eyes"]} == scored["eyes"]      # scored before a row listed its outcomes
    assert inside["row"] == stored["row"] and inside["seed"] == stored["seed"] == 207
    n = stored["frames"]
    assert inside["frames"] == inside["survived"] == n == scored["eyes"]["survived"]
    assert n == max(r["survived"] for r in rows if r["arm"] == "eyes" and r["seed"] <= 250)
    assert inside["fifty"] == dict(games=50, mean=scores["arms"]["eyes"]["mean"], still=scores["arms"]["still"]["mean"],
                                   equal=next(c for c in scores["comparisons"] if (c["first"], c["second"]) == ("eyes", "still"))["seeds_equal"],
                                   still_this=scored["still"]["survived"])
    assert inside["counts"] == stored["counts"] and inside["steps"] == stored["steps"] and inside["health"] == stored["health"] and inside["balls"] == stored["balls"]
    names = inside["watched"]
    counts = np.array(inside["counts"])
    assert counts.shape == (n, 8) and {k: int(counts[:, i].sum()) for i, k in enumerate(names)} == stored["totals"]
    assert (stored["totals"]["escape left"], stored["totals"]["escape right"]) == (scored["eyes"]["spikes_left"], scored["eyes"]["spikes_right"])
    steps = np.array(inside["steps"])
    assert [int((steps == k).sum()) for k in (-1, 0, 1)] == [scored["eyes"]["left"], scored["eyes"]["stay"], scored["eyes"]["right"]]
    # the step is the read-out over the last four frames, the other way: the page's own traces say why the player moved
    net_left = counts[:, names.index("escape left")] - counts[:, names.index("escape right")]
    window = np.array([net_left[max(0, t - 3):t + 1].sum() for t in range(n)])
    assert (np.sign(window) == steps).all()
    both = (counts[:, names.index("escape left")] > 0) & (counts[:, names.index("escape right")] > 0)
    lc4 = (counts[:, names.index("LC4 left")] + counts[:, names.index("LC4 right")]) > 0
    assert not both.any() and lc4.sum() > 2 * (net_left != 0).sum() > 0      # "never on both sides in the same frame"; "often that is all"
    assert inside["health"][-1] > 0                                           # the film stops before the last hit
    # the brain panel and the eyes hold every spike of it
    brain = inside["brain"]
    group, start, who = _raw(brain["group"], np.uint8), _raw(brain["start"], "<u4"), _raw(brain["who"], "<u4")
    assert brain["neurons"] == stored["neurons"] == 138639 and brain["spikes"] == len(who) == stored["spikes"] and len(start) == n + 1 and start[-1] == len(who)
    # the cells the software fires also hear each other: a few of their spikes are the wiring's
    assert int(np.isin(group[who], (1, 2)).sum()) == stored["software"] == inside["software"] and 0 < stored["software"] - scored["eyes"]["pulses"] < 0.05 * stored["software"]
    assert "D.row.pulses.toLocaleString('en-AU')+' of them fired by the software'" in (DIVE / "eye" / "play_template.html").read_text()
    for name in ("LPLC2", "LC4", "escape", "DNp01"):
        k = F.GROUPS.index(name)
        assert int((group == k).sum()) == stored["watched"][f"{name} left"] + stored["watched"][f"{name} right"]
        assert int((group[who] == k).sum()) == stored["totals"][f"{name} left"] + stored["totals"][f"{name} right"]
    for s in ("left", "right"):
        e = inside["eyes"][s]
        fired = _raw(e["motion"], np.uint8).reshape(n, 5, e["columns"])
        assert e["columns"] == stored["columns"][s] and inside["motion"][s] == sum(stored["fired"][s][:4]) and inside["dimming"][s] == stored["fired"][s][4]
        assert fired[:, 4].sum() <= stored["fired"][s][4]               # a column's count is held to 255 on the page
        saw = _raw(e["saw"], np.uint8).reshape(n, e["columns"])
        assert (saw[np.array(inside["balls"]) == 0] == 255).all() and saw.min() < 60
    assert len(inside["sheets"]) == -(-n // 100)
    # what the page says of it
    text = (DIVE / "eye" / "play_template.html").read_text()
    assert "the one it survived longest" in text and "This game is the best of fifty, picked to be watched." in text


def test_the_page_plays_at_the_game_s_speed_and_lights_what_the_software_fired():
    import json
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node on this machine")
    old = (DIVE / "eye" / "doom_template.html").read_text().splitlines()
    for name in ("play_template.html", "play.html"):
        page = (DIVE / "eye" / name).read_text().splitlines()
        for start in ("function advance(ms)", "function frame(now)", "function lightBrain(tick)", "function brainTo(x)", "function turn(yaw,pitch)", "function seek(x)"):
            assert next(x for x in page if x.startswith(start)) == next(x for x in old if x.startswith(start)), (name, start)   # as the tested Doom page has them
        lights = next(x for x in page if x.startswith("function light(tick)"))
        lit = ("var K=5,SIDES=['right'],D={eyes:{right:{columns:1}}},glow={right:new Float32Array(5)},"
               "E={right:{motion:new Uint8Array([0,0,0,0,0, 2,0,0,0,4, 0,0,0,6,0])}};" + lights +
               ";var out=[];[0,1,2].forEach(function(k){light(k);out.push(Array.from(glow.right))});console.log(JSON.stringify(out))")
        got = json.loads(subprocess.run([node, "-e", lit], capture_output=True, text=True, check=True).stdout)
        assert got[0] == [0, 0, 0, 0, 0] and got[1] == [1, 0, 0, 0, 2] and got[2] == [pytest.approx(0.55), 0, 0, 3, pytest.approx(1.1)], name
        assert sum("COL=['#00e5ff','#ffab00','#69f0ae','#ff4081','#ffffff'], K=COL.length" in x for x in page) == 1, name
        text = "\n".join(page)
        assert "The cells the software fires</h2>" not in text and 'id="moved"' not in text and "$('moved')" not in text, name   # that panel is gone
        assert "<h2>What each column sees</h2>" in text and "<h2>The whole brain</h2>" in text, name
