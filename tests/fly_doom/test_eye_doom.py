"""Doom footage shown to both eyes: the arithmetic on eyes and a network made by hand, and the built page."""

import base64
import gzip
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from dives.fly_doom import eye_doom as D  # noqa: E402
from dives.fly_doom import eye_probe as P  # noqa: E402

HERE = Path(__file__).resolve().parent
DIVE = HERE.parents[1] / "dives" / "2026-fly-connectome-doom"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = _load("eye_probe_tests", HERE / "test_eye_probe.py")


def two_eyes():
    """Two flat patches of columns, the right one looking right of straight ahead and the left one left; the
    left eye's neurons are numbered after the right's."""
    right, left = T.small_eye(), T.small_eye()
    shift = right.n
    for name in ("mi1", "tm1"):
        setattr(left, name, np.where(getattr(left, name) >= 0, getattr(left, name) + shift, -1))
    left.receptors = tuple(r + shift for r in left.receptors)
    left.t4 = {k: v + shift for k, v in left.t4.items()}
    left.t5 = {k: v + shift for k, v in left.t5.items()}
    right.azimuth, left.azimuth = 20.0 + 3.0 * (right.sheet[:, 0] / 5.0), -(20.0 + 3.0 * (left.sheet[:, 0] / 5.0))
    left.side, left.n = "left", shift + left.n
    return dict(left=left, right=right), left.n


def footage(n=12, shift=6):
    """A bright vertical bar on a dark screen, moving right `shift` pixels a frame, on the right half only."""
    frames = np.zeros((n, *D.FRAME), np.uint8)
    for t in range(n):
        frames[t, :, 200 + shift * t: 230 + shift * t] = 255
    return frames


def test_frames_are_cut_from_the_sheets_in_order(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(0)
    want = rng.integers(0, 255, (13, 240, 320)).astype(np.uint8)
    paths = []
    for k, chunk in enumerate((want[:10], want[10:])):                 # a full row of ten, then a row of three
        rows = (len(chunk) + 4) // 5
        sheet = np.zeros((240 * rows, 320 * 5), np.uint8)
        for i, f in enumerate(chunk):
            sheet[(i // 5) * 240:(i // 5 + 1) * 240, (i % 5) * 320:(i % 5 + 1) * 320] = f
        paths.append(tmp_path / f"s{k}.png")
        Image.fromarray(sheet).save(paths[-1])
    got = D.frames_from_sheets(paths, 13, per_row=5)
    assert got.shape == (13, 240, 320) and (got == want).all()
    with pytest.raises(ValueError, match="15 frames on the sheets, 16 asked for"):
        D.frames_from_sheets(paths, 16, per_row=5)
    with pytest.raises(ValueError, match="not a sheet of 320 by 240 frames, 4 across"):
        D.frames_from_sheets(paths, 4, per_row=4)                       # the sheet is five across
    Image.fromarray(np.zeros((250, 1600), np.uint8)).save(tmp_path / "tall.png")
    with pytest.raises(ValueError, match="not a sheet"):
        D.frames_from_sheets([tmp_path / "tall.png"], 1, per_row=5)     # not a whole number of rows


def test_the_watched_cells_are_grouped_by_kind_and_side():
    kind = np.array(["HSN", "HSE", "HSS", "HSN", "LPLC2", "LC4", "DNa02", "DNp01", "Mi1", "LPLC2"], dtype=object)
    side = np.array(["left", "left", "right", "right", "left", "right", "right", "left", "left", "centre"], dtype=object)
    got = D.watch(kind, side)
    assert list(got) == [f"{k} {s}" for k in ("HS", "LPLC2", "LC4", "DNa02", "DNp01") for s in ("left", "right")]
    assert {k: v.tolist() for k, v in got.items()} == {
        "HS left": [0, 1], "HS right": [2, 3], "LPLC2 left": [4], "LPLC2 right": [], "LC4 left": [], "LC4 right": [5],
        "DNa02 left": [], "DNa02 right": [6], "DNp01 left": [7], "DNp01 right": []}


def test_the_footage_reaches_each_eye_where_it_looks_and_what_fires_is_recorded():
    eyes, n = two_eyes()
    frames = footage()
    right_a = eyes["right"].t4["T4a"]
    deep = n                                                           # a cell further in, fired by the right eye's T4a cells
    class Timed(T.Net):                                                # notes which run of the model each kick came before
        def kick(self, cells):
            self.__dict__.setdefault("kicked_at", []).append((len(self.steps), np.array(cells)))
            super().kick(cells)

    net = Timed(n + 1, {int(c): (deep,) for c in right_a})
    watched = {"deep": np.array([deep]), "relay": eyes["left"].mi1[:3]}
    got = D.show(net, eyes, watched, frames, seed=3, width_deg=120.0)
    assert net.resets == 1 and net.steps == [D.STEPS // D.SLICES] * (12 * D.SLICES) and sum(net.steps) == 12 * D.STEPS
    assert (net._rfc == 7).all()
    asked = set(net.unrested.tolist())
    assert asked == set(np.concatenate([np.concatenate(list(e.t4.values()) + list(e.t5.values())) for e in eyes.values()]).tolist())
    # what each column saw is the frame where it looks
    for s in ("left", "right"):
        for t in (0, 7, 11):
            want = np.round(255 * D.E.see(eyes[s], D.E.from_frame(frames[t], 120.0)))
            assert got["saw"][s][t].tolist() == want.astype(int).tolist()
    assert got["saw"]["right"].max() == 255 and got["saw"]["left"].max() == 0          # the bar is on the right of the screen
    # so only the right eye's motion cells fire, and those for motion towards its back most
    assert got["motion"]["left"].sum() == 0 and got["motion"]["right"].shape == (12, 4, 35)
    back, front, up, down = got["motion"]["right"].sum(axis=(0, 2)).tolist()
    assert back > 20 and front == 0 and up < 0.2 * back and down < 0.2 * back
    kicked = np.concatenate(net.kicks)
    assert got["kicked"].sum() == len(kicked) == got["motion"]["right"].sum() and not got["kicked"][0]
    assert got["motion"]["right"].sum(axis=(1, 2)).tolist() == got["kicked"].tolist() and len(set(got["kicked"].tolist())) > 4      # frame by frame
    # by column: T4 and T5 of a direction together, each in its own column
    e = eyes["right"]
    assert got["motion"]["right"][:, 0].sum(axis=0).tolist() == [int((kicked == a).sum() + (kicked == b).sum()) for a, b in zip(e.t4["T4a"], e.t5["T5a"])]
    # the cell further in was never asked to fire; its spikes are counted in the frame they happen
    assert got["counts"].shape == (12, 2) and not got["counts"][:, 1].any()
    assert got["counts"][:, 0].sum() == int(np.isin(kicked, right_a).sum()) > 5
    # how many: each cell's chance in a frame is its drive times the implant's rate times the frame's 28 ms
    asked = 0.0
    for k, s in enumerate(("left", "right")):
        implant = P.Implant(eyes[s], "motion", 3 + k, hold=D.HOLD)
        for f in frames:
            asked += float(implant.drive(D.E.see(eyes[s], D.E.from_frame(f, 120.0)))[1].sum()) * implant.rate() * D.TICK_MS / 1000
    assert asked > 150 and abs(len(kicked) - asked) < 3.5 * asked ** 0.5
    by_frame = np.zeros(12, int)                                       # each spike in the frame it happened in
    for run, cells in net.kicked_at:
        by_frame[run // D.SLICES] += int(np.isin(cells, right_a).sum())
    assert got["counts"][:, 0].tolist() == by_frame.tolist() and len(set(by_frame.tolist())) > 3
    assert got["kicked"].tolist() == np.bincount([run // D.SLICES for run, cells in net.kicked_at for _ in cells], minlength=12).tolist()
    assert got["counts"][0, 0] == 0 and got["counts"][1:, 0].sum() == got["counts"][:, 0].sum()      # nothing moves in the first frame
    # every spike of every neuron, in the frame it happened in: the cells asked to fire and the one further in
    start, who = got["spikes"]["start"], got["spikes"]["who"]
    assert start.shape == (13,) and start[0] == 0 and start[-1] == len(who) and who.dtype == np.int32
    assert np.diff(start).tolist() == (got["kicked"] + got["counts"][:, 0]).tolist()
    assert [int((who[start[t]:start[t + 1]] == deep).sum()) for t in range(12)] == got["counts"][:, 0].tolist()
    assert sorted(who[who != deep].tolist()) == sorted(kicked.tolist())
    again = D.show(T.Net(n + 1), eyes, {}, frames, seed=3, width_deg=120.0)
    assert (again["motion"]["right"] == got["motion"]["right"]).all()
    other = D.show(T.Net(n + 1), eyes, {}, frames, seed=4, width_deg=120.0)
    assert (other["motion"]["right"] != got["motion"]["right"]).any()


def test_mirrored_footage_changes_the_eyes_places_and_a_wider_screen_reaches_further():
    eyes, n = two_eyes()
    frames = footage()
    plain = D.show(T.Net(n), eyes, {}, frames, seed=0, width_deg=120.0)
    flipped = D.show(T.Net(n), eyes, {}, frames[:, :, ::-1], seed=0, width_deg=120.0)
    assert flipped["motion"]["right"].sum() == 0 and flipped["saw"]["right"].max() == 0
    back, front = flipped["motion"]["left"].sum(axis=(0, 2))[:2].tolist()          # moving leftwards on the left: towards that eye's back
    assert back > 20 and front == 0
    assert abs(int(flipped["motion"]["left"].sum()) - int(plain["motion"]["right"].sum())) < 0.35 * plain["motion"]["right"].sum()
    nearest = min(float(np.abs(e.azimuth).min()) for e in eyes.values())
    assert nearest > 5
    # a bar moving down the right of the screen: the right eye's downward cells, each in the column that saw it
    falling = np.zeros((12, *D.FRAME), np.uint8)
    for t in range(12):
        falling[t, 60 + 8 * t: 100 + 8 * t, 170:] = 255
    net = T.Net(n)
    down = D.show(net, eyes, {}, falling, seed=0, width_deg=120.0)
    back, front, up, dn = down["motion"]["right"].sum(axis=(0, 2)).tolist()
    assert dn > 20 and up == 0 and back < 0.3 * dn and front < 0.3 * dn and down["motion"]["left"].sum() == 0
    kicked, e = np.concatenate(net.kicks), eyes["right"]
    by_column = np.zeros(e.columns, int)
    for cells, cols in ((e.t4["T4d"], e.t4_column["T4d"]), (e.t5["T5d"], e.t5_column["T5d"])):
        np.add.at(by_column, cols, [int((kicked == c).sum()) for c in cells])
    assert down["motion"]["right"][:, 3].sum(axis=0).tolist() == by_column.tolist() and len(set(by_column.tolist())) > 2
    narrow = D.show(T.Net(n), eyes, {}, frames, seed=0, width_deg=1.8 * nearest)   # a screen that stops short of every column
    assert narrow["saw"]["right"].max() == 0 and narrow["kicked"].sum() == 0


def test_the_fading_is_the_probe_s_over_a_longer_tick_and_a_frame_is_a_game_tic():
    assert D.HOLD == pytest.approx(P.HOLD ** 2.8) and D.TICK_MS == 28 and D.STEPS * 0.2 == pytest.approx(D.TICK_MS)
    assert D.STEPS % D.SLICES == 0 and D.WIDTH_DEG == 180.0
    eyes, n = two_eyes()
    seen = []
    made = P.Implant

    class Watching(made):
        def __init__(self, *a, **k):
            seen.append((a[0].side, a[1], a[2], k))
            super().__init__(*a, **k)

    P.Implant = Watching
    try:
        D.show(T.Net(n), eyes, {}, footage(2), seed=5)
    finally:
        P.Implant = made
    assert seen == [("left", "motion", 5, dict(hold=D.HOLD)), ("right", "motion", 6, dict(hold=D.HOLD))]
    # the fading itself: after one moving frame and then a still one, what is left of the drive is `hold` of it
    eye = two_eyes()[0]["right"]
    for hold in (D.HOLD, 0.0, None):
        implant = P.Implant(eye, "motion", 0) if hold is None else P.Implant(eye, "motion", 0, hold=hold)
        looks = [D.E.see(eye, D.E.from_frame(f, 120.0)) for f in footage(3)]
        implant.drive(looks[0])
        first = implant.drive(looks[1])[1].copy()
        after = implant.drive(looks[1])[1]
        assert first.max() > 0.1 and after == pytest.approx((P.HOLD if hold is None else hold) * first)


def test_the_command_shows_the_named_game_to_the_real_frozen_network(monkeypatch, tmp_path):
    from PIL import Image
    eyes, n = two_eyes()
    for e in eyes.values():
        e.fit = {}
    frames = footage(5)
    sheet = np.zeros((240, 3200), np.uint8)
    for i, f in enumerate(frames):
        sheet[:, i * 320:(i + 1) * 320] = f
    Image.fromarray(sheet).save(tmp_path / "g_0.png")
    (tmp_path / "g.js").write_text('window.FLYDATA=window.FLYDATA||{};window.FLYDATA["g"]=' + json.dumps(dict(n=5, sheets=["g_0.png"])) + ";")
    kind, side = np.full(n + 4, "", dtype=object), np.full(n + 4, "", dtype=object)
    kind[n:], side[n:] = "HSE", "right"                                 # four cells further in, each fired by a right T4a cell
    wired = {int(c): (n + i % 4,) for i, c in enumerate(eyes["right"].t4["T4a"])}
    at = np.arange(3.0 * (n + 4)).reshape(-1, 3) * [1, 2, -1]
    monkeypatch.setattr(D.E, "_table", lambda: (None, kind, side, at))
    monkeypatch.setattr(D.E, "build", lambda s, table: eyes[s])
    from dives.spiking import brains
    asked = []
    monkeypatch.setattr(brains, "fly", lambda *a: (asked.append(a), SimpleNamespace(net=T.Net(n + 4, wired)))[1])
    out = tmp_path / "deep" / "rec.npz"
    assert D.main([str(tmp_path), "g", str(out), "--width", "120", "--seed", "2"]) == 0
    assert asked == [("real", 0, "off")]
    meta = json.loads(out.with_suffix(".json").read_text())
    want = D.show(T.Net(n + 4, wired), eyes, D.watch(kind, side), frames, 2, 120.0)
    z = np.load(out)
    assert (z["counts"] == want["counts"]).all() and (z["right.motion"] == want["motion"]["right"]).all()
    assert (z["left.saw"] == want["saw"]["left"]).all() and z["right.azimuth"].tolist() == eyes["right"].azimuth.tolist()
    assert meta["key"] == "g" and meta["frames"] == 5 and meta["width_deg"] == 120.0 and meta["seed"] == 2 and meta["tick_ms"] == 28
    assert meta["watched"]["HS right"] == 4 and meta["watched"]["HS left"] == 0 and list(meta["watched"]) == list(D.watch(kind, side))
    assert meta["totals"]["HS right"] == int(want["counts"][:, 1].sum()) > 0
    assert meta["motion"]["right"] == want["motion"]["right"].sum(axis=(0, 2)).tolist() and meta["kicked"] == int(want["kicked"].sum())
    assert meta["counts"] == want["counts"].tolist() and meta["kicked_by_frame"] == want["kicked"].tolist()
    assert meta["columns"] == dict(left=35, right=35) and meta["sees"]["left"] == 0 and 0 < meta["sees"]["right"] <= 35
    assert (z["spikes.start"] == want["spikes"]["start"]).all() and (z["spikes.who"] == want["spikes"]["who"]).all()
    assert meta["spikes"] == len(want["spikes"]["who"]) > meta["kicked"] and meta["neurons"] == n + 4
    # where each neuron is, about the middle of them all, in tenths of a micrometre with y turned up; and how it is coloured
    middle = at.mean(axis=0)
    assert z["place"].dtype == np.dtype("<i2") and z["place"].tolist() == np.round((at - middle) * [10, -10, 10]).astype(int).tolist()
    motion_cells = np.concatenate([np.concatenate(list(e.t4.values()) + list(e.t5.values())) for e in eyes.values()])
    assert D.GROUPS == ("other", "motion", "HS", "LPLC2", "LC4", "DNa02", "DNp01")
    assert z["group"].tolist() == [2 if i >= n else 1 if i in set(motion_cells.tolist()) else 0 for i in range(n + 4)]
    assert 0 < len(motion_cells) < n
    assert meta["mirror"] is False
    assert D.main([str(tmp_path), "g", str(out), "--width", "120", "--seed", "2", "--mirror"]) == 0             # flipped left to right
    meta, z = json.loads(out.with_suffix(".json").read_text()), np.load(out)
    flipped = D.show(T.Net(n + 4, wired), eyes, D.watch(kind, side), frames[:, :, ::-1], 2, 120.0)
    assert meta["mirror"] is True and meta["sees"]["right"] == 0 and meta["sees"]["left"] > 0 and meta["totals"]["HS right"] == 0
    assert (z["left.saw"] == flipped["saw"]["left"]).all() and (z["left.motion"] == flipped["motion"]["left"]).all()


def _page():
    template = (DIVE / "eye" / "doom_template.html").read_text()
    page = (DIVE / "eye" / "doom.html").read_text()
    head, tail = template.split("/*DATA*/null")
    assert page.startswith(head) and page.endswith(tail)
    return json.loads(page[len(head):len(page) - len(tail)])


def test_the_page_builder_packs_a_recording_with_its_game(tmp_path):
    B = _load("eye_build_doom_view", DIVE / "eye" / "build_doom_view.py")
    rng = np.random.default_rng(1)
    arrays = dict(counts=rng.integers(0, 5, (4, 2)).astype(np.int32), kicked=np.zeros(4, np.int32))
    for s, k in (("left", 3), ("right", 2)):
        arrays[f"{s}.azimuth"], arrays[f"{s}.elevation"] = np.linspace(-9.04, 9, k), np.linspace(1, 2.26, k)
        arrays[f"{s}.saw"] = rng.integers(0, 255, (4, k)).astype(np.uint8)
        arrays[f"{s}.motion"] = rng.integers(0, 9, (4, 4, k)).astype(np.uint8)
    arrays["spikes.start"], arrays["spikes.who"] = np.array([0, 0, 3, 3, 5]), np.array([6, 1, 6, 3, 4], np.int32)                # neuron 3 fires and is in no group
    arrays["place"], arrays["group"] = rng.integers(-3000, 3000, (7, 3)).astype("<i2"), np.array([1, 1, 0, 0, 2, 0, 5], np.uint8)
    np.savez(tmp_path / "r.npz", **arrays)
    (tmp_path / "r.json").write_text(json.dumps(dict(key="g", frames=4, tick_ms=28, width_deg=180.0, watched={"HS left": 3, "HS right": 3},
                                                     motion=dict(left=[1, 2, 3, 4], right=[5, 5, 5, 5]))))
    (tmp_path / "g_0.webp").write_bytes(b"not really a picture")
    game = dict(n=4, sheets=["g_0.webp"], eL=[0, 1, 0, 0], eR=[0, 0, 2, 0], health=[100, 100, 80, 80])
    (tmp_path / "g.js").write_text('window.FLYDATA=window.FLYDATA||{};window.FLYDATA["g"]=' + json.dumps(game) + ";")
    got = B.data(tmp_path / "r.npz", tmp_path)
    assert got["key"] == "g" and got["frames"] == 4 and got["tick_ms"] == 28 and got["width_deg"] == 180.0 and got["sheet"] == [10, 100]
    assert got["sheets"] == ["data:image/webp;base64," + base64.b64encode(b"not really a picture").decode()]
    assert got["watched"] == ["HS left", "HS right"] and got["cells"] == {"HS left": 3, "HS right": 3}
    assert got["counts"] == arrays["counts"].tolist() and got["motion"] == dict(left=10, right=20)
    assert got["software"] == dict(left=[0, 1, 0, 0], right=[0, 0, 2, 0]) and got["health"] == [100, 100, 80, 80]
    assert [g["id"] for g in got["groups"]] == ["HS", "LPLC2", "LC4", "DNa02"]
    unpack = lambda text, shape: np.frombuffer(gzip.decompress(base64.b64decode(text)), np.uint8).reshape(shape)
    for s, k in (("left", 3), ("right", 2)):
        e = got["eyes"][s]
        assert e["columns"] == k and e["azimuth"] == [round(float(v), 1) for v in arrays[f"{s}.azimuth"]]
        assert (unpack(e["saw"], (4, k)) == arrays[f"{s}.saw"]).all() and (unpack(e["motion"], (4, 4, k)) == arrays[f"{s}.motion"]).all()
    # every neuron's place and group, and every spike in its frame
    brain = got["brain"]
    assert brain["neurons"] == brain["drawn"] == 7 and brain["spikes"] == 5 and brain["fired"] == 4 and brain["paint"] == list(D.GROUPS)
    assert brain["rest"] == brain["sampled"] == 2                  # neurons 2 and 5: in no group and never fired; few enough that all are drawn
    assert brain["by_group"] == [3, 2, 1, 0, 0, 1, 0]
    raw = lambda text, kind: np.frombuffer(gzip.decompress(base64.b64decode(text)), kind)
    assert raw(brain["place"], "<i2").reshape(7, 3).tolist() == arrays["place"].tolist() and raw(brain["group"], np.uint8).tolist() == [1, 1, 0, 0, 2, 0, 5]
    assert raw(brain["start"], "<u4").tolist() == [0, 0, 3, 3, 5] and raw(brain["who"], "<u4").tolist() == [6, 1, 6, 3, 4]
    # with fewer drawn than there are: every neuron that fired or is in a group, one of the two others, and the spikes renumbered
    B.N_REST = 1
    few = B.data(tmp_path / "r.npz", tmp_path)["brain"]
    B.N_REST = 20000
    assert (few["neurons"], few["drawn"], few["rest"], few["sampled"], few["by_group"], few["fired"]) == (7, 6, 2, 1, brain["by_group"], 4)
    places = raw(few["place"], "<i2").reshape(6, 3).tolist()
    extra = [i for i in (2, 5) if arrays["place"][i].tolist() in places]
    kept = sorted([0, 1, 3, 4, 6] + extra)                    # the one that fired in no group is drawn whatever the sample
    assert len(extra) == 1 and places == arrays["place"][kept].tolist() and raw(few["group"], np.uint8).tolist() == [int(arrays["group"][i]) for i in kept]
    assert raw(few["who"], "<u4").tolist() == [kept.index(i) for i in (6, 1, 6, 3, 4)] and raw(few["start"], "<u4").tolist() == [0, 0, 3, 3, 5]
    for name, bad in (("spikes.start", np.array([0, 0, 3, 5])), ("spikes.start", np.array([0, 0, 3, 3, 4])), ("spikes.who", np.array([6, 1, 7, 0, 4], np.int32)),
                      ("place", arrays["place"][:6]), ("group", np.array([1, 1, 0, 0, 2, 0, 7], np.uint8))):
        np.savez(tmp_path / "bad.npz", **{**arrays, name: bad})
        (tmp_path / "bad.json").write_text((tmp_path / "r.json").read_text())
        with pytest.raises(ValueError, match="do not fit together"):
            B.data(tmp_path / "bad.npz", tmp_path)
    (tmp_path / "r.json").write_text(json.dumps(dict(key="g", frames=5, tick_ms=28, width_deg=180.0, watched={}, motion={})))
    with pytest.raises(ValueError, match="not the same length"):
        B.data(tmp_path / "r.npz", tmp_path)
    (tmp_path / "r.json").write_text(json.dumps(dict(key="g", frames=4, tick_ms=28, width_deg=180.0, watched={}, motion={}, mirror=True)))
    with pytest.raises(ValueError, match="mirrored"):                  # the sheets are the game unflipped: no page for it
        B.data(tmp_path / "r.npz", tmp_path)


def test_the_page_plays_at_the_game_s_speed():
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node on this machine")
    for name in ("doom_template.html", "doom.html"):
        page = (DIVE / "eye" / name).read_text()
        line = next(x for x in page.splitlines() if x.startswith("function advance(ms)"))
        caller = next(x for x in page.splitlines() if x.startswith("function frame(now)"))
        screen = ("var t=0,owed=0,last=0,N=402,D={tick_ms:28},SIDES=[],playing=true,ready=true,drawn=0;function light(){}function draw(){drawn++}"
                  "function requestAnimationFrame(){}" + line + caller +
                  "var got=[];[60,144].forEach(function(hz){t=0;owed=0;last=0;for(var i=1;i<=hz;i++)frame(i*1000/hz);got.push(t)});"
                  "playing=false;var at=t;frame(5000);frame(9000);playing=true;frame(9010);got.push(t-at,drawn>60);console.log(JSON.stringify(got))")
        assert json.loads(subprocess.run([node, "-e", screen], capture_output=True, text=True, check=True).stdout) == [35, 35, 0, True], name
        # the dots lit in a frame are that frame's motion: nothing in frame 0 here, direction "back" of the one column in frame 1
        lights = next(x for x in page.splitlines() if x.startswith("function light(tick)"))
        lit = ("var N=3,SIDES=['right'],D={eyes:{right:{columns:1}}},glow={right:new Float32Array(4)},"
               "E={right:{motion:new Uint8Array([0,0,0,0, 2,0,0,0, 0,0,0,6])}};" + lights +
               ";var out=[];[0,1,2].forEach(function(k){light(k);out.push(Array.from(glow.right))});console.log(JSON.stringify(out))")
        got = json.loads(subprocess.run([node, "-e", lit], capture_output=True, text=True, check=True).stdout)
        assert got[0] == [0, 0, 0, 0] and got[1] == [1, 0, 0, 0] and got[2] == [pytest.approx(0.55), 0, 0, 3], name
        # the whole brain: a neuron is lit in the frame it fires and fades after; a jump shows the last few frames afresh
        # the page reads the recording as it was packed, and each drawing brings the brain to the frame shown
        assert "B={place:new Int16Array(x[0].buffer),group:x[1],start:new Uint32Array(x[2].buffer),who:new Uint32Array(x[3].buffer)}" in page, name
        assert "  if(B){ brainTo(t); drawBrain() } drawGame();" in page and "gl.bufferSubData(gl.ARRAY_BUFFER,0,lit); gl.drawArrays(gl.POINTS,0,G.n)" in page, name
        brain = "".join(next(x for x in page.splitlines() if x.startswith(start)) for start in ("function lightBrain(tick)", "function brainTo(x)", "function turn(yaw,pitch)"))
        show = ("var B={start:new Uint32Array([0,1,1,3,3,3,3,3,3,3,4,4]),who:new Uint32Array([2,0,3,1])},lit=new Float32Array(4),brainAt=-1,out=[];" + brain +
                "function at(x){brainTo(x);out.push(Array.from(lit).map(function(v){return Math.round(v*1e4)/1e4}))}"
                "at(0);at(1);at(2);at(2);at(9);at(1);out.push(brainAt);"
                "out.push(turn(0,0),turn(Math.PI/2,0).map(Math.round),turn(0,Math.PI/2).map(Math.round));console.log(JSON.stringify(out))")
        got = json.loads(subprocess.run([node, "-e", show], capture_output=True, text=True, check=True).stdout)
        assert got[0] == [0, 0, 1, 0] and got[1] == [0, 0, 0.55, 0] and got[2] == [1, 0, 0.3025, 1] and got[3] == got[2], name
        assert got[4] == [0.0152, 1, 0.0046, 0.0152], name                # seven frames on: each stepped, the old ones fading
        assert got[5] == [0, 0, 0.55, 0] and got[6] == 1, name            # back to frame 1: begun again from black
        assert got[7] == [1, 0, 0, 0, 1, 0, 0, 0, 1], name                # facing it: x to the right, y up
        assert [v + 0 for v in got[8]] == [0, 0, -1, 0, 1, 0, 1, 0, 0] and [v + 0 for v in got[9]] == [1, 0, 0, 0, 0, 1, 0, -1, 0], name
        script = ("var t=0,owed=0,N=402,D={tick_ms:28},SIDES=[],lit=[];function light(x){lit.push(x)}" + line +
                  "var out=[];for(var i=0;i<60;i++)out.push(advance(1000/60));"             # a second on a 60 Hz screen
                  "var a=t;t=0;owed=0;for(i=0;i<144;i++)advance(1000/144);var b=t;"           # and on a 144 Hz one
                  "t=400;owed=0;advance(28);advance(28);advance(28);"                          # off the end: back to the start
                  "console.log(JSON.stringify([a,b,t,Math.max.apply(null,out),lit.slice(0,3),advance(5000)]))")
        got = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
        assert got == [35, 35, 1, 1, [1, 2, 3], 8], name                # 1000 / 28 = 35.7 frames a second; a long stall is not caught up


def test_the_committed_page_is_the_stored_showing_of_the_registered_game():
    inside = _page()
    stored = json.loads((DIVE / "findings" / "data" / "eye_doom_fly_29.json").read_text())
    game = D.game(DIVE / "viewer" / "data", "fly_29")
    n = game["record"]["n"]
    assert inside["key"] == stored["key"] == "fly_29" and inside["frames"] == stored["frames"] == n == 402
    assert inside["width_deg"] == stored["width_deg"] == D.WIDTH_DEG and inside["tick_ms"] == D.TICK_MS
    assert inside["software"] == dict(left=game["record"]["eL"], right=game["record"]["eR"]) and inside["health"] == game["record"]["health"]
    assert inside["sheets"] == ["data:image/webp;base64," + base64.b64encode(p.read_bytes()).decode() for p in game["sheets"]]
    assert inside["watched"] == list(stored["watched"]) and inside["cells"] == stored["watched"]
    counts = np.array(inside["counts"])
    assert counts.shape == (n, len(inside["watched"])) and inside["counts"] == stored["counts"]        # frame by frame
    assert {name: int(counts[:, k].sum()) for k, name in enumerate(inside["watched"])} == stored["totals"]
    # the brain panel: the neurons drawn, and all of the stored showing's spikes
    brain = inside["brain"]
    raw = lambda text, kind: np.frombuffer(gzip.decompress(base64.b64decode(text)), kind)
    group, start, who, place = raw(brain["group"], np.uint8), raw(brain["start"], "<u4"), raw(brain["who"], "<u4"), raw(brain["place"], "<i2").reshape(-1, 3)
    assert brain["neurons"] == stored["neurons"] == 138639 and brain["paint"] == list(D.GROUPS) and brain["drawn"] == len(group) == len(place)
    others_fired = int((group[np.unique(who)] == 0).sum())
    assert brain["sampled"] == 20000 and brain["drawn"] == 138639 - brain["rest"] + 20000 and int((group == 0).sum()) == 20000 + others_fired
    assert brain["by_group"][0] == brain["rest"] + others_fired
    assert brain["spikes"] == len(who) == stored["spikes"] and len(start) == n + 1 and start[-1] == len(who) and brain["fired"] == len(np.unique(who))
    assert brain["by_group"][1:] == np.bincount(group, minlength=len(D.GROUPS)).tolist()[1:]
    for name in ("HS", "LPLC2", "LC4", "DNa02", "DNp01"):
        k = D.GROUPS.index(name)
        assert int((group == k).sum()) == stored["watched"][f"{name} left"] + stored["watched"][f"{name} right"]
        assert int((group[who] == k).sum()) == stored["totals"][f"{name} left"] + stored["totals"][f"{name} right"]
    assert int((group[who] == 1).sum()) == sum(stored["motion"]["left"]) + sum(stored["motion"]["right"]) == stored["kicked"]
    by_frame = np.bincount(np.repeat(np.arange(n), np.diff(start.astype(np.int64))), weights=(group[who] == 1), minlength=n)
    assert by_frame.astype(int).tolist() == stored["kicked_by_frame"]                       # each spike in its own frame
    assert len(np.unique(place, axis=0)) > 0.99 * len(place) and np.abs(place.astype(float).mean(axis=0)).max() < 400
    # the two eyes' motion cells sit out at the two sides, further from the middle than the rest
    assert place[group == 1][:, 0].min() < -2000 and place[group == 1][:, 0].max() > 2000 and np.abs(place[group == 0][:, 0]).mean() < np.abs(place[group == 1][:, 0]).mean()
    frames = D.frames_from_sheets(game["sheets"], n)
    unpack = lambda text, shape: np.frombuffer(gzip.decompress(base64.b64decode(text)), np.uint8).reshape(shape)
    moved = {}
    for s in ("left", "right"):
        e = inside["eyes"][s]
        k = e["columns"]
        assert k == stored["columns"][s]
        saw, motion = unpack(e["saw"], (n, k)), unpack(e["motion"], (n, 4, k))
        assert motion.sum(axis=(0, 2)).tolist() == stored["motion"][s] and inside["motion"][s] == sum(stored["motion"][s])
        assert int((saw.max(axis=0) > 0).sum()) == stored["sees"][s]
        moved[s] = motion.astype(int).sum(axis=(1, 2))
        eye = SimpleNamespace(azimuth=np.array(e["azimuth"]), elevation=np.array(e["elevation"]))
        for t in (0, 150, 401):                                        # what a column saw is the frame where it looks, to the tenth of a degree kept
            want = 255 * D.E.see(eye, D.E.from_frame(frames[t], D.WIDTH_DEG))
            assert (np.abs(saw[t].astype(int) - want) > 40).mean() < 0.03
        # motion sits in columns that look at the screen
        # motion sits in columns that look at the screen, or next to one that does (a column's motion is worked out with its neighbours)
        half, tall = D.WIDTH_DEG / 2, D.WIDTH_DEG / 2 * 240 / 320
        on_screen = (np.abs(eye.azimuth) < half) & (np.abs(eye.elevation) < tall)
        near = (np.abs(eye.azimuth) < half + 15) & (np.abs(eye.elevation) < tall + 15)
        assert motion[:, :, ~near].sum() == 0 and motion[:, :, ~on_screen].sum() < 0.03 * motion.sum() and motion[:, :, on_screen].sum() > 1000
    assert (moved["left"] + moved["right"]).tolist() == stored["kicked_by_frame"] and stored["kicked_by_frame"][0] == 0      # motion in its own frame


def test_the_write_up_quotes_the_stored_showings():
    text = (DIVE / "findings" / "eye.md").read_text()
    stored = json.loads((DIVE / "findings" / "data" / "eye_doom_fly_29.json").read_text())
    mirror = json.loads((DIVE / "findings" / "data" / "eye_doom_fly_29_mirror.json").read_text())
    assert mirror["mirror"] is True and not stored.get("mirror")
    assert all(mirror[k] == stored[k] for k in ("key", "frames", "width_deg", "seed", "columns", "sees"))
    part = text[text.index("## Doom footage through both eyes"):text.index("## What this does not show")]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in part.splitlines() if line.startswith("| ") and "---" not in line]
    rows = {r[0].split(" (")[0].split(",")[0]: r for r in cells}
    sides = ("left", "right")
    assert [int(x) for x in rows["motion cells"][1:]] == [sum(stored["motion"][s]) for s in sides]
    for name in D.KINDS:
        assert [int(x) for x in rows[name][1:]] == [stored["totals"][f"{name} {s}"] for s in sides], name
    w = stored["watched"]
    assert f"LPLC2 ({w['LPLC2 left']} left, {w['LPLC2 right']} right)" in part and f"LC4 ({w['LC4 left']} left, {w['LC4 right']} right)" in part
    assert w["HS left"] == w["HS right"] == 3 and w["DNa02 left"] == w["DNa02 right"] == w["DNp01 left"] == w["DNp01 right"] == 1
    sees, cols = stored["sees"], stored["columns"]
    assert f"{stored['frames']} frames" in part
    assert f"({sees['left']} of the left eye's {cols['left']} columns and {sees['right']} of the right's {cols['right']} look" in part
    ml, mr, tm, ts = sum(mirror["motion"]["left"]), sum(mirror["motion"]["right"]), mirror["totals"], stored["totals"]
    assert f"{ml} motion spikes on the left\n  and {mr} on the right, and HS {tm['HS left']} on the left against {tm['HS right']} on the right" in part
    assert f"({ts['HS right']} and {ts['HS left']} one way round, {tm['HS left']} and {tm['HS right']} the other)" in part
    assert ml > 1.5 * mr and sum(stored["motion"]["right"]) > 1.5 * sum(stored["motion"]["left"])
    # the footage itself: the right half of the screen changes more
    game = D.game(DIVE / "viewer" / "data", "fly_29")
    change = np.abs(np.diff(D.frames_from_sheets(game["sheets"], stored["frames"]).astype(int), axis=0))
    assert change[:, :, 160:].mean() > 1.3 * change[:, :, :160].mean()
    # HS against the registered run's software eye and against the motion put in, from the page
    inside = _page()
    counts = np.array(inside["counts"])
    frames_signalled = []
    for s in sides:
        hs, sw = counts[:, inside["watched"].index(f"HS {s}")], np.array(inside["software"][s])
        frames_signalled.append(int((sw > 0).sum()))
        assert int(hs[sw > 0].sum()) == int(hs.sum()) == ts[f"HS {s}"] and f"{hs.sum()} of {hs.sum()} on the {s}" in part
    assert f"signalling in {frames_signalled[0]} and {frames_signalled[1]} of the {stored['frames']} frames" in part
    e = inside["eyes"]["right"]
    packed = np.frombuffer(gzip.decompress(base64.b64decode(e["motion"])), np.uint8).reshape(stored["frames"], 4, e["columns"])
    busy = packed.astype(int).sum(axis=(1, 2))
    hs = counts[:, inside["watched"].index("HS right")]
    top = int(hs[np.argsort(busy, kind="stable")[-40:]].sum())
    assert f"{top} of the {hs.sum()}\n  spikes fell in the 40 frames with most motion" in part and "One showing, one seed" in part
    # the whole brain, from the page: who fired, and how much of it the software put in
    brain = inside["brain"]
    raw = lambda text, kind: np.frombuffer(gzip.decompress(base64.b64decode(text)), kind)
    group, who = raw(brain["group"], np.uint8), raw(brain["who"], "<u4")
    fired = np.unique(who)
    put_in, cells = int((group[who] == 1).sum()), int((group[fired] == 1).sum())
    assert f"every spike of all {brain['neurons']} neurons of the model" in part and "a sample of those that did not" in part and f"{len(fired)} of them fired at least once, for {len(who)} spikes. {put_in} of the spikes" in part
    assert f"({cells} of the {int((group == 1).sum())} motion cells)" in part
    assert f"The wiring carried {len(who) - put_in} spikes into {len(fired) - cells} other\n  neurons" in part
    named = [int((group[fired] == k).sum()) for k in range(2, len(D.GROUPS))]
    assert named == [6, 3, 0, 1, 0] and f"the 6 HS cells, 3 looming detectors, one steering neuron and {int((group[fired] == 0).sum())} neurons not followed here" in part


def test_places_are_clipped_to_what_the_page_can_hold_and_every_watched_group_has_its_colour():
    at = np.array([[0.0, 0, 0], [9000.0, -9000, 2], [0, 0, 1]])
    assert D.places(at).tolist() == [[-30000, -30000, -10], [32000, 32000, 10], [-30000, -30000, 0]]
    eyes, n = two_eyes()
    watched = {"HS left": np.array([n]), "LPLC2 right": np.array([n + 1]), "LC4 left": np.array([n + 2]), "DNa02 right": np.array([n + 3]), "DNp01 left": np.array([n + 4])}
    assert D.groups(n + 6, eyes, watched)[n:].tolist() == [2, 3, 4, 5, 6, 0]
