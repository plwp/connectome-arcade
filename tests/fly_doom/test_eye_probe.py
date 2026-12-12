"""Pictures shown to the eye map at three depths: the arithmetic, on an eye and a network made by hand."""

import json
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import eye_probe as P  # noqa: E402


def small_eye(nx=7, ny=5, pitch=5.0):
    """A flat patch of columns `pitch` micrometres and 3 degrees apart, centred 70 degrees to the right.
    Neurons, a column: 3 receptors, Mi1, Tm1, then T4a-d, then T5a-d (two of each T4a, to test sharing)."""
    xs, ys = np.meshgrid(np.arange(nx) - nx // 2, np.arange(ny) - ny // 2, indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    k = len(xs)
    n = 0

    def take(count):
        nonlocal n
        out = np.arange(n, n + count)
        n += count
        return out

    receptors = tuple(take(3) for _ in range(k))
    mi1, tm1 = take(k), take(k)
    tm1[0] = -1                                      # one column without its Tm1
    t4 = {f"T4{x}": take(k) for x in "abcd"}
    t5 = {f"T5{x}": take(k) for x in "abcd"}
    cols = {name: np.arange(k) for name in (*t4, *t5)}
    return SimpleNamespace(side="right", mi1=mi1, tm1=tm1, receptors=receptors, t4=t4, t5=t5,
                           t4_column={k_: cols[k_] for k_ in t4}, t5_column={k_: cols[k_] for k_ in t5},
                           sheet=np.c_[xs * pitch, ys * pitch], azimuth=70.0 + 3.0 * xs, elevation=3.0 * ys,
                           columns=k, n=n)


def test_a_bar_crosses_the_eye_the_way_its_name_says_and_a_disc_grows_or_shrinks():
    az = np.array([70.0 - 50, 70.0, 70.0 + 50])
    zero = np.zeros(3)
    for phase, dark in ((0.0, 0), (0.5, 1), (1.0, 2)):                    # towards the back: away from straight ahead
        assert P.picture("bar_back", phase, 70.0)(az, zero).tolist() == [float(i != dark) for i in range(3)]
        assert P.picture("bar_front", phase, 70.0)(az, zero).tolist() == [float(i != 2 - dark) for i in range(3)]
        assert P.picture("bar_back", phase, -70.0)(-az, zero).tolist() == [float(i != dark) for i in range(3)]      # the left eye mirrors
    el = np.array([-50.0, 0.0, 50.0])
    mid = np.full(3, 70.0)
    assert P.picture("bar_up", 0.0, 70.0)(mid, el).tolist() == [0.0, 1.0, 1.0]
    assert P.picture("bar_down", 0.0, 70.0)(mid, el).tolist() == [1.0, 1.0, 0.0]
    # the bar is BAR degrees wide with an edge that fades over SOFT degrees
    across = P.picture("bar_back", 0.5, 70.0)(70.0 + np.array([0.0, P.BAR / 2 - P.SOFT, P.BAR / 2, P.BAR / 2 + P.SOFT]), np.zeros(4))
    assert across.tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0])
    out = 70.0 + np.array([0.0, P.R0 + 2 * P.SOFT, P.R1 - 2 * P.SOFT, P.R1 + 2 * P.SOFT])
    assert P.picture("loom", 0.0, 70.0)(out, np.zeros(4)).tolist() == [0.0, 1.0, 1.0, 1.0]
    assert P.picture("loom", 1.0, 70.0)(out, np.zeros(4)).tolist() == [0.0, 0.0, 0.0, 1.0]
    assert P.picture("recede", 0.0, 70.0)(out, np.zeros(4)).tolist() == P.picture("loom", 1.0, 70.0)(out, np.zeros(4)).tolist()
    assert P.picture("loom", 0.5, 70.0)(mid, np.array([0.0, (P.R0 + P.R1) / 2, 60.0])).tolist() == pytest.approx([0.0, 0.5, 1.0])


def test_slopes_are_recovered_from_neighbours():
    eye = small_eye()
    near, solve = P.gradients(eye.sheet)
    assert near.shape == (35, P.NEIGHBOURS) and all(i not in near[i] for i in range(35))
    middle = 17
    assert sorted(np.linalg.norm(eye.sheet[near[middle]] - eye.sheet[middle], axis=1).round(3).tolist()) == pytest.approx([5, 5, 5, 5, 7.071, 7.071])
    field = 0.3 + 0.02 * eye.sheet[:, 0] - 0.05 * eye.sheet[:, 1]
    slope = np.einsum("cik,ck->ci", solve, field[near] - field[:, None])
    assert slope == pytest.approx(np.tile([0.02, -0.05], (35, 1)))


def test_the_receptor_depth_fires_each_column_s_receptors_by_its_brightness():
    eye = small_eye()
    implant = P.Implant(eye, "receptors")
    seen = np.linspace(0, 1, 35)
    cells, strength = implant.drive(seen)
    assert cells.tolist() == np.concatenate(eye.receptors).tolist() == implant.inputs().tolist()
    assert strength.tolist() == pytest.approx(np.repeat(seen, 3).tolist()) and implant.rate() == P.RECEPTOR_HZ
    with pytest.raises(ValueError):
        P.Implant(eye, "optic nerve")


def test_the_relay_depth_fires_mi1_on_brightening_and_tm1_on_darkening_and_fades():
    eye = small_eye()
    implant = P.Implant(eye, "relays")
    first = np.full(35, 0.5)
    cells, strength = implant.drive(first)
    assert cells.tolist() == np.concatenate([eye.mi1, eye.tm1[1:]]).tolist() == implant.inputs().tolist()
    assert not strength.any()                                    # the first picture is not a change
    second = first.copy()
    second[3], second[4], second[0], second[5] = 0.6, 0.3, 0.2, 0.9
    _, strength = implant.drive(second)
    on, off = strength[:35], strength[35:]                       # Tm1 has no column 0: its cells start at column 1
    assert on[3] == pytest.approx(0.1 * P.RELAY_GAIN) and on[5] == 1.0 and on[4] == 0 and on[0] == 0
    assert off[4 - 1] == pytest.approx(0.2 * P.RELAY_GAIN) and off[3 - 1] == 0 and off.sum() == pytest.approx(0.8)
    _, strength = implant.drive(second)                          # nothing changes: what was driven fades by HOLD
    assert strength[3] == pytest.approx(0.4 * P.HOLD) and strength[5] == pytest.approx(P.HOLD)
    assert strength[35 + 3] == pytest.approx(0.8 * P.HOLD) and implant.rate() == P.RELAY_HZ


def _edge(eye, at, along):
    """A dark-to-bright edge at `at` micrometres along `along` (bright beyond it), 10 micrometres soft."""
    return np.clip((eye.sheet @ np.array(along, float) - at) / 10.0 + 0.5, 0, 1)


@pytest.mark.parametrize("letter, along", [("a", (1, 0)), ("b", (-1, 0)), ("c", (0, 1)), ("d", (0, -1))])
def test_the_motion_depth_fires_the_cells_whose_direction_the_picture_moves_in(letter, along):
    eye = small_eye()
    for bright_side, kind in ((-1, "T4"), (1, "T5")):
        # bright_side -1: bright is behind the edge, so an edge moving along `along` brightens what it passes (T4)
        implant = P.Implant(eye, "motion")
        shade = lambda at: _edge(eye, at, along) if bright_side == 1 else 1 - _edge(eye, at, along)
        cells, strength = implant.drive(shade(-4.0))
        assert sorted(cells.tolist()) == sorted(implant.inputs().tolist()) and not strength.any()
        assert cells.tolist() == np.concatenate([eye.t4[f"T4{x}"] if t == "T4" else eye.t5[f"T5{x}"] for x in "abcd" for t in ("T4", "T5")]).tolist()
        cells, strength = implant.drive(shade(4.0))                  # the edge has moved 8 micrometres along `along`
        fired = {name: float(strength[np.isin(cells, group)].sum()) for name, group in {**eye.t4, **eye.t5}.items()}
        assert fired[kind + letter] > 1.0
        other = "T5" if kind == "T4" else "T4"
        opposite = dict(a="b", b="a", c="d", d="c")[letter]
        assert fired[kind + opposite] == 0 and all(fired[other + x] == 0 for x in "abcd"), fired
        # across the motion: a little, from the slopes at the patch's border, where neighbours lie to one side
        assert all(v < 0.1 * fired[kind + letter] for name, v in fired.items() if name != kind + letter), fired
    assert implant.rate() == P.MOTION_HZ


def test_motion_at_an_angle_drives_a_cell_by_the_square_of_the_cosine_however_strong_it_is():
    eye = small_eye(nx=9, ny=9)
    middle = 40
    for angle in (0, 30, 60, 90, 135):
        along = (np.cos(np.radians(angle)), np.sin(np.radians(angle)))
        for step in (2.0, 8.0):                                      # a slow edge and a fast one: both saturate, the ratio holds
            # (to a few hundredths: the slope is a fit through six neighbours of an edge that is not a plane)
            implant = P.Implant(eye, "motion")
            implant.drive(1 - _edge(eye, -step / 2, along))
            cells, strength = implant.drive(1 - _edge(eye, step / 2, along))
            at = lambda name: float(strength[cells == eye.t4[name][middle]][0])
            assert at("T4a") == pytest.approx(max(0, np.cos(np.radians(angle))) ** 2, abs=0.05), (angle, step)
            assert at("T4c") == pytest.approx(max(0, np.sin(np.radians(angle))) ** 2, abs=0.05)
            assert at("T4b") == pytest.approx(max(0, -np.cos(np.radians(angle))) ** 2, abs=0.05) and at("T4d") == pytest.approx(max(0, -np.sin(np.radians(angle))) ** 2, abs=0.05)
    implant = P.Implant(eye, "motion")                               # a faint change drives in proportion
    implant.drive(1 - _edge(eye, 0.0, (1, 0)))
    cells, strength = implant.drive(1 - _edge(eye, 0.0001, (1, 0)))
    assert 0 < float(strength[cells == eye.t4["T4a"][middle]][0]) < 0.05


def test_a_motion_cell_is_driven_by_the_column_it_belongs_to():
    eye = small_eye()                                                # columns 12, 17 and 22 sit at -5, 0 and +5 micrometres, mid-height
    eye.t4["T4a"] = np.append(eye.t4["T4a"], eye.n)                  # a second T4a in column 22
    eye.t4_column["T4a"] = np.append(eye.t4_column["T4a"], 22)
    eye.t4_column["T4a"][12], eye.t4_column["T4a"][17] = 17, 12      # and two that have changed places
    eye.t5_column["T5a"] = eye.t5_column["T5a"].copy()
    eye.t5_column["T5a"][12], eye.t5_column["T5a"][22] = 22, 12
    shade = lambda at: np.clip((eye.sheet[:, 0] - at) / 14.0 + 0.5, 0, 1) ** 2          # an uneven edge moved a little: each column is driven by its own amount, none fully
    plain = P.Implant(small_eye(), "motion")
    for implant, bright_behind in ((P.Implant(eye, "motion"), True), (plain, True)):
        implant.drive(1 - shade(-0.05))
        implant.cells, implant.got = implant.drive(1 - shade(0.05))
    mine, want = P.Implant(eye, "motion"), plain.got[:35]
    mine.drive(1 - shade(-0.05))
    cells, strength = mine.drive(1 - shade(0.05))
    assert len({round(float(want[k]), 6) for k in (12, 17, 22)}) == 3 and min(want[12], want[17], want[22]) > 0.001
    got = strength[:36]                                              # T4a comes first
    assert got[35] == want[22] and got[12] == want[17] and got[17] == want[12]
    assert np.delete(got[:35], [12, 17]).tolist() == np.delete(want, [12, 17]).tolist()
    # the same for T5: a bright edge behind it darkens what it passes
    mine, plain = P.Implant(eye, "motion"), P.Implant(small_eye(), "motion")
    for implant in (mine, plain):
        implant.drive(shade(-0.05))
        implant.cells, implant.got = implant.drive(shade(0.05))
    t5 = lambda implant: implant.got[np.isin(implant.cells, eye.t5["T5a"])]
    want, got = t5(plain), t5(mine)
    assert len({round(float(want[k]), 6) for k in (12, 22)}) == 2 and min(want[12], want[22]) > 0.001
    assert got[12] == want[22] and got[22] == want[12] and np.delete(got, [12, 22]).tolist() == np.delete(want, [12, 22]).tolist()


class Net:
    """Stands in for the model: every kicked cell fires, and with it any cell `wired` behind it."""

    def __init__(self, n, wired=None):
        self.wired = wired or {}
        self.n, self._rfc = n, np.full(n, 7, np.int16)
        self.kicks, self.resets, self.steps, self.pending = [], 0, [], np.array([], np.int64)
        self.unrested = None

    def reset(self):
        self.resets += 1

    def no_refractory(self, cells):
        self._rfc[cells] = 0
        self.unrested = np.array(cells)

    def kick(self, cells):
        self.kicks.append(np.array(cells))
        self.pending = np.concatenate([self.pending, cells])

    def run(self, steps):
        self.steps.append(steps)
        who, self.pending = self.pending, np.array([], np.int64)
        behind = [d for c in who.tolist() for d in self.wired.get(c, ())]
        return steps, np.concatenate([who, np.array(behind, np.int64)]), None


def test_a_showing_drives_the_model_slice_by_slice_and_records_what_fired(monkeypatch):
    monkeypatch.setattr(P, "TICKS", 12)
    monkeypatch.setattr(P, "SETTLE", 3)
    eye = small_eye()
    # behind the wiring: each T4a of the middle row fires one cell further in, twice; nothing fires the relays
    row = eye.t4["T4a"][2::5]
    net = Net(eye.n + 2, {int(c): (eye.n, eye.n) for c in row})
    watched = {"first": eye.t4["T4a"][:5], "none": np.array([], np.int64), "relay": eye.mi1[10:12], "deep": np.array([eye.n, eye.n + 1])}
    got = P.run(net, eye, watched, "motion", "bar_back", seed=4)
    assert net.resets == 1 and net.steps == [P.STEPS // P.SLICES] * (15 * P.SLICES) and sum(net.steps) == 15 * P.STEPS
    assert sorted(net.unrested.tolist()) == sorted(P.Implant(eye, "motion").inputs().tolist())
    assert (net._rfc == 7).all()                                  # the refractory periods are put back afterwards
    assert got["kinds"] == ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"]
    assert got["saw"].shape == (15, 35) and got["motion"].shape == (15, 8, 35) and got["counts"].shape == (15, 4)
    # the picture is held still for SETTLE ticks, then the bar crosses in TICKS
    centre = float(np.median(eye.azimuth))
    for t, phase in ((0, 0.0), (3, 0.0), (4, 1 / 11), (14, 1.0)):
        assert got["saw"][t].tolist() == np.round(255 * P.picture("bar_back", phase, centre)(eye.azimuth, eye.elevation)).astype(int).tolist()
    assert not got["kicked"][:4].any() and got["kicked"][4:].sum() > 50
    # every kicked cell fired once: the record by kind and column is the kicks, tick by tick
    assert got["motion"].sum() == got["kicked"].sum() == sum(len(k) for k in net.kicks)
    kicked = np.concatenate(net.kicks)
    for i, name in enumerate(got["kinds"]):
        cells = eye.t4[name] if name in eye.t4 else eye.t5[name]
        assert got["motion"][:, i].sum(axis=0).tolist() == [int((kicked == c).sum()) for c in cells]
    assert got["counts"][:, 0].sum() == int(np.isin(kicked, watched["first"]).sum()) and not got["counts"][:, 1:3].any()
    # the cell further in was never asked to fire: its spikes are the network's, counted in the tick they happen
    deep = 2 * int(np.isin(kicked, row).sum())
    assert got["counts"][:, 3].sum() == deep > 10 and deep not in (0, got["kicked"].sum())
    assert got["counts"][:, 3].tolist() == [2 * int(x) for x in got["motion"][:, 0, 2::5].sum(axis=1)]
    back, front = got["motion"][:, 0].sum(), got["motion"][:, 1].sum()           # a dark bar moving back: T4a and T5a, not b
    assert back > 20 and front == 0 and got["motion"][:, 4].sum() > 20
    watched.pop("deep")
    again = P.run(Net(eye.n), eye, watched, "motion", "bar_back", seed=4)
    assert (again["motion"] == got["motion"]).all()
    other = P.run(Net(eye.n), eye, watched, "motion", "bar_back", seed=5)
    assert (other["motion"] != got["motion"]).any() and (other["saw"] == got["saw"]).all()


def test_motion_cells_the_network_fires_are_recorded_though_nothing_asked_them_to(monkeypatch):
    monkeypatch.setattr(P, "TICKS", 12)
    monkeypatch.setattr(P, "SETTLE", 3)
    eye = small_eye()
    # behind the wiring: column 17's first receptor fires that column's T4a, and column 3's fires column 30's T5d twice
    a, d = int(eye.t4["T4a"][17]), int(eye.t5["T5d"][30])
    net = Net(eye.n, {int(eye.receptors[17][0]): (a,), int(eye.receptors[3][0]): (d, d)})
    got = P.run(net, eye, {"that": np.array([a])}, "receptors", "bar_back", seed=2)
    kicked = np.concatenate(net.kicks)
    assert not np.isin(kicked, np.concatenate(list(eye.t4.values()) + list(eye.t5.values()))).any()      # only receptors are asked
    first, second = int((kicked == eye.receptors[17][0]).sum()), int((kicked == eye.receptors[3][0]).sum())
    assert first > 5 and second > 5 and first != 2 * second
    kinds = got["kinds"]
    assert got["motion"][:, kinds.index("T4a"), 17].sum() == first and got["motion"][:, kinds.index("T5d"), 30].sum() == 2 * second
    assert got["motion"].sum() == first + 2 * second and got["counts"][:, 0].sum() == first
    assert got["kicked"].sum() == len(kicked) > 10 * got["motion"].sum()


def test_the_chance_of_a_spike_follows_the_depth_s_rate():
    eye = small_eye()
    net = Net(eye.n)
    old = (P.TICKS, P.SETTLE)
    P.TICKS, P.SETTLE = 200, 0
    try:
        got = P.run(net, eye, {}, "receptors", "loom", seed=1)
    finally:
        P.TICKS, P.SETTLE = old
    expected = (got["saw"] / 255.0).sum() * 3 * P.RECEPTOR_HZ * P.TICK_MS / 1000          # three receptors a column
    assert got["kicked"].sum() == pytest.approx(expected, rel=0.03)
    assert got["motion"].sum() == 0


def test_indexes_and_their_intervals():
    assert P.index(30, 10) == 0.5 and P.index(0, 5) == -1.0 and P.index(0, 0) is None
    assert P.spread([0.5]) == dict(mean=0.5, low=None, high=None, repeats=1)
    assert P.spread([0.5, None, 0.1]) is None and P.spread([]) is None
    got = P.spread([0.1, 0.2, 0.3, 0.2])
    half = 3.182 * np.std([0.1, 0.2, 0.3, 0.2], ddof=1) / 2
    assert got == dict(mean=0.2, low=round(0.2 - half, 3), high=round(0.2 + half, 3), repeats=4)
    five = [0.1, 0.4, 0.2, 0.3, 0.5]                               # the probe's own count of repeats
    half = 2.776 * np.std(five, ddof=1) / np.sqrt(5)
    assert P.spread(five) == dict(mean=0.3, low=round(0.3 - half, 3), high=round(0.3 + half, 3), repeats=5)
    assert [round(P.spread(list(np.arange(k) / 10.0))["high"] - (k - 1) / 20, 3) for k in (2, 3, 6, 10)] == \
        [round(t * np.std(np.arange(k) / 10.0, ddof=1) / np.sqrt(k), 3) for k, t in ((2, 12.706), (3, 4.303), (6, 2.571), (10, 2.262))]
    assert P.spread([0.0] * 10)["repeats"] == 10
    with pytest.raises(ValueError):
        P.spread([0.0] * 11)


def _result(kinds, motion_by_kind, counts):
    motion = np.zeros((P.SETTLE + 2, len(kinds), 3), np.uint8)
    motion[0] = 9                                                   # during the settling: not counted
    for i, v in enumerate(motion_by_kind):
        motion[P.SETTLE, i, 0], motion[P.SETTLE + 1, i, 2] = v // 2, v - v // 2
    c = np.zeros((P.SETTLE + 2, len(counts)), np.int32)
    c[0], c[P.SETTLE + 1] = 5, counts
    k = np.zeros(P.SETTLE + 2, np.int32)
    k[0], k[P.SETTLE] = 100, sum(motion_by_kind)
    return dict(motion=motion, counts=c, kicked=k, kinds=list(kinds), saw=None)


def test_the_summary_scores_each_kind_against_its_own_direction_within_each_repeat():
    kinds = ["T4a", "T4b", "T4c", "T4d"]
    table = {  # stimulus -> repeat -> spikes by kind, watched counts (loomer, other)
        "bar_back": ([30, 4, 0, 6], [20, 4, 0, 6]), "bar_front": ([10, 12, 0, 6], [20, 12, 0, 6]),
        "bar_up": ([1, 1, 0, 9], [1, 1, 0, 9]), "bar_down": ([1, 1, 0, 3], [1, 1, 0, 3]),
        "loom": ([0, 0, 0, 0], [0, 0, 0, 0]), "recede": ([0, 0, 0, 0], [0, 0, 0, 0])}
    watched = {"loom": ([8, 0], [6, 0]), "recede": ([2, 0], [2, 0]), "bar_back": ([1, 9], [1, 6]), "bar_front": ([1, 3], [1, 2])}
    results = {("motion", s, z): _result(kinds, table[s][z], watched.get(s, ([1, 0], [1, 0]))[z]) for s in P.STIMULI for z in (0, 1)}
    results[("relays", "loom", 0)] = "not a whole depth: left out"
    got = P.summary(results, ("loomer", "other"))
    assert list(got) == ["motion"] and got["motion"]["repeats"] == 2
    m = got["motion"]
    assert m["spikes"]["T4a"] == dict(bar_back=50, bar_front=30, bar_up=2, bar_down=2, loom=0, recede=0)
    assert m["kicked"]["bar_back"] == 40 + 30
    assert m["direction_index"]["T4a"] == P.spread([0.5, 0.0])                 # back against front, each repeat
    assert m["direction_index"]["T4b"] == P.spread([0.5, 0.5])                 # front against back
    assert m["direction_index"]["T4c"] is None                                 # it never fired
    assert m["direction_index"]["T4d"] == P.spread([-0.5, -0.5])               # down against up: it prefers the wrong way
    assert m["watched"]["loomer"] == dict(spikes=dict(bar_back=2, bar_front=2, bar_up=2, bar_down=2, loom=14, recede=4),
                                          loom_index=P.spread([0.6, 0.5]), back_index=P.spread([0.0, 0.0]))
    assert m["watched"]["other"]["loom_index"] is None and m["watched"]["other"]["back_index"] == P.spread([0.5, 0.5])
    assert m["watched"]["other"]["spikes"]["bar_back"] == 15
    json.dumps(got)


def test_the_command_runs_every_showing_and_writes_the_record(monkeypatch, tmp_path):
    eye = small_eye()
    eye.l1 = eye.l2 = eye.mi1
    eye.fit = dict(radius_um=1.0)
    kind = np.full(eye.n, "", dtype=object)
    side = np.full(eye.n, "right", dtype=object)
    kind[eye.mi1[:4]] = "LPLC2"
    side[eye.mi1[3]] = "left"
    monkeypatch.setattr(P.E, "_table", lambda: (None, kind, side, None))
    monkeypatch.setattr(P.E, "build", lambda s, table: eye if s == "right" else None)
    from dives.spiking import brains
    asked = []
    monkeypatch.setattr(brains, "fly", lambda *a: (asked.append(a), SimpleNamespace(net=Net(eye.n)))[1])
    monkeypatch.setattr(P, "TICKS", 6)
    monkeypatch.setattr(P, "SETTLE", 2)
    seen = []
    run = P.run
    monkeypatch.setattr(P, "run", lambda *a: (seen.append(a[3:]), run(*a))[1])
    out = tmp_path / "deep" / "probe.npz"
    assert P.main([str(out), "--levels", "relays,motion", "--seeds", "2"]) == 0
    assert seen == [(level, s, z) for level in ("relays", "motion") for s in P.STIMULI for z in (0, 1)]
    assert asked == [("real", 0, "off")]                           # the fly's own wiring, once, with learning off
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["side"] == "right" and meta["kinds"][0] == "T4a" and meta["fit"] == dict(radius_um=1.0)
    assert meta["watched"]["LPLC2"] == 3 and meta["watched"]["LC4"] == 0 and list(meta["watched"]) == list(P.WATCHED)
    assert meta["placed"] == dict(columns=35, l1=35, l2=35, tm1=34, with_receptors=35, receptors=105,
                                  **{f"T{t}{x}": 35 for t in "45" for x in "abcd"})
    assert list(meta["summary"]) == ["relays", "motion"] and meta["summary"]["motion"]["repeats"] == 2
    z = np.load(out)
    assert z["azimuth"].tolist() == eye.azimuth.tolist() and z["sheet"].shape == (35, 2)
    first = run(Net(eye.n), eye, {name: np.flatnonzero((kind == name) & (side == "right")) for name in P.WATCHED}, "motion", "bar_up", 0)
    assert (z["motion.bar_up.motion"] == first["motion"]).all() and (z["motion.bar_up.saw"] == first["saw"]).all()
    assert (z["motion.bar_up.counts"] == first["counts"]).all() and "motion.bar_up.kinds" not in z


def _stored():
    from pathlib import Path
    dive = Path(__file__).resolve().parents[2] / "dives" / "2026-fly-connectome-doom"
    return dive, json.loads((dive / "findings" / "data" / "eye_probe_right.json").read_text())


def _rows(text, heading):
    part = text[text.index(heading):]
    lines = part[part.index("\n|"):].lstrip("\n").split("\n\n")[0].splitlines()
    return [[c.strip() for c in line.strip("|").split("|")] for line in lines[1:]]


def _quoted(cell, s):
    """A table cell "0.057 (0.027 to 0.088)" against a stored mean and interval."""
    import re
    if s["low"] == s["high"] == s["mean"]:
        return float(cell) == s["mean"]
    return [float(x) for x in re.fullmatch(r"(-?[\d.]+) \((-?[\d.]+) to (-?[\d.]+)\)", cell).groups()] == [s["mean"], s["low"], s["high"]]


def test_the_write_up_quotes_the_stored_probe():
    dive, d = _stored()
    text = (dive / "findings" / "eye.md").read_text()
    placed, fit, summary = d["placed"], d["fit"], d["summary"]
    assert d["side"] == "right" and all(summary[level]["repeats"] == 5 for level in P.LEVELS)
    got = dict((r[0], r[1]) for r in _rows(text, "| right eye | placed |"))
    assert got == {"columns (Mi1)": str(placed["columns"]), "with an L1": str(placed["l1"]), "with an L2": str(placed["l2"]),
                   "with a Tm1": str(placed["tm1"]), "with at least one photoreceptor": str(placed["with_receptors"]),
                   "photoreceptors placed": str(placed["receptors"]),
                   "T4a, T4b, T4c, T4d": ", ".join(str(placed[f"T4{x}"]) for x in "abcd"),
                   "T5a, T5b, T5c, T5d": ", ".join(str(placed[f"T5{x}"]) for x in "abcd")}
    assert f"radius {fit['radius_um']}\nmicrometres; the points sit {fit['residual_um']} micrometres off it" in text
    for name, cells, offset in _rows(text, "| kind | cells | offset (back, up) |"):
        assert int(cells) == fit["cells"][name] and [float(x) for x in offset.split(",")] == fit["offsets_um"][name]
    assert f"(cosine {fit['a_against_b']:.2f})" in text and f"nearly so ({fit['c_against_d']:.2f})" in text and fit["handed"] == 1.0
    assert min(fit["agreement"].values()) == 0.50 and max(fit["agreement"].values()) == 0.64 and "(0.50 to 0.64 on a scale" in text
    rows = {r[0]: r for r in _rows(text, "| depth | direction index: T4a |")}
    assert all(v is None for v in summary["receptors"]["direction_index"].values()) and set(rows["photoreceptors"][1:]) == {"no spikes"}
    assert sum(sum(v.values()) for v in summary["receptors"]["spikes"].values()) == 0
    for level in ("relays", "motion cells"):
        index = summary[level.split()[0]]["direction_index"]
        for cell, name in zip(rows[level][1:5], ("T4a", "T4b", "T4c", "T4d")):
            import re
            want = index[name]
            assert [round(float(x), 3) for x in re.fullmatch(r"(-?[\d.]+) \((-?[\d.]+) to (-?[\d.]+)\)", cell).groups()] == [want["mean"], want["low"], want["high"]]
    t5 = [summary["motion"]["direction_index"][f"T5{x}"]["mean"] for x in "abcd"]
    assert rows["motion cells"][5] == f"{min(t5):.3f} to {max(t5):.3f}"
    t5_relays = [summary["relays"]["direction_index"][f"T5{x}"] for x in "abcd"]          # too few spikes for an index, or one that takes in zero
    assert all(v is None or v["low"] < 0 < v["high"] for v in t5_relays) and rows["relays"][5] == "next to no spikes"
    t5_spikes = sum(sum(summary["relays"]["spikes"][f"T5{x}"].values()) for x in "abcd")
    assert f"({t5_spikes} spikes over every showing)" in text and t5_spikes < 100
    a = summary["relays"]["spikes"]["T4a"]
    assert f"T4a: {a['bar_back']} spikes to the bar moving back, {a['bar_front']} to the bar moving front" in text
    assert 2.9e6 < summary["receptors"]["kicked"]["bar_back"] < 3.1e6
    down = {r[0].split(" ")[0].rstrip(","): r for r in _rows(text, "| cells | bar to back |")}
    watched = summary["motion"]["watched"]
    for name, row in down.items():
        w = watched[name]
        assert [int(x) for x in row[1:7]] == [w["spikes"][s] for s in P.STIMULI], name
        assert _quoted(row[7], w["back_index"]), name
        assert f"({d['watched'][name]} cell" in row[0]
    assert set(down) == {"HSN", "HSE", "HSS", "LPLC2", "DNa02"}
    lp = watched["LPLC2"]["spikes"]
    assert f"gave {lp['loom']} spike to the growing\n  disc and {lp['recede']} to the shrinking one, and {lp['bar_up']} to an upward bar" in text
    assert lp["loom"] == 1 and "LPLC2 gave one spike to a growing disc and LC4 none" in text
    dn = watched["DNa02"]["spikes"]
    assert f"({dn['bar_front']} against {dn['bar_back']})" in text
    t4a = summary["motion"]["spikes"]["T4a"]
    assert f"(T4a: {t4a['bar_back']} spikes to the bar moving back, {t4a['bar_up']} to the bar\n  moving up, {t4a['bar_front']} to the bar moving front)" in text
    assert all(summary["motion"]["kicked"][s] == sum(v[s] for v in summary["motion"]["spikes"].values()) for s in P.STIMULI)
    assert sum(watched["LC4"]["spikes"].values()) == 0
    relays = summary["relays"]["watched"]
    bars = [relays["DNp01"]["spikes"][s] for s in P.STIMULI[:4]]
    assert all(sum(relays[n]["spikes"].values()) <= 2 for n in down) and f"DNp01 gave {min(bars)} to\n  {max(bars)} spikes to each bar" in text
    assert f"({fit['tm1_by_mi1']} of the right eye's Tm1 cells" in text


def test_the_replay_page_holds_the_stored_recording_s_first_repeat(tmp_path):
    import base64
    import gzip
    import importlib.util
    dive, d = _stored()
    spec = importlib.util.spec_from_file_location("eye_build_view", dive / "eye" / "build_view.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    kinds = [f"T{t}{x}" for t in "45" for x in "abcd"]
    rng = np.random.default_rng(0)
    arrays = dict(azimuth=np.array([10.04, 20.0, 30.0]), elevation=np.array([-1.0, 0.0, 1.26]), sheet=np.zeros((3, 2)))
    for s in P.STIMULI:
        arrays[f"motion.{s}.saw"] = rng.integers(0, 255, (4, 3)).astype(np.uint8)
        arrays[f"motion.{s}.motion"] = rng.integers(0, 200, (4, 8, 3)).astype(np.uint8)
        arrays[f"motion.{s}.counts"] = rng.integers(0, 9, (4, 2)).astype(np.int32)
    np.savez(tmp_path / "p.npz", **arrays)
    meta = dict(side="right", kinds=kinds, watched={"HSN": 1, "LPLC2": 102}, fit=dict(radius_um=1.0),
                summary=dict(motion=dict(marker=1), relays=dict(marker=2)))
    (tmp_path / "p.json").write_text(json.dumps(meta))
    got = B.data(tmp_path / "p.npz")
    assert got["side"] == "right" and got["columns"] == 3 and got["watched"] == ["HSN", "LPLC2"] and got["cells"] == meta["watched"]
    assert got["azimuth"] == [10.0, 20.0, 30.0] and got["elevation"] == [-1.0, 0.0, 1.3] and got["summary"] == dict(marker=1)
    unpack = lambda text, shape: np.frombuffer(gzip.decompress(base64.b64decode(text)), np.uint8).reshape(shape)
    for s in P.STIMULI:
        st = got["stimuli"][s]
        assert st["ticks"] == 4 and st["counts"] == arrays[f"motion.{s}.counts"].tolist()
        assert (unpack(st["saw"], (4, 3)) == arrays[f"motion.{s}.saw"]).all()
        m = arrays[f"motion.{s}.motion"].astype(int)
        want = np.stack([np.minimum(m[:, i] + m[:, 4 + i], 255) for i in range(4)], axis=1)        # T4 and T5 of a direction together
        assert (unpack(st["motion"], (4, 4, 3)) == want).all() and want.max() == 255
    # the committed page is the template with a recording in it whose totals are the stored summary's
    page = (dive / "eye" / "index.html").read_text()
    template = (dive / "eye" / "template.html").read_text()
    head, tail = template.split("/*DATA*/null")
    assert page.startswith(head) and page.endswith(tail)
    inside = json.loads(page[len(head):len(page) - len(tail)])
    assert inside["summary"] == d["summary"]["motion"] and inside["fit"] == d["fit"] and inside["cells"] == d["watched"]
    assert inside["columns"] == d["placed"]["columns"] and sorted(inside["stimuli"]) == sorted(P.STIMULI)
    assert all(inside["stimuli"][s]["ticks"] == P.SETTLE + P.TICKS for s in P.STIMULI)
    ticks, k, names = P.SETTLE + P.TICKS, inside["columns"], inside["watched"]
    az, el = np.array(inside["azimuth"]), np.array(inside["elevation"])
    for s in P.STIMULI:
        st = inside["stimuli"][s]
        saw, motion, counts = unpack(st["saw"], (ticks, k)), unpack(st["motion"], (ticks, 4, k)), np.array(st["counts"])
        # what the columns saw is the picture, to the tenth of a degree the page keeps directions to
        for t in (0, P.SETTLE + 30, ticks - 1):
            want = 255 * P.picture(s, max(0, t - P.SETTLE) / (P.TICKS - 1), float(np.median(az)))(az, el)
            assert np.abs(saw[t].astype(int) - want).max() <= 6
        assert counts.shape == (ticks, len(names)) and not motion[:P.SETTLE].any()
        # the first repeat's spikes: some, and no more than the five repeats together
        five = [sum(d["summary"]["motion"]["spikes"][f"T{t}{x}"][s] for t in "45") for x in "abcd"]
        first = motion[P.SETTLE:].sum(axis=(0, 2)).tolist()
        assert all(0.1 * b <= a <= 0.3 * b for a, b in zip(first, five) if b > 500), (s, first, five)
        for j, name in enumerate(names):
            assert counts[P.SETTLE:, j].sum() <= d["summary"]["motion"]["watched"][name]["spikes"][s]
    # the motion sits where the bar is: cells firing for "towards the back" are in columns at the bar, tick by tick
    centre = float(np.median(az))
    for s, letter, along in (("bar_back", 0, az - centre), ("bar_front", 1, centre - az), ("bar_up", 2, el), ("bar_down", 3, -el)):
        motion = unpack(inside["stimuli"][s]["motion"], (ticks, 4, k))
        for t in range(P.SETTLE + 20, ticks - 20, 10):
            bar = -P.SPAN + 2 * P.SPAN * (t - P.SETTLE) / (P.TICKS - 1)
            firing = np.repeat(along, motion[t, letter])
            assert len(firing) > 20 and abs(np.median(firing) - bar) < P.BAR, (s, t, np.median(firing), bar)
    hse = np.array(inside["stimuli"]["bar_back"]["counts"])[P.SETTLE:, names.index("HSE")].sum()
    assert 60 <= hse <= 140                                        # about a fifth of the 515 over five repeats
