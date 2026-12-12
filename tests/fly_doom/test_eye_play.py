"""Doom through the model's own eyes: the room cast onto the columns, what is fired, and the step read off."""

import importlib.util
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from dives.fly_doom import eye_doom as D  # noqa: E402
from dives.fly_doom import eye_play as Y  # noqa: E402
from dives.fly_doom.game import LEFT, RIGHT, STAY  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ED = _load("eye_doom_tests_for_play", HERE / "test_eye_doom.py")
T = ED.T


def test_a_fireball_s_place_is_taken_from_the_player_s_eye():
    info = dict(px=-416.0, py=384.0, objects=[[5, "DoomImpBall", -280.9, 459.4, 32.0], [4, "DoomImp", 64.0, 209.2, 0.0],
                                              [3, "DoomPlayer", -416.0, 384.0, 0.0], [9, "DoomImpBall", -400.0, 300.0, 40.0]])
    got = Y.balls(info)
    assert got == [pytest.approx((135.1, 75.4, 32.0 + 4.0 - 41.0)), pytest.approx((16.0, -84.0, 3.0))]     # ahead, to the left, up
    assert Y.balls(dict(px=0, py=0, objects=[])) == []


def test_the_room_is_bright_but_for_a_disc_where_each_ball_is_as_large_as_it_looks():
    az, el = np.meshgrid(np.arange(-90.0, 91.0), np.arange(-45.0, 46.0))
    nothing = Y.room([])(az, el)
    assert nothing.shape == az.shape and (nothing == 1).all()
    ahead = Y.room([(100.0, 0.0, 0.0)], radius=10.0, soft=1.0)(az, el)
    wide = np.degrees(np.arcsin(0.1))                                  # 5.7 degrees: its radius as seen from 100 away
    off = np.hypot(az, el)
    assert ahead[45, 90] == 0 and (az[45, 90], el[45, 90]) == (0, 0) and (ahead[off < wide - 1] == 0).all() and (ahead[off > wide + 1] == 1).all()
    near = Y.room([(30.0, 0.0, 0.0)], radius=10.0, soft=1.0)(az, el)
    assert (near < 0.5).sum() > 8 * (ahead < 0.5).sum()                 # three times nearer: about ten times the patch of sky
    # to the left is a negative azimuth; up is a positive elevation
    left = Y.room([(100.0, 100.0, 0.0)], radius=10.0)(az, el)
    row, col = np.unravel_index(left.argmin(), left.shape)
    assert abs(az[row, col] + 45) <= 3 and abs(el[row, col]) <= 3
    up = Y.room([(100.0, 0.0, 100.0)], radius=10.0)(az, el)
    row, col = np.unravel_index(up.argmin(), up.shape)
    assert abs(el[row, col] - 44) <= 3 and abs(az[row, col]) <= 4
    both = Y.room([(100.0, 100.0, 0.0), (100.0, 0.0, 0.0)], radius=10.0, soft=1.0)(az, el)
    assert (both == np.minimum(Y.room([(100.0, 100.0, 0.0)], radius=10.0, soft=1.0)(az, el), ahead)).all()
    assert (Y.room([(3.0, 0.0, 0.0)], radius=10.0)(az, el) == 0).all()   # upon the eye
    assert (Y.BALL_RADIUS, Y.BALL_MIDDLE, Y.EYE_HEIGHT) == (8.0, 4.0, 41.0)


def test_a_dimming_cell_sits_in_the_column_that_gives_it_most():
    # neurons: 0-2 Mi1 of columns 0-2; 3 an L1 (column 1); 4 an L2 (column 2); 5 a Tm1 (column 0);
    # 6 a Tm2 hearing column 0 once and column 2 twice; 7 a T2 hearing only the Tm1; 8 a Tm4 hearing nothing placed;
    # 9 a Tm2 of the other side; 10 a Tm9 (not one of the five); 11 a TmY3 hearing columns 1 and 2 alike
    kind = np.array(["Mi1", "Mi1", "Mi1", "L1", "L2", "Tm1", "Tm2", "T2", "Tm4", "Tm2", "Tm9", "TmY3"], dtype=object)
    side = np.array(["right"] * 9 + ["left"] + ["right"] * 2, dtype=object)
    pre = np.array([0, 2, 4, 5, 10, 1, 0, 1, 2, 3, 6])
    post = np.array([6, 6, 6, 7, 8, 9, 10, 11, 11, 11, 7])
    weight = np.array([3, 2, -2, 5, 9, 9, 9, 4, -4, 1, 50])
    con = SimpleNamespace(n=12, pre=pre, post=post, weight=weight)
    eye = SimpleNamespace(side="right", columns=3, mi1=np.array([0, 1, 2]), l1=np.array([-1, 3, -1]), l2=np.array([-1, -1, 4]),
                          tm1=np.array([5, -1, -1]))
    cells, columns = Y.dimming_cells((con, kind, side, None), eye)
    assert cells.tolist() == [6, 7, 11] and columns.tolist() == [2, 0, 1]      # by synapses whatever their sign; the L1 tips 11 to column 1
    assert Y.DIM_TYPES == ("Tm2", "Tm4", "Tm3", "T2", "TmY3")


def test_more_spikes_on_the_left_over_four_tics_is_a_step_to_the_right():
    window = deque(maxlen=Y.WINDOW_TICS)
    assert Y.WINDOW_TICS == 4
    got = [Y.step(window, left, right) for left, right in ((0, 0), (3, 0), (0, 1), (0, 0), (0, 0), (0, 0), (0, 2), (0, 0))]
    assert got == [STAY, RIGHT, RIGHT, RIGHT, RIGHT, LEFT, LEFT, LEFT]          # the 3 leaves the window after four tics
    window = deque(maxlen=Y.WINDOW_TICS)
    assert [Y.step(window, left, right, swap=True) for left, right in ((2, 0), (0, 0), (0, 5), (1, 1))] == [LEFT, LEFT, RIGHT, RIGHT]
    assert (LEFT, STAY, RIGHT) == (-1, 0, 1)


def _dims(eyes):
    """One dimming cell a column for each eye, numbered after every other neuron."""
    n = eyes["left"].n
    out = {}
    for s in ("left", "right"):
        k = eyes[s].columns
        out[s] = (np.arange(n, n + k), np.arange(k))
        n += k
    return out, n


def test_sight_fires_the_dimming_cells_where_a_column_darkens_and_the_motion_cells_as_the_probe_does():
    eyes, _ = ED.two_eyes()
    dims, n = _dims(eyes)
    sight = Y.Sight(eyes, dims, seed=5)
    k = eyes["right"].columns
    assert sorted(sight.inputs().tolist()) == sorted(np.concatenate(
        [np.concatenate(list(e.t4.values()) + list(e.t5.values())) for e in eyes.values()] + [dims["left"][0], dims["right"][0]]).tolist())
    bright = lambda az, el: np.ones(np.shape(az))
    spot = lambda depth: (lambda az, el: 1.0 - depth * ((np.abs(az - 20.0) < 1.6) & (np.abs(el) < 1.6)))     # the right eye's column at 20 degrees, level
    first = sight.drive(bright)
    assert [len(c) for c, _ in first] == [8 * k, k, 8 * k, k]     # motion left, dimming left, motion right, dimming right
    assert all((chance == 0).all() for _, chance in first)                                   # the first picture changes nothing
    per_slice = D.TICK_MS / 1000 / D.SLICES
    faint = sight.drive(spot(0.05))
    here = int(np.flatnonzero((np.abs(eyes["right"].azimuth - 20.0) < 1.6) & (np.abs(eyes["right"].elevation) < 1.6))[0])
    assert (faint[1][1] == 0).all()                                                          # nothing in the left eye
    want = np.zeros(k)
    want[here] = 0.05 * Y.DIM_GAIN * Y.DIM_HZ * per_slice
    assert faint[3][1] == pytest.approx(want) and faint[3][0].tolist() == dims["right"][0].tolist()
    dark = sight.drive(spot(1.0))
    assert dark[3][1][here] == pytest.approx(Y.DIM_HZ * per_slice)                           # never more than the full rate
    held = sight.drive(spot(1.0))                                                            # no darker: the drive fades
    assert held[3][1][here] == pytest.approx(D.HOLD * Y.DIM_HZ * per_slice)
    lighter = sight.drive(bright)                                                            # brightening is not dimming
    assert lighter[3][1][here] == pytest.approx(D.HOLD ** 2 * Y.DIM_HZ * per_slice)
    # the motion cells: the probe's implant on each eye, at this module's rate and the game's tick
    again = Y.Sight(eyes, dims, seed=5)
    own = {s: Y.P.Implant(eyes[s], "motion", 2 * 5 + i, hold=D.HOLD) for i, s in enumerate(("left", "right"))}
    for picture in (bright, spot(0.5), spot(1.0)):
        got = again.drive(picture)
        for i, s in enumerate(("left", "right")):
            cells, strength = own[s].drive(Y.E.see(eyes[s], picture))
            assert got[2 * i][0].tolist() == cells.tolist() and got[2 * i][1] == pytest.approx(strength * Y.MOTION_HZ * per_slice)
    assert (Y.MOTION_HZ, Y.DIM_HZ, Y.DIM_GAIN) == (400.0, 400.0, 12.0)


class Game:
    """A room with one fireball coming at the player from one side for `tics` tics. Health falls during each tic in `hurt`."""

    def __init__(self, side: float, tics: int = 12, hurt=()):
        self.side, self.tics, self.t, self.acts, self.started, self.hurt = side, tics, 0, [], [], tuple(hurt)

    def start(self, seed):
        self.t, self.acts = 0, []
        self.started.append(seed)

    @property
    def finished(self):
        return self.t >= self.tics

    def info(self):
        far = 200.0 - 15.0 * self.t
        return dict(health=100.0 - 10.0 * sum(self.t > h for h in self.hurt), px=0.0, py=0.0,
                    objects=[[1, "DoomImpBall", far * 0.94, self.side * far * 0.342, 37.0], [2, "DoomImp", 500.0, 0.0, 0.0]])

    def act(self, a):
        self.acts.append(a)
        self.t += 1

    @property
    def survived(self):
        return self.t


def test_a_fireball_on_one_side_fires_that_side_s_pool_and_the_step_is_away_from_it():
    eyes, _ = ED.two_eyes()
    dims, n = _dims(eyes)
    pools = dict(left=np.array([n]), right=np.array([n + 1]))
    wired = {**{int(c): (n,) for c in dims["left"][0]}, **{int(c): (n + 1,) for c in dims["right"][0]}}   # each eye's dimming cells behind its own pool
    for side, away, pool in ((1.0, RIGHT, "spikes_left"), (-1.0, LEFT, "spikes_right")):         # a ball 20 degrees to the left, then to the right
        net, game = T.Net(n + 2, wired), Game(side)
        rows = Y.play(net, eyes, dims, pools, game, [7, 8], arm="eyes")
        assert [r["seed"] for r in rows] == game.started == [7, 8] and net.resets == 2 and (net._rfc == 7).all()
        assert net.steps == [D.STEPS // D.SLICES] * (2 * 12 * D.SLICES)
        row = rows[0]
        other = "spikes_right" if pool == "spikes_left" else "spikes_left"
        assert row["arm"] == "eyes" and row["survived"] == 12 and row[pool] > 5 and row[other] == 0
        assert row["left"] + row["stay"] + row["right"] == 12 and row["left" if away == LEFT else "right"] >= 6 and row["right" if away == LEFT else "left"] == 0
        assert set(game.acts) <= {STAY, away} and game.acts[0] == STAY                           # nothing has changed in the first tic
        assert rows[0]["pulses"] + rows[1]["pulses"] == sum(len(k) for k in net.kicks) > row[pool]       # every cell the software fired
        swapped = Y.play(T.Net(n + 2, wired), eyes, dims, pools, Game(side), [7], arm="eyes_swapped", swap=True)[0]
        assert swapped["arm"] == "eyes_swapped" and swapped[pool] == row[pool]                   # the same sight, the step the other way
        assert swapped["right" if away == LEFT else "left"] == row["left" if away == LEFT else "right"] and swapped["left" if away == LEFT else "right"] == 0
    again = Y.play(T.Net(n + 2, wired), eyes, dims, pools, Game(1.0), [7], arm="eyes")[0]
    assert again == Y.play(T.Net(n + 2, wired), eyes, dims, pools, Game(1.0), [7], arm="eyes")[0]   # a seed's dice are its own
    assert again != Y.play(T.Net(n + 2, wired), eyes, dims, pools, Game(1.0), [9], arm="eyes")[0] | dict(seed=7)
    assert Y.ARMS == {"eyes": dict(wiring="fly", swap=False), "eyes_swapped": dict(wiring="fly", swap=True),
                      "eyes_shuffled": dict(wiring="shuffled", swap=False)}


class Teacher:
    def __init__(self):
        self.started, self.told = [], []

    def start(self, seed):
        self.started.append(seed)

    def after(self, net, tic, outcome):
        self.told.append((net, tic, outcome))


def test_a_game_s_outcomes_are_listed_and_a_teacher_is_told_of_each_tic():
    eyes, _ = ED.two_eyes()
    dims, n = _dims(eyes)
    pools = dict(left=np.array([n]), right=np.array([n + 1]))
    assert Y.GOOD_EVERY_TICS == 35
    # 80 tics; health falls in tics 3 and 40, and the game's end counts as one more
    net, game, teacher = T.Net(n + 2, {}), Game(1.0, tics=80, hurt=(3, 40)), Teacher()
    row = Y.play(net, eyes, dims, pools, game, [11], teach=teacher)[0]
    assert row["events"] == [[3, -1], [38, 1], [40, -1], [75, 1], [79, -1]]      # 35 clean tics after each hit: tics 4-38, 41-75
    assert (row["hits"], row["goods"]) == (3, 2)
    assert teacher.started == [11] and [t for _, t, _ in teacher.told] == list(range(80)) and all(k is net for k, _, _ in teacher.told)
    assert [[t, o] for _, t, o in teacher.told if o] == row["events"]
    quiet = Y.play(T.Net(n + 2, {}), eyes, dims, pools, Game(1.0, tics=80, hurt=(3, 40)), [11])[0]
    assert quiet == row                                                           # being told changes nothing by itself
