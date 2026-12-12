"""How looming reaches the looming detectors: where their motion inputs sit, and one-eye showings with dimming."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from dives.fly_doom import eye_loom as M  # noqa: E402
from dives.fly_doom import eye_play as Y  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = _load("eye_probe_tests_for_loom", HERE / "test_eye_probe.py")


def test_where_each_kind_of_motion_cell_s_share_of_a_detector_s_input_sits():
    eye = T.small_eye()
    n = eye.n
    # detector n: T4a and T5a from the column furthest back, T4b from the one furthest forward, T4c the highest, T4d the lowest
    col = {"back": int(eye.sheet[:, 0].argmax()), "front": int(eye.sheet[:, 0].argmin()), "top": int(eye.sheet[:, 1].argmax()), "bottom": int(eye.sheet[:, 1].argmin())}
    cell = lambda group, columns, key, c: int(group[key][np.flatnonzero(columns[key] == c)[0]])      # noqa: E731
    pre = [cell(eye.t4, eye.t4_column, "T4a", col["back"]), cell(eye.t5, eye.t5_column, "T5a", col["back"]), cell(eye.t4, eye.t4_column, "T4b", col["front"]),
           cell(eye.t4, eye.t4_column, "T4c", col["top"]), cell(eye.t4, eye.t4_column, "T4d", col["bottom"]), int(eye.mi1[0]),
           cell(eye.t4, eye.t4_column, "T4a", col["back"])]
    post = [n, n, n, n, n, n, n + 1]
    weight = [5, 5, 10, 10, -10, 60, 4]                      # the Mi1 is not a motion cell; detector n + 1 takes too little to count
    con = SimpleNamespace(n=n + 2, pre=np.array(pre), post=np.array(post), weight=np.array(weight))
    got = M.layout(con, eye, np.array([n, n + 1]))
    assert (got["cells"], got["counted"]) == (2, 1) and got["synapses_in"] == pytest.approx((100 + 4) / 2) and got["from_motion_cells"] == pytest.approx((40 + 4) / 2)
    assert got["excitatory"] == pytest.approx(5 / 6, abs=1e-3)
    xy = eye.sheet
    middle = (10 * xy[col["back"]] + 10 * xy[col["front"]] + 10 * xy[col["top"]] + 10 * xy[col["bottom"]]) / 40
    for name, where in (("a", "back"), ("b", "front"), ("c", "top"), ("d", "bottom")):
        want = xy[col[where]] - middle
        assert got["offsets"][name] == dict(cells=1, back=pytest.approx(float(want[0]), abs=0.01), up=pytest.approx(float(want[1]), abs=0.01))
    assert got["offsets"]["a"]["back"] > 0 > got["offsets"]["b"]["back"]
    assert (M.ENOUGH, M.ENOUGH_OF_ONE) == (20, 3)
    kind = np.array([None] * (n + 2), dtype=object)
    kind[eye.mi1] = "Mi1"
    for group in (eye.t4, eye.t5):
        for key, cells in group.items():
            kind[cells] = key
    assert M.givers(con, kind, np.array([n]), top=2) == [["Mi1", 60], ["T4b", 10]]            # ties: in the order of their names


def test_a_showing_fires_the_motion_cells_and_the_dimming_cells_at_the_rates_asked():
    eye = T.small_eye()
    n = eye.n
    k = eye.columns
    dims = (np.arange(n, n + k), np.arange(k))
    watched = {"detector right": np.array([n + k]), "other right": np.array([n + k + 1])}
    wired = {int(c): (n + k,) for c in dims[0]}                                   # every dimming cell fires the detector
    net = T.Net(n + k + 2, wired)
    got = M.show(net, eye, dims, watched, "loom", 0.0, 200.0, 4.0, seed=0)
    assert got["fired_motion"] == 0 and got["fired_dimming"] > 0 and got["spikes"] == {"detector right": got["fired_dimming"]}
    assert net.resets == 1 and (net._rfc == 7).all() and net.steps == [M.P.STEPS // M.P.SLICES] * ((M.P.SETTLE + M.P.TICKS) * M.P.SLICES)
    assert sorted(net.unrested.tolist()) == sorted(np.concatenate([M.P.Implant(eye, "motion", 0).inputs(), dims[0]]).tolist())
    shrinking = M.show(T.Net(n + k + 2, wired), eye, dims, watched, "recede", 0.0, 200.0, 4.0, seed=0)
    assert shrinking["fired_dimming"] == 0 and shrinking["spikes"] == {}           # a shrinking dark disc darkens nothing
    moving = M.show(T.Net(n + k + 2, wired), eye, dims, watched, "loom", 400.0, 0.0, 0.0, seed=0)
    assert moving["fired_motion"] > 0 and moving["fired_dimming"] == 0 and moving["spikes"] == {}
    faster = M.show(T.Net(n + k + 2, wired), eye, dims, watched, "loom", 1000.0, 0.0, 0.0, seed=0)
    assert faster["fired_motion"] > 1.5 * moving["fired_motion"]
    assert M.show(T.Net(n + k + 2, wired), eye, dims, watched, "loom", 0.0, 200.0, 4.0, seed=0) == got
    assert M.SETTINGS["game"] == (Y.MOTION_HZ, Y.DIM_HZ, Y.DIM_GAIN) and M.STIMULI == ("loom", "recede", "bar_back", "bar_front", "bar_up")
