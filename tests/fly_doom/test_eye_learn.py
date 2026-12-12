"""Learning through the model's own eyes: which connections may change, who teaches, and what training leaves behind."""

import importlib.util
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
pytest.importorskip("numba")

from dives.fly_doom import eye_learn as L  # noqa: E402
from dives.fly_doom import eye_play as Y  # noqa: E402
from dives.spiking import brains  # noqa: E402
from dives.spiking.engine import Network  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EP = _load("eye_play_tests_for_learn", HERE / "test_eye_play.py")
ED = EP.ED


class Net:
    def __init__(self):
        self.calls = []

    def reward(self, r):
        self.calls.append(("reward", r))

    def normalise(self):
        self.calls.append(("normalise",))


def test_the_connections_that_may_change_lie_between_the_fired_cells_and_the_read_out():
    # 0, 1 fired by software; 2 a looming detector; 3 the read-out; 4 a bystander; 5 two steps short
    pre = np.array([0, 2, 1, 0, 4, 0, 2, 5, 3])
    post = np.array([2, 3, 3, 4, 4, 5, 5, 2, 2])
    weight = np.array([4, 6, -3, 2, 1, 2, 1, 1, 5])
    order = np.argsort(pre, kind="stable")
    indptr = np.concatenate([[0], np.cumsum(np.bincount(pre, minlength=6))])
    mask = L.changeable(6, indptr, post[order], weight[order], np.array([0, 1]), np.array([3]))
    got = sorted(zip(pre[order][mask].tolist(), post[order][mask].tolist()))
    assert got == [(0, 2), (2, 3)]            # not the inhibitory 1->3, nor anything through a bystander or back from the read-out


def test_the_teachers():
    assert L.PUNISH == 4 and L.SCALE_EVERY_TICS == 35
    own, net = L.Own(), Net()
    own.start(6001)
    for tic, outcome in enumerate([0, 1, 0, -1]):
        own.after(net, tic, outcome)
    assert net.calls == [("reward", 1.0), ("normalise",)] + [("reward", -1.0), ("normalise",)] * 4
    # replayed: another brain's outcomes at the tics they came to it, whatever happens here
    told, net = L.Replayed({6001: [[1, -1], [2, 1]], 6002: [[0, 1]]}), Net()
    told.start(6001)
    for tic, outcome in enumerate([1, 0, -1, -1]):
        told.after(net, tic, outcome)
    assert net.calls == [("reward", -1.0), ("normalise",)] * 4 + [("reward", 1.0), ("normalise",)]
    net = Net()
    told.start(6002)
    told.after(net, 0, 0)
    told.after(net, 1, -1)
    assert net.calls == [("reward", 1.0), ("normalise",)]
    with pytest.raises(KeyError):
        told.start(6003)
    # timing rule alone: nothing is rewarded; the inputs are rescaled once a second of game time
    scaling, net = L.Scaling(), Net()
    scaling.start(1)
    for tic in range(71):
        scaling.after(net, tic, -1 if tic == 5 else 0)
    assert net.calls == [("normalise",)] * 2
    assert L.ARMS == {"eyes_rstdp": dict(mode="rstdp", teach="own"), "eyes_rstdp_sham": dict(mode="rstdp", teach="replayed"),
                      "eyes_stdp": dict(mode="stdp", teach="scaling")}
    assert isinstance(L.teacher("own"), L.Own) and isinstance(L.teacher("scaling"), L.Scaling)
    assert isinstance(L.teacher("replayed", {1: []}), L.Replayed)
    with pytest.raises(ValueError, match="another arm's training rows"):
        L.teacher("replayed")


def _toy(mode):
    """Each eye's dimming cells wired straight to its own read-out neuron, every connection free to change."""
    eyes, _ = ED.two_eyes()
    dims, n = EP._dims(eyes)
    pools = dict(left=np.array([n]), right=np.array([n + 1]))
    pre = np.concatenate([dims["left"][0], dims["right"][0]])
    post = np.concatenate([np.full(len(dims["left"][0]), n), np.full(len(dims["right"][0]), n + 1)])
    net = Network.from_edges(n + 2, pre, post, np.full(len(pre), 12.0, dtype=np.float32), plastic=np.ones(len(pre), dtype=bool),
                             params=brains.default_params(), plasticity=brains.RULES[mode], seed=0)
    return net, eyes, dims, pools


def test_training_moves_the_weights_and_a_frozen_brain_keeps_them(tmp_path):
    net, eyes, dims, pools = _toy("rstdp")
    before = net.plastic_weights()
    out, weights = tmp_path / "rows.jsonl", tmp_path / "w.npy"
    game = EP.Game(1.0, tics=40, hurt=(20, 30))
    rows = L.train(net, eyes, dims, pools, game, [6001, 6002], "eyes_rstdp", L.Own(), out, weights)
    assert [(r["arm"], r["phase"], r["game"], r["seed"]) for r in rows] == [("eyes_rstdp", "train", 0, 6001), ("eyes_rstdp", "train", 1, 6002)]
    assert [json.loads(line) for line in out.read_text().splitlines()] == rows       # written game by game
    after = net.plastic_weights()
    assert (np.load(weights) == after).all() and not np.allclose(after, before)
    assert rows[0]["spikes_left"] > 0 and rows[0]["hits"] == 3
    # weight has moved between a read-out neuron's inputs; what each neuron receives in all is kept
    left = np.isin(net.p_post, pools["left"])
    assert not np.allclose(after[left], before[left]) and after[left].std() > 0.05
    assert after[left].sum() == pytest.approx(before[left].sum(), rel=1e-4) and after[~left].sum() == pytest.approx(before[~left].sum(), rel=1e-4)
    # frozen with those weights: the test games leave them alone
    frozen, *_ = _toy("off")
    frozen.set_plastic_weights(np.load(weights))
    tested = L.test(frozen, eyes, dims, pools, EP.Game(1.0, tics=40, hurt=(20, 30)), [201, 202], "eyes_rstdp")
    assert [(r["phase"], r["seed"]) for r in tested] == [("test", 201), ("test", 202)] and (frozen.plastic_weights() == after).all()
    # what changed, summed up
    facts = L.changes(before, after)
    assert facts["connections"] == len(before) and facts["moved"] == int((~np.isclose(after, before)).sum()) > 0
    assert facts["mean_ratio"] == pytest.approx(float(after.sum() / before.sum()), abs=1e-4)
    assert facts["up"] + facts["down"] == facts["moved"]
    # apart for the connections into the read-out and those before it (here every connection is into the read-out)
    split = L.facts(net, before, after, np.concatenate([pools["left"], pools["right"]]))
    assert {k: v for k, v in split.items() if k not in ("into_read_out", "before_it")} == facts
    assert split["into_read_out"] == facts and split["before_it"] == dict(connections=0, moved=0, up=0, down=0)
    half = L.facts(net, before, after, pools["left"])
    assert half["into_read_out"] == L.changes(before[left], after[left]) and half["before_it"] == L.changes(before[~left], after[~left])


def test_replayed_outcomes_from_training_rows(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(json.dumps(r) for r in [
        dict(arm="eyes_rstdp", phase="train", seed=6001, events=[[3, -1]]),
        dict(arm="eyes_rstdp", phase="test", seed=6001, events=[[9, 1]]),
        dict(arm="eyes_stdp", phase="train", seed=6002, events=[[4, 1]]),
        dict(arm="eyes_rstdp", phase="train", seed=6002, events=[]),
        dict(arm="eyes_rstdp", phase="train", seed=6003, events=[[7, 1]])]) + "\n")
    # each game is given the next game's outcomes, the last the first's: never its own
    assert L.outcomes(rows, "eyes_rstdp") == {6001: [], 6002: [[7, 1]], 6003: [[3, -1]]}
