"""The simulator source, the two feedback protocols and the episode loop, without a game or a simulator."""

import numpy as np
import pytest

pytest.importorskip("numba")


class FakeCL:
    """Just enough of the `cl` module for the protocols: records what would be stimulated."""

    class StimDesign(tuple):
        def __new__(cls, *a):
            return super().__new__(cls, a)

    class ChannelSet(tuple):
        def __new__(cls, *a):
            return super().__new__(cls, a)

    class BurstDesign(tuple):
        def __new__(cls, *a):
            return super().__new__(cls, a)


class FakeNeurons:
    def __init__(self):
        self.calls = []

    def stim(self, channels, design, burst=None):
        self.calls.append((tuple(channels), None if burst is None else tuple(burst)))


def _stimulator():
    from dives.spiking.protocols import Stimulator

    neurons = FakeNeurons()
    return Stimulator(FakeCL, neurons), neurons


def test_reward_protocol_uses_only_the_control_channels_and_never_holds_the_game():
    from dives.spiking import brains
    from dives.spiking.protocols import PUNISH_PULSES, Reward

    stim, neurons = _stimulator()
    p = Reward(stim, (9, 10, 14, 13), 35.7)
    assert p.good() == 0 and p.bad() == 0
    assert neurons.calls == [((brains.REWARD,), None), ((brains.PUNISH,), (PUNISH_PULSES, 100))]
    assert stim.sent == {brains.REWARD: 1, brains.PUNISH: PUNISH_PULSES}


def test_dishbrain_protocol_follows_the_papers_numbers():
    from dives.spiking.protocols import DishBrain

    sensory, rate = (9, 10, 14, 13), 25_000 / 700
    stim, neurons = _stimulator()
    p = DishBrain(stim, sensory, rate, seed=1)
    assert p.good() == 4                                   # 100 ms is four 28 ms tics
    assert neurons.calls == [(sensory, (10, 100))]         # 100 Hz for 100 ms on every sensory channel at once
    hold = p.bad()
    assert hold == 143 + 36                                # four seconds of noise, one of rest
    neurons.calls.clear()
    per_tic = []
    for remaining in range(hold, 0, -1):
        before = len(neurons.calls)
        p.during(remaining)
        per_tic.append(len(neurons.calls) - before)
    assert sum(per_tic[143:]) == 0                         # nothing during the rest
    assert all(len(ch) == 1 and ch[0] in sensory and burst is None for ch, burst in neurons.calls)
    assert len({ch for ch, _ in neurons.calls}) == 4       # random sites
    hz = sum(per_tic[:143]) / len(sensory) / 4.0
    assert 3.0 < hz < 7.0                                  # about 5 Hz a channel


def _source(**cfg):
    pytest.importorskip("cl")
    from dives.spiking.source import BrainSource

    src = BrainSource(**cfg)
    src.open()
    return src


def _pulse(src, ts, *channels):
    from cl.sim import DataSourceStim

    for ch in channels:
        src.on_stim(DataSourceStim(timestamp=ts, channel=ch))


def test_source_answers_on_the_stimulated_side_and_control_pulses_reach_no_neuron():
    from dives.spiking import brains

    src = _source(brain="toy", mode="rstdp")
    assert len(src.read(0, 700).spikes) == 0
    _pulse(src, 720, brains.REWARD, brains.PUNISH, brains.SAVE)
    assert len(src.read(700, 700).spikes) == 0
    for ts in (1410, 1600, 1800, 2000):
        _pulse(src, ts, 9, 10)
    batch = src.read(1400, 700)
    counts = {ch: sum(s.channel == ch for s in batch.spikes) for ch in (49, 54)}
    assert counts[49] > counts[54]
    assert all(1400 <= s.timestamp < 2100 for s in batch.spikes)


def test_reward_changes_weights_only_when_learning_is_on_and_saved_weights_reload(tmp_path):
    from dives.spiking import brains

    def play(mode, load=""):
        src = _source(brain="toy", mode=mode, load=load, save=str(tmp_path / mode))
        out = []
        for tick in range(30):
            ts = tick * 700
            if tick < 20:
                for k in range(4):
                    _pulse(src, ts + 10 + 170 * k, 9, 10)
            if tick in (8, 16):
                _pulse(src, ts + 600, brains.REWARD)
            if tick == 25:
                _pulse(src, ts + 5, brains.SAVE)
            out += [(s.timestamp, s.channel) for s in src.read(ts, 700).spikes]
        return out, np.load(tmp_path / f"{mode}.npy"), src

    _, frozen, src = play("off")
    assert np.array_equal(frozen, src._brain.net.w0)
    spikes, learned, _ = play("rstdp")
    assert (learned[:10] > frozen[:10]).all()               # the stimulated eye's connections grew
    assert (learned[10:] < frozen[10:]).all()               # scaling took it from the silent eye's ...
    net = src._brain.net                                    # ... so each output's total input is unchanged
    for out in (10, 11):
        assert learned[net.p_post == out].sum() == pytest.approx(frozen[net.p_post == out].sum(), rel=1e-5)
    import json
    got = json.loads((tmp_path / "rstdp.json").read_text())
    assert got == {"9": 80, "10": 80, str(brains.REWARD): 2, str(brains.SAVE): 1}
    again, reloaded, _ = play("off", load=str(tmp_path / "rstdp.npy"))
    assert np.array_equal(reloaded, learned)                # frozen at what was learned


def test_source_matches_the_first_runs_source_on_the_same_network(monkeypatch):
    pytest.importorskip("cl")
    from dives.fly_doom import flysource
    from dives.spiking import brains, source
    from dives.spiking.engine import Network

    old_net, pools = flysource.toy_network()

    def same(**_):
        net = Network(old_net.n, old_net._indptr, old_net._post, old_net._w)
        stim = tuple(c.channel for c in flysource.CHANNEL_MAP if c.role == "stim")
        return brains.Brain("toy", net, pools, stim)

    monkeypatch.setattr(brains, "build", same)
    old, new = flysource.factory("toy"), source.BrainSource()
    old.open()
    new.open()
    rng = np.random.default_rng(3)
    total = 0
    for tick in range(120):
        ts = tick * 700
        if tick % 40 < 15:
            for _ in range(int(rng.integers(0, 5))):
                at = ts + int(rng.integers(0, 700))
                for ch in ((9, 10) if rng.random() < 0.5 else (14, 13)):
                    _pulse(old, at, ch)
                    _pulse(new, at, ch)
        a = [(s.timestamp, s.channel) for s in old.read(ts, 700).spikes]
        b = [(s.timestamp, s.channel) for s in new.read(ts, 700).spikes]
        assert sorted(a) == sorted(b), tick
        total += len(a)
    assert total > 100


class FakeGame:
    """Dies at tic `dies`; loses health at each tic in `hits`."""

    def __init__(self, dies, hits):
        self._dies, self._hits = dies, set(hits)

    def start(self, seed):
        self.t, self.health = 0, 100

    def frame(self):
        return np.zeros((240, 320), dtype=np.uint8)

    def act(self, action):
        self.t += 1
        if self.t in self._hits:
            self.health -= 10

    finished = property(lambda self: self.t >= self._dies)
    survived = property(lambda self: self.t)

    def scene(self):
        return 0, []


class Recorder:
    def __init__(self, good_hold=0, bad_hold=0):
        self.events, self._hold = [], dict(good=good_hold, bad=bad_hold)
        self.held = 0

    def good(self):
        self.events.append("good")
        return self._hold["good"]

    def bad(self):
        self.events.append("bad")
        return self._hold["bad"]

    def during(self, remaining):
        self.held += 1


class Tick:
    class analysis:
        spikes = ()


def _loop():
    return iter(Tick, None)


def test_episode_counts_a_good_event_each_unhurt_second_and_a_bad_one_each_hit():
    from dives.fly_doom import learn

    protocol = Recorder()
    row = learn.episode(FakeGame(dies=100, hits=(50, 100)), 1, loop=_loop(), stim=lambda i, k: None, vote={},
                        protocol=protocol, trace=True)
    # unhurt seconds end at tics 35 and (restarting after the hit at 50) 85; hits at 50 and 100
    assert protocol.events == ["good", "bad", "good", "bad"]
    assert (row["survived"], row["goods"], row["hits"], row["held"]) == (100, 2, 2, 0)
    assert len(row["tics"]) == 100 and len(row["tics"][0]) == 10


def test_the_game_stands_still_while_feedback_is_delivered():
    from dives.fly_doom import learn

    protocol = Recorder(good_hold=4, bad_hold=20)
    game = FakeGame(dies=60, hits=(40, 60))
    row = learn.episode(game, 1, loop=_loop(), stim=lambda i, k: None, vote={}, protocol=protocol)
    assert row["survived"] == 60 and game.t == 60          # held tics are not game tics
    assert row["held"] == protocol.held == 4 + 20 + 20     # one good, two hits, the last one fatal


def test_training_seeds_never_touch_the_registered_test_seeds():
    from dives.fly_doom import learn

    for arm, spec in learn.ARMS.items():
        for rep in range(spec["replicates"]):
            seeds = learn.train_seeds(arm, rep)
            assert len(seeds) == spec["episodes"] and min(seeds) > 50
        assert learn.frozen_arm(arm) in learn.ARMS
    assert set(learn.train_seeds("worm_rstdp", 0)).isdisjoint(learn.train_seeds("worm_rstdp", 1))
    assert min(learn.train_seeds("worm_rstdp", 0)) > 5020      # and none of the pilots' seeds either


def test_an_episode_suspends_the_sessions_loop_and_the_next_one_resumes_it():
    """One loop serves a whole session: an episode must leave it open, and no tick may be skipped."""
    from dives.fly_doom import learn

    closed, served = [], []

    def session():
        try:
            for i in range(10_000):
                served.append(i)
                yield Tick
        finally:
            closed.append(True)

    ticks = session()
    a = learn.episode(FakeGame(dies=30, hits=()), 1, loop=ticks, stim=lambda i, k: None, vote={})
    assert a["survived"] == 30 and len(served) == 30 and not closed
    b = learn.episode(FakeGame(dies=20, hits=()), 2, loop=ticks, stim=lambda i, k: None, vote={})
    assert b["survived"] == 20 and served == list(range(50)) and not closed


def test_brain_source_logs_every_spike_of_every_neuron_when_asked(tmp_path, monkeypatch):
    pytest.importorskip("cl")
    from cl.sim import DataSourceStim

    from dives.spiking import source

    log = tmp_path / "spikes.bin"
    monkeypatch.setenv("FLY_SPIKE_LOG", str(log))
    src = source.factory(brain="toy")
    src.open()
    for ts in (10, 200, 400):
        for ch in (9, 10):
            src.on_stim(DataSourceStim(timestamp=ts, channel=ch))
    batch = src.read(0, 699)
    src.close()
    rec = np.fromfile(log, dtype=np.int64).reshape(-1, 2)
    assert len(rec) == len(batch.spikes) > 0              # every toy neuron sits on a channel
    assert (rec[:, 0] % source.FRAMES_PER_STEP == 0).all() and rec[:, 0].max() < 699
    assert set(rec[:, 1].tolist()) <= set(range(12))
    monkeypatch.delenv("FLY_SPIKE_LOG")
    quiet = source.factory(brain="toy")
    quiet.open()
    assert quiet._log is None
