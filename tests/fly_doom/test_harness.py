"""The stimulation schedule, the reflex, and the fly source behind the Cortical Labs simulator types."""

import pytest

np = pytest.importorskip("numpy")


def test_pulse_schedule_and_reflex():
    pytest.importorskip("vizdoom")
    from dives.fly_doom import play
    from dives.fly_doom.game import LEFT, RIGHT, STAY

    assert play.pulses(play.ENERGY_FLOOR / 2) == 0.0
    assert play.pulses(play.ENERGY_FULL) == play.MAX_PULSES_PER_TIC
    assert play.pulses(100.0) == play.MAX_PULSES_PER_TIC
    assert 0 < play.pulses(play.ENERGY_FULL / 2) < play.MAX_PULSES_PER_TIC
    assert play.MAX_PULSES_PER_TIC * play.TICS_PER_SECOND <= 200      # the API's limit per channel
    assert play.reflex(0.001, 0.002) == STAY
    assert play.reflex(5.0, 1.0) == RIGHT
    assert play.reflex(1.0, 5.0) == LEFT
    assert play.parse_seeds("3-5") == [3, 4, 5]


def test_toy_source_answers_stimulation_on_the_same_side():
    pytest.importorskip("cl")
    from cl.sim import DataSourceStim

    from dives.fly_doom import channels, flysource

    src = flysource.factory("toy")
    src.open()
    quiet = src.read(0, 700)
    assert len(quiet.spikes) == 0 and quiet.frames.shape == (700, 64)
    for ts in (710, 900, 1100):
        for ch in channels.STIM_LEFT:
            src.on_stim(DataSourceStim(timestamp=ts, channel=ch))
    batch = src.read(700, 700)
    fired = {s.channel for s in batch.spikes}
    assert set(channels.STIM_LEFT) <= fired
    assert 49 in fired and 54 not in fired
    assert all(700 <= s.timestamp < 1400 for s in batch.spikes)
    src.on_stim(DataSourceStim(timestamp=1500, channel=0))      # unmapped channel: ignored
    assert len(src.read(1400, 700).spikes) == 0


def test_the_exploration_pools_are_read_only_when_asked_for(monkeypatch):
    pytest.importorskip("cl")
    from cl.sim import DataSourceStim

    from dives.fly_doom import channels, flysource, lif

    def bigger():                       # the toy, with one more neuron a side behind each side's first input pool
        net, pools = flysource.toy_network()
        n = net.n
        left, right = pools[channels.STIM_LEFT[0]], pools[channels.STIM_RIGHT[0]]
        pre = np.concatenate([left, right])
        post = np.concatenate([np.full(len(left), n), np.full(len(right), n + 1)])
        return lif.Network(n + 2, pre, post, np.full(len(pre), 30)), pools, n

    net, pools, n = bigger()
    monkeypatch.setattr(flysource, "toy_network", lambda: (net, pools))
    monkeypatch.setattr(flysource, "explore_pools", lambda: {17: np.array([n]), 22: np.array([n + 1])})

    def fired(src):
        src.open()
        src.read(0, 700)
        for ts in (710, 900, 1100):
            for ch in channels.STIM_LEFT:
                src.on_stim(DataSourceStim(timestamp=ts, channel=ch))
        return {s.channel for s in src.read(700, 700).spikes}

    assert 17 in fired(flysource.factory("toy", explore=True)) and 22 not in fired(flysource.factory("toy", explore=True))
    net, pools, n = bigger()
    monkeypatch.setattr(flysource, "toy_network", lambda: (net, pools))
    plain = fired(flysource.factory("toy"))                            # not asked for: the same neuron fires unreported
    assert 17 not in plain and set(channels.STIM_LEFT) <= plain
    net, pools, n = bigger()
    monkeypatch.setattr(flysource, "toy_network", lambda: (net, pools))
    monkeypatch.setattr(flysource, "explore_pools", lambda: {17: pools[49]})
    src = flysource.factory("toy", explore=True)
    src.open()
    with pytest.raises(ValueError, match="already in another"):
        src.read(0, 700)
    from dives.fly_doom import play
    assert play.CL_ARMS["fly_escape"] == dict(source="fly", decoder="escape", mirror=False, explore=True)
    assert play.CL_ARMS["fly_escape_swapped"]["decoder"] == "escape_swapped" and play.CL_ARMS["fly_shuffled_escape"]["source"] == "shuffled"
    assert all("explore" not in spec for arm, spec in play.CL_ARMS.items() if "escape" not in arm)


class _Loop:
    """Stands in for `neurons.loop()`: counts how many loops were opened and how many ticks each served."""

    opened: list = []

    def __init__(self):
        self.ticks = 0
        _Loop.opened.append(self)

    def __iter__(self):
        while True:
            self.ticks += 1
            yield self.ticks


class _Neurons:
    def loop(self, ticks_per_second):
        return _Loop()


def test_a_session_runs_in_one_loop_and_rest_consumes_exact_ticks():
    pytest.importorskip("vizdoom")
    from dives.fly_doom import play

    _Loop.opened = []
    ticks = play.session_ticks(_Neurons())
    for t in ticks:                      # an episode ends with `break`
        if t == 5:
            break
    play.rest(ticks, play.REST_TICS)
    assert next(ticks) == 5 + play.REST_TICS + 1          # nothing skipped, nothing replayed
    assert len(_Loop.opened) == 1


class _Game:
    def __init__(self):
        self.n = 0

    def frame(self):
        self.n += 1
        return np.full((2, 3), self.n, dtype=np.uint8)

    def info(self):
        return dict(health=100.0, px=-416.0, py=float(self.n), angle=0.0, objects=[(1, "DoomImpBall", 0.0, 1.0, 2.0)])


def test_view_log_writes_only_the_chosen_seeds_in_the_viewers_format(tmp_path, monkeypatch):
    pytest.importorskip("vizdoom")
    import json

    from dives.fly_doom import play

    monkeypatch.setenv("FLY_VIEW_LOG", str(tmp_path))
    monkeypatch.setenv("FLY_VIEW_SEEDS", "29,25")
    log, game = play.ViewLog("fly"), _Game()
    for seed in (28, 29):
        log.start(seed)
        for tic in range(3):
            log.tic(game, energy=[0.1, 0.2], action=1, sent=[1, 0], balance=0, total=0, ts=699 * tic,
                    stim_ts=699 * (tic + 1), chan=[49, 49, 54])
        log.end(dict(arm="fly", seed=seed, survived=3))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fly_29.json", "fly_29_frames.npz"]
    doc = json.loads((tmp_path / "fly_29.json").read_text())
    assert doc["row"] == dict(arm="fly", seed=29, survived=3) and len(doc["tics"]) == 3
    # the fields dives/2026-fly-connectome-doom/viewer/build/make_data.py reads
    assert {"energy", "action", "sent", "total", "ts", "chan", "health", "px", "py", "objects"} <= set(doc["tics"][0])
    frames = np.load(tmp_path / "fly_29_frames.npz")["frames"]
    assert frames.shape == (3, 2, 3) and frames[0, 0, 0] != frames[2, 0, 0]     # copies, not one buffer


def test_view_log_is_off_without_the_environment_variable(tmp_path, monkeypatch):
    pytest.importorskip("vizdoom")
    from dives.fly_doom import play

    monkeypatch.delenv("FLY_VIEW_LOG", raising=False)
    monkeypatch.setenv("FLY_VIEW_SEEDS", "29")
    log = play.ViewLog("fly")
    log.start(29)
    log.tic(_Game(), energy=[0, 0], action=0)
    log.end({})
    assert not log.on and not list(tmp_path.iterdir())


def test_fly_source_logs_every_spike_when_asked(tmp_path, monkeypatch):
    pytest.importorskip("cl")
    from cl.sim import DataSourceStim

    from dives.fly_doom import channels, flysource

    def run(src):
        src.open()
        for ts in (10, 200, 400):
            for ch in channels.STIM_LEFT:
                src.on_stim(DataSourceStim(timestamp=ts, channel=ch))
        out = src.read(0, 700).spikes
        src.close()
        return [(s.timestamp, s.channel) for s in out]

    plain = run(flysource.factory("toy"))
    log = tmp_path / "spikes.bin"
    monkeypatch.setenv("FLY_SPIKE_LOG", str(log))
    logged = run(flysource.factory("toy"))
    assert logged == plain                                     # logging changes nothing that is played
    rec = np.fromfile(log, dtype=np.int64).reshape(-1, 2)
    assert len(rec) == len(plain) > 0 and sorted(rec[:, 0].tolist()) == sorted(t for t, _ in plain)


def test_game_reports_health_and_positions_for_replay():
    pytest.importorskip("vizdoom")
    from dives.fly_doom.game import STAY, TakeCover

    game = TakeCover(objects=True)
    game.start(2000)
    for _ in range(40):
        game.act(STAY)
    info = game.info()
    game.close()
    assert info["health"] > 0 and {o[1] for o in info["objects"]} >= {"DoomPlayer"}
    assert all(len(o) == 5 for o in info["objects"])


def test_the_same_session_twice_gives_identical_rows():
    """The first run opened a loop per episode and repeats could differ (README amendment 4)."""
    pytest.importorskip("cl")
    pytest.importorskip("vizdoom")
    from multiprocessing import get_context

    from dives.fly_doom import play

    with get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        a, b = pool.map(play.run_arm, [("toy", [2000, 2001, 2002])] * 2, chunksize=1)
    assert a == b and len(a) == 3 and all(r["pulses"] > 0 for r in a)


def test_reap_kills_a_leftover_process_and_tolerates_one_already_gone():
    pytest.importorskip("vizdoom")
    import subprocess
    import sys

    from dives.fly_doom import play

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    play.reap(child.pid)
    assert child.wait(timeout=10) != 0
    play.reap(child.pid)      # gone: no error
    play.reap(None)
    assert play.producer_pid(object()) is None
