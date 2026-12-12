"""The integrate-and-fire engine, on networks small enough to check by hand."""

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import lif  # noqa: E402


def net(n, edges, **kw):
    pre, post, w = (np.array(x) for x in zip(*edges)) if edges else (np.array([], int),) * 3
    return lif.Network(n, pre.astype(int), post.astype(int), w.astype(int), lif.Params(**kw))


def run(network, steps):
    return [network.step().tolist() for _ in range(steps)]


def test_silent_without_input():
    n = net(3, [(0, 1, 50), (1, 2, 50)])
    assert all(s == [] for s in run(n, 200))
    assert n.at_rest()


def test_one_input_event_gives_one_spike():
    n = net(1, [])
    n.no_refractory(np.array([0]))
    n.kick(np.array([0]))
    spikes = [i for i, s in enumerate(run(n, 500)) if s]
    assert len(spikes) == 1 and spikes[0] * n.p.dt < 5.0   # within 5 ms, as in the published model


def test_membrane_follows_the_exact_solution():
    p = lif.Params()
    n = net(1, [])
    n.g[0] = 5.0   # too small to reach threshold
    for _ in range(50):
        n.step()
    t = 50 * p.dt
    want = p.v_0 + 5.0 * p.tau / (p.tau - p.t_mbr) * (np.exp(-t / p.tau) - np.exp(-t / p.t_mbr))
    assert n.v[0] == pytest.approx(want, abs=1e-3)


def test_spike_arrives_after_the_delay_and_scales_with_synapses():
    n = net(2, [(0, 1, 40)])
    n.no_refractory(np.array([0]))
    n.kick(np.array([0]))
    g_trace, fired_at = [], None
    for i in range(60):
        if 0 in n.step().tolist():
            fired_at = i
        g_trace.append(float(n.g[1]))
    arrive = next(i for i, g in enumerate(g_trace) if g > 0)
    assert arrive - fired_at == round(n.p.t_dly / n.p.dt)
    assert max(g_trace) == pytest.approx(40 * n.p.w_syn, rel=0.05)


def test_strong_excitation_fires_target_and_inhibition_stops_it():
    excite = net(2, [(0, 1, 200)])
    excite.no_refractory(np.array([0]))
    excite.kick(np.array([0]))
    assert sum(1 in s for s in run(excite, 200)) == 1
    both = net(3, [(0, 2, 200), (1, 2, -200)])
    both.no_refractory(np.array([0, 1]))
    both.kick(np.array([0, 1]))
    assert sum(2 in s for s in run(both, 200)) == 0


def test_refractory_period_caps_the_rate():
    n = net(1, [])
    spikes = 0
    for i in range(500):          # 100 ms with a huge constant drive
        n.g[0] = 500.0
        spikes += len(n.step())
    assert spikes <= 100 / n.p.t_rfc + 1
    assert spikes >= 30


def test_presorted_edges_give_the_same_network():
    rng = np.random.default_rng(3)
    pre, post, w = rng.integers(0, 30, 200), rng.integers(0, 30, 200), rng.integers(-40, 80, 200)
    a = lif.Network(30, pre, post, w)
    p, ww, indptr = lif.sort_edges(30, pre, post, w)
    b = lif.Network(30, indptr, p, ww, presorted=True)
    for n in (a, b):
        n.no_refractory(np.arange(5))
    out = []
    for n in (a, b):
        spikes = []
        for i in range(400):
            if i % 20 == 0:
                n.kick(np.arange(5))
            spikes.append(n.step().tolist())
        out.append(spikes)
    assert out[0] == out[1] and any(len(s) for s in out[0])


def test_event_on_the_membrane_fires_at_once_and_on_g_a_little_later():
    on_v, on_g = net(1, []), net(1, [])
    for n in (on_v, on_g):
        n.no_refractory(np.array([0]))
    on_v.kick(np.array([0]), to="v")
    on_g.kick(np.array([0]), to="g")
    first = lambda n: next(i for i in range(100) if n.step().size)   # noqa: E731
    assert first(on_v) == 0
    assert 5 <= first(on_g) <= 25          # 1 to 5 ms at 0.2 ms a step


# Amendment 6: the published model's refractory rule and input target (Codex's read of PR 121, 8 Dec 2026).

def _two_firing_together(**kw):
    """Neurons 0 and 1 fire together; 0 excites 1 with 250 synapses, arriving 1.8 ms later, inside 1's 2.2 ms."""
    n = net(2, [(0, 1, 250)], stim_to="g", **kw)
    n.kick(np.array([0, 1]))
    return [(round(i * n.p.dt, 1), s) for i, s in enumerate(run(n, 100)) if s]


def test_input_arriving_in_the_refractory_period_is_discarded_as_in_the_published_model():
    # model.py: dg/dt = -g / tau : volt (unless refractory); Brian2 makes such a variable read-only to
    # incoming synapses while the neuron is refractory.
    assert _two_firing_together() == [(2.8, [0, 1])]


def test_the_first_runs_rule_kept_that_input_and_fired_again():
    assert _two_firing_together(refractory_input="keep") == [(2.8, [0, 1]), (8.0, [1])]
    assert lif.RUN1.refractory_input == "keep" and lif.RUN1.stim_to == "g"


def test_an_input_event_lands_on_the_membrane_by_default_as_the_published_poisson_input_does():
    for params, expect in ((lif.Params(), [0]), (lif.RUN1, [])):
        n = lif.Network(1, np.array([], int), np.array([], int), np.array([], int), params)
        n.no_refractory(np.array([0]))
        n.g[0] = -100.0                       # standing inhibition: vetoes an event on g, not one on v
        n.kick(np.array([0]))
        assert [i for i, s in enumerate(run(n, 140)) if s] == expect


def test_run1_is_chosen_by_the_environment(monkeypatch):
    monkeypatch.delenv("FLY_MODEL", raising=False)
    assert lif.default_params() == lif.Params()
    monkeypatch.setenv("FLY_MODEL", "run1")
    assert lif.default_params() == lif.RUN1
    monkeypatch.setenv("FLY_MODEL", "nonsense")
    with pytest.raises(ValueError):
        lif.default_params()


# Codex's read of PR 128: the rule must hold through the callers' shortcuts and for direct stimulation too.

def test_a_refractory_network_is_not_at_rest_so_idle_skipping_cannot_freeze_the_period():
    n = net(2, [(0, 1, 250)])
    n.kick(np.array([1]))
    assert n.step().tolist() == [1]
    steps = 0
    while not n.at_rest():                      # v and g are back at rest at once; the period is not over
        assert n.step().size == 0
        steps += 1
    assert steps == round(n.p.t_rfc / n.p.dt)
    n.skip(1000)                                # what a source does while the network rests
    n.no_refractory(np.array([0]))
    n.kick(np.array([0]))
    assert [i for i, s in enumerate(run(n, 100)) if 1 in s], "the next input must still reach neuron 1"


def test_the_first_runs_at_rest_ignored_the_refractory_period():
    n = net(1, [], refractory_input="keep", stim_to="g")
    n.v[0] = -40.0
    assert n.step().tolist() == [0] and n.at_rest()


def test_direct_stimulation_does_not_reach_a_refractory_neuron_but_reaches_an_active_one():
    n = net(2, [])
    n.kick(np.array([0]))
    assert n.step().tolist() == [0]
    n.kick(np.array([0, 1]))                    # 0 is refractory, 1 is not
    assert n.step().tolist() == [1]
    assert n.v[0] == np.float32(n.p.v_rst)


def test_the_discarded_input_is_real_an_active_target_fires_on_it():
    # the control for the discard test: the same connection, target not refractory when the input lands
    n = net(2, [(0, 1, 250)], stim_to="g")
    n.kick(np.array([0]))
    assert [s for s in run(n, 100) if s] == [[0], [1]]


def test_networks_are_built_on_the_rules_the_environment_names(monkeypatch):
    numba = pytest.importorskip("numba")  # noqa: F841
    from dives.spiking.engine import Network as Engine
    e = np.array([], dtype=int)
    for name, want in (("run1", lif.RUN1), ("published", lif.Params())):
        monkeypatch.setenv("FLY_MODEL", name)
        assert lif.Network(1, e, e, e).p == want
        assert Engine.from_edges(1, e, e, np.zeros(0, dtype=np.float32)).p == want
