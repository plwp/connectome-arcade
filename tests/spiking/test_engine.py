"""The learning engine: identical to the first run's engine with learning off; plasticity does what it says."""

import numpy as np
import pytest

pytest.importorskip("numba")

from dives.fly_doom import lif  # noqa: E402
from dives.spiking.engine import Extras, Network, Plasticity  # noqa: E402


def _random_edges(n=400, e=6000, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, e), rng.integers(0, n, e), rng.integers(-20, 40, e)


def test_spikes_identically_to_the_first_runs_engine():
    n = 400
    pre, post, count = _random_edges(n)
    old = lif.Network(n, pre, post, count)
    new = Network.from_edges(n, pre, post, count.astype(np.float32) * np.float32(0.275))
    inputs = np.arange(30)
    old.no_refractory(inputs)
    new.no_refractory(inputs)
    total = 0
    for step in range(1500):
        if step % 7 == 0 and step < 1000:
            old.kick(inputs[: 10 + step % 20])
            new.kick(inputs[: 10 + step % 20])
        a, b = old.step(), new.step()
        assert np.array_equal(a, b), step
        total += a.size
    assert total > 500
    assert np.array_equal(old.v, new.v) and np.array_equal(old.g, new.g)


def test_run_in_one_call_equals_step_by_step():
    pre, post, count = _random_edges()
    nets = [Network.from_edges(400, pre, post, count.astype(np.float32) * 0.275) for _ in range(2)]
    for net in nets:
        net.kick(np.arange(40))
    _, who, when = nets[0].run(300)
    stepped = [(int(i), s) for s in range(300) for i in nets[1].step()]
    assert stepped == list(zip(who.tolist(), when.tolist()))


def _pair(mode, **kw):
    """Neuron 0 drives neuron 1 through one plastic connection strong enough to fire it."""
    return Network.from_edges(2, [0], [1], [60.0], plastic=[True],
                              plasticity=Plasticity(mode=mode, rate=0.01, ceiling_factor=2.0, **kw))


def _drive(net, times=20):
    for _ in range(times):
        net.kick(np.array([0]))
        net.run(150)


def test_frozen_weights_never_change():
    net = _pair("off")
    _drive(net)
    net.reward(1.0)
    assert net.plastic_weights()[0] == pytest.approx(60.0)


def test_stdp_strengthens_a_connection_that_causes_spikes():
    net = _pair("stdp")
    _drive(net)
    assert net.plastic_weights()[0] > 60.0


def test_rstdp_changes_weights_only_on_reward_and_in_its_direction():
    up, down, none = _pair("rstdp"), _pair("rstdp"), _pair("rstdp")
    for net in (up, down, none):
        _drive(net)
        assert net.plastic_weights()[0] == pytest.approx(60.0)      # eligibility alone moves nothing
        assert net.elig[0] > 0
    up.reward(1.0)
    down.reward(-1.0)
    assert up.plastic_weights()[0] > 60.0 > down.plastic_weights()[0]
    assert none.plastic_weights()[0] == pytest.approx(60.0)


def test_eligibility_fades_so_late_reward_does_little():
    soon, late = _pair("rstdp"), _pair("rstdp")
    for net in (soon, late):
        _drive(net, times=5)
    late.run(25_000)                                                 # five seconds of nothing
    soon.reward(1.0)
    late.reward(1.0)
    assert soon.plastic_weights()[0] - 60.0 > 50 * (late.plastic_weights()[0] - 60.0) >= 0


def test_weights_stay_between_zero_and_their_ceiling():
    net = _pair("rstdp")
    for sign in (1.0, -1.0):
        for _ in range(200):
            _drive(net, times=2)
            net.reward(50.0 * sign)
        w = net.plastic_weights()[0]
        assert 0.0 <= w <= 120.0
    assert net.plastic_weights()[0] == 0.0


def test_only_excitatory_connections_may_be_plastic():
    with pytest.raises(ValueError):
        Network.from_edges(2, [0], [1], [-5.0], plastic=[True])


def test_short_term_depression_weakens_a_busy_synapse_and_recovers():
    net = Network.from_edges(2, [0], [1], [10.0], extras=Extras(std_u=0.5, std_tau=500.0))
    net.no_refractory(np.array([0]))
    peaks = []
    for _ in range(3):
        net.kick(np.array([0]))
        net.run(1)
        peak = 0.0
        for _ in range(40):
            net.run(1)
            peak = max(peak, float(net.g[1]))
        peaks.append(peak)
    assert peaks[0] > peaks[1] > peaks[2]
    net.run(25_000)
    assert net.xs[0] > 0.99


def test_synaptic_scaling_restores_total_input():
    net = Network.from_edges(3, [0, 1], [2, 2], [10.0, 10.0], plastic=[True, True],
                             plasticity=Plasticity(mode="stdp", ceiling_factor=3.0))
    net.set_plastic_weights(np.array([25.0, 5.0], dtype=np.float32))
    net.normalise()
    w = net.plastic_weights()
    assert w.sum() == pytest.approx(20.0) and w[0] == pytest.approx(5 * w[1])


def test_background_input_is_reproducible_by_seed():
    def spikes(seed):
        net = Network.from_edges(50, [0], [1], [1.0], extras=Extras(noise_hz=20.0, noise_mv=60.0), seed=seed)
        return net.run(2000)[1].tolist()
    assert spikes(3) == spikes(3) and spikes(3) != spikes(4) and len(spikes(3)) > 10


def test_eligibility_saturates():
    net = Network.from_edges(2, [0], [1], [60.0], plastic=[True],
                             plasticity=Plasticity(mode="rstdp", a_plus=0.5, a_minus=0.0, elig_max=1.0))
    free = Network.from_edges(2, [0], [1], [60.0], plastic=[True],
                              plasticity=Plasticity(mode="rstdp", a_plus=0.5, a_minus=0.0))
    _drive(net, times=30)
    _drive(free, times=30)
    assert 0.9 < net.elig[0] <= 1.0 < free.elig[0]


# Amendment 6: the learning engine follows the same published refractory rule as the first engine.

def _engine_two_firing_together(params):
    net = Network.from_edges(2, [0], [1], np.array([250 * 0.275], dtype=np.float32), params=params)
    net.kick(np.array([0, 1]))
    out = []
    for i in range(100):
        s = net.step()
        if s.size:
            out.append((round(i * net.p.dt, 1), s.tolist()))
    return out


def test_input_arriving_in_the_refractory_period_is_discarded():
    assert _engine_two_firing_together(lif.Params(stim_to="g")) == [(2.8, [0, 1])]


def test_the_first_runs_rule_is_still_there_to_reproduce_it():
    assert _engine_two_firing_together(lif.RUN1) == [(2.8, [0, 1]), (8.0, [1])]


def test_background_noise_does_not_reach_a_refractory_neuron():
    # one neuron, refractory for the whole run, hit by background events only: its g must stay 0
    p = lif.Params(t_rfc=1000.0)
    net = Network.from_edges(1, [], [], np.zeros(0, dtype=np.float32), params=p,
                             extras=Extras(noise_hz=5000.0, noise_mv=1.0))
    net._refr[0] = net._rfc[0]
    net.run(500)
    assert net.g[0] == 0.0


# Codex's read of PR 125, finding 4: a zero-weight connection must not enter a target twice in a step.

def test_zero_weight_connections_do_not_overflow_the_step_buffer():
    # neurons 0 to 2 each reach 3, 4 and 5 over zero-weight connections: nine pushes into a buffer of six
    pre = np.repeat(np.arange(3), 3)
    post = np.tile(np.arange(3, 6), 3)
    net = Network.from_edges(6, pre, post, np.zeros(9, dtype=np.float32), params=lif.Params(stim_to="v"))
    net._touched = np.full(6 + 16, -7, dtype=np.int64)[:6]      # guard cells after the six real ones
    guard = net._touched.base[6:]
    net.kick(np.arange(3))
    net.run(3)
    assert (guard == -7).all()
    assert sorted(net._touched[:3].tolist()) == [3, 4, 5]


def test_inputs_that_cancel_exactly_still_enter_the_buffer_once():
    # 0 excites 2 by 5 mV, 1 inhibits it by 5 mV (the sum is back at zero), 3 excites it by 5 mV
    net = Network.from_edges(4, [0, 1, 3], [2, 2, 2], np.array([5, -5, 5], dtype=np.float32),
                             params=lif.Params(stim_to="v"))
    net._touched[:] = -7
    net.kick(np.array([0, 1, 3]))
    net.step()
    assert net._touched.tolist() == [2, -7, -7, -7]
    assert net._buf.sum() == pytest.approx(5.0)


# Codex's read of PR 128.

def test_the_step_list_is_clean_for_the_next_step():
    # the same target must take input again on a later step (the visited mark is cleared)
    net = Network.from_edges(2, [0], [1], np.array([3.0], dtype=np.float32), params=lif.Params(stim_to="v"))
    net.no_refractory(np.array([0]))
    for _ in range(2):
        net.kick(np.array([0]))
        net.step()
    assert net._buf.sum() == pytest.approx(6.0)


def test_background_noise_reaches_a_neuron_that_is_not_refractory():
    net = Network.from_edges(1, [], [], np.zeros(0, dtype=np.float32), params=lif.Params(v_th=1e9),
                             extras=Extras(noise_hz=5000.0, noise_mv=1.0))
    net.run(500)
    assert net.g[0] > 0.0


def test_engine_is_not_at_rest_while_refractory_and_direct_stimulation_respects_it():
    net = Network.from_edges(2, [], [], np.zeros(0, dtype=np.float32))
    net.kick(np.array([0]))
    assert net.step().tolist() == [0] and not net.at_rest()
    net.kick(np.array([0, 1]))
    assert net.step().tolist() == [1]
    old = Network.from_edges(1, [], [], np.zeros(0, dtype=np.float32), params=lif.RUN1)
    old.v[0] = -40.0
    assert old.step().tolist() == [0] and old.at_rest()


def test_the_engine_reports_what_the_old_step_list_would_have_held():
    # nine zero-weight pushes among six neurons: the list of before amendment 7 would have been asked for 9
    pre, post = np.repeat(np.arange(3), 3), np.tile(np.arange(3, 6), 3)
    net = Network.from_edges(6, pre, post, np.zeros(9, dtype=np.float32), params=lif.Params(stim_to="v"))
    net.kick(np.arange(3))
    net.run(3)
    assert net.max_old_list_pushes == 9 and net.n == 6


# Codex's re-read of PR 128: four gaps its mutations slipped through.

def test_the_old_list_count_follows_the_running_sum_not_the_weights():
    # 5, then -5 (the sum is back at zero), then 5: the old list took two pushes, with no zero weight anywhere
    net = Network.from_edges(4, [0, 1, 3], [2, 2, 2], np.array([5, -5, 5], dtype=np.float32),
                             params=lif.Params(stim_to="v"))
    net.kick(np.array([0, 1, 3]))
    net.step()
    assert net.max_old_list_pushes == 2


def test_the_old_list_count_keeps_its_largest_step():
    # a step of three pushes, then a step of one: the report stays at three
    net = Network.from_edges(4, [0, 0, 0, 1], [2, 2, 2, 3], np.zeros(4, dtype=np.float32),
                             params=lif.Params(stim_to="v"))
    seen = []
    for i in (0, 1):
        net.kick(np.array([i]))
        net.run(12)
        seen.append(net.max_old_list_pushes)
    assert seen == [3, 3]


def test_the_engine_delivers_to_a_target_that_is_not_refractory():
    # the control for the engine's discard test: same connection, target free when the input lands
    net = Network.from_edges(2, [0], [1], np.array([250 * 0.275], dtype=np.float32), params=lif.Params(stim_to="g"))
    net.kick(np.array([0]))
    fired = [s.tolist() for s in (net.step() for _ in range(100)) if s.size]
    assert fired == [[0], [1]]


@pytest.mark.parametrize("build", [
    lambda p: lif.Network(2, np.array([], int), np.array([], int), np.array([], int), p),
    lambda p: Network.from_edges(2, [], [], np.zeros(0, dtype=np.float32), params=p),
])
@pytest.mark.parametrize("to", ["g", "v"])
def test_direct_stimulation_on_either_variable_skips_a_refractory_neuron(build, to):
    net = build(lif.Params(stim_to="v"))
    net.kick(np.array([0]))
    assert net.step().tolist() == [0]
    net.kick(np.array([0, 1]), to=to)
    assert net.g[0] == 0.0 and net.v[0] == np.float32(net.p.v_rst)
    assert (net.g[1] if to == "g" else net.v[1]) != (0.0 if to == "g" else np.float32(net.p.v_0))


# DishBrain Pong (dives/2026-dishbrain-pong): exact synaptic scaling, carried from the Doom learning run.

def _scaling_net(weights, exact):
    w = np.array(weights, dtype=np.float32)
    n = len(w) + 1
    return Network.from_edges(n, np.arange(len(w)), np.full(len(w), len(w)), w, plastic=np.ones(len(w), dtype=bool),
                              plasticity=Plasticity(mode="stdp", ceiling_factor=3.0, exact_scaling=exact))


def test_exact_scaling_hands_the_clipped_part_to_the_other_inputs():
    # four inputs of 10 mV (ceiling 30); learning leaves one strong and three weak
    net = _scaling_net([10, 10, 10, 10], exact=True)
    net.set_plastic_weights(np.array([28, 1, 1, 1], dtype=np.float32))
    net.normalise()
    w = net.plastic_weights()
    assert abs(w.sum() - 40.0) < 1e-3 and w[0] == 30.0 and np.allclose(w[1:], 10 / 3, atol=1e-3)
    # the scaling of the Doom learning run drops the clipped part: kept as it ran
    old = _scaling_net([10, 10, 10, 10], exact=False)
    old.set_plastic_weights(np.array([28, 1, 1, 1], dtype=np.float32))
    old.normalise()
    assert old.plastic_weights().sum() < 39.0


def test_exact_scaling_cannot_exceed_the_ceilings_and_leaves_a_silenced_neuron_alone():
    net = _scaling_net([10, 10], exact=True)
    net.set_plastic_weights(np.array([0, 0], dtype=np.float32))
    net.normalise()
    assert net.plastic_weights().tolist() == [0.0, 0.0]
    net.set_plastic_weights(np.array([5, 0], dtype=np.float32))        # one input left: it takes the whole total
    net.normalise()
    assert net.plastic_weights().tolist() == [20.0, 0.0]
    four = _scaling_net([10, 10, 10, 10], exact=True)                  # the total is 40 and one input can hold 30
    four.set_plastic_weights(np.array([2, 0, 0, 0], dtype=np.float32))
    four.normalise()
    assert four.plastic_weights().tolist() == [30.0, 0.0, 0.0, 0.0]


def test_exact_scaling_scales_down_as_well_as_up():
    net = _scaling_net([10, 10, 10, 10], exact=True)
    net.set_plastic_weights(np.array([30, 30, 20, 20], dtype=np.float32))
    net.normalise()
    assert np.allclose(net.plastic_weights(), [12, 12, 8, 8], atol=1e-3)


def _two_into_one():
    """Neurons 0 and 1 each drive neuron 2 through a plastic connection strong enough to fire it."""
    net = Network.from_edges(3, [0, 1], [2, 2], [60.0, 60.0], plastic=[True, True],
                             plasticity=Plasticity(mode="rstdp", rate=0.01, ceiling_factor=2.0))
    for _ in range(20):
        net.kick(np.array([0, 1]))
        net.run(150)
    return net


def test_punishment_leaves_spared_connections_alone_and_reward_still_reaches_them():
    punished, rewarded = _two_into_one(), _two_into_one()
    for net in (punished, rewarded):
        assert net.elig[0] > 0 and net.elig[1] > 0
        net.spare(np.array([0]))                        # connections leaving neuron 0 carry the warning
    punished.reward(-1.0)
    assert punished.plastic_weights()[0] == pytest.approx(60.0) and punished.plastic_weights()[1] < 60.0
    rewarded.reward(1.0)
    assert rewarded.plastic_weights()[0] > 60.0 and rewarded.plastic_weights()[1] > 60.0


def test_nothing_is_spared_unless_asked():
    net = _two_into_one()
    net.reward(-1.0)
    assert net.plastic_weights()[0] < 60.0 and net.plastic_weights()[1] < 60.0


def test_sparing_goes_by_the_sender_asked_for_whichever_it_is():
    plastic = Plasticity(mode="rstdp", punish_spares_input=True)
    net = Network.from_edges(4, [0, 1, 2], [3, 3, 3], [60.0, 60.0, 60.0], plastic=[True, True, True], plasticity=plastic)
    assert not net.p_spared.any()
    net.spare(np.array([2]))
    assert net.p_spared.tolist() == [False, False, True]
    net.elig[:] = 1.0
    net.reward(-1.0)
    w = net.plastic_weights()
    assert w[0] < 60.0 and w[1] < 60.0 and w[2] == pytest.approx(60.0)
