"""The worm table parser, the sides-scrambled control, the pathway rule, the simulated culture."""

import numpy as np
import pytest

pytest.importorskip("numba")

from dives.spiking import brains, wormdata  # noqa: E402

TABLE = """pre\tpost\ttype\tsynapses
ASHL\tAVAL\tchemical\t3
ASHL\tAVAL\tchemical\t2
ASHR\tAVAR\tchemical\t4
RMED\tAVAL\tchemical\t6
AVAL\tAVAR\telectrical\t2
AVAR\tAVAL\telectrical\t2
AVAL\tpm1\tchemical\t9
GLRL\tAVAL\telectrical\t1
""".splitlines()


def test_worm_table_drops_non_neurons_signs_gaba_and_doubles_gap_junctions():
    w = wormdata.parse(TABLE)
    assert w.names == ["ASHL", "ASHR", "AVAL", "AVAR", "RMED"]
    edges = {(w.names[a], w.names[b], bool(c)): int(k)
             for a, b, k, c in zip(w.pre, w.post, w.signed_count, w.chemical)}
    assert edges == {("ASHL", "AVAL", True): 5, ("ASHR", "AVAR", True): 4, ("RMED", "AVAL", True): -6,
                     ("AVAL", "AVAR", False): 2, ("AVAR", "AVAL", False): 2}


def test_the_26_gaba_neurons():
    assert len(wormdata.GABA) == 26


def test_worm_partner_swaps_a_final_l_or_r_only_where_the_twin_exists():
    names = ["ASHL", "ASHR", "AVL", "DVB", "RMDL", "RMDR", "VB1"]
    assert brains.worm_partner(names).tolist() == [1, 0, 2, 3, 5, 4, 6]


def test_lateral_keeps_senders_and_strengths_and_only_moves_targets_to_their_twin():
    post = np.array([0, 1, 2, 0, 1, 2] * 50)
    partner = np.array([1, 0, 2])
    out = brains.lateral(post, partner, seed=7)
    assert set(np.unique(out[post == 2])) == {2}
    moved = out != post
    assert 0.3 < moved[post != 2].mean() < 0.7
    assert np.array_equal(out[moved], partner[post[moved]])
    assert np.array_equal(out, brains.lateral(post, partner, seed=7))


def test_pathway_marks_only_excitatory_connections_within_two_steps():
    #        0 -> 1 -> 2      0 -> 2 direct      0 -> 3 -> 4 -> 2 (three steps)      1 -| 2 inhibitory copy
    pre = np.array([0, 1, 0, 0, 3, 4, 1])
    post = np.array([1, 2, 2, 3, 4, 2, 2])
    weight = np.array([5, 5, 5, 5, 5, 5, -5])
    mask = brains.pathway(5, pre, post, weight, sources=np.array([0]), targets=np.array([2]))
    assert mask.tolist() == [True, True, True, False, False, False, False]


def test_culture_is_80_20_wired_locally_and_bursts_on_its_own():
    spec = brains.CultureSpec(neurons=1500)
    b = brains.culture(seed=1, spec=spec)
    inhibitory, xy = b.facts["inhibitory"], b.facts["xy"]
    assert inhibitory.mean() == pytest.approx(0.2, abs=0.01)
    pre = np.repeat(np.arange(b.net.n), np.diff(b.net._indptr))
    d = np.hypot(*(xy[pre] - xy[b.net._post]).T)
    anywhere = np.random.default_rng(0).permutation(b.net._post)
    assert np.median(d) < 0.5 * np.median(np.hypot(*(xy[pre] - xy[anywhere]).T))
    assert (b.net.w[inhibitory[pre]] < 0).all() and (b.net.w[~inhibitory[pre]] > 0).all()
    assert not inhibitory[b.net.p_pre].any() and not inhibitory[b.net.p_post].any()
    assert not set(b.pools) & (brains.UNUSABLE | brains.CONTROL)
    per_100ms = np.array([b.net.run(500)[1].size for _ in range(200)]) / b.net.n      # 20 seconds
    bursting = per_100ms > 0.5
    starts = int((bursting[1:] & ~bursting[:-1]).sum())
    assert 2 <= starts <= 40                      # network bursts, seconds apart
    assert np.median(per_100ms) < 0.1             # and quiet in between


def test_toy_brain_learns_nothing_when_frozen():
    b = brains.build("toy", mode="off")
    before = b.net.plastic_weights()
    b.net.kick(b.pools[9])
    b.net.run(500)
    b.net.reward(1.0)
    assert np.array_equal(before, b.net.plastic_weights())


# The Pong layouts (dives/2026-dishbrain-pong).

def test_pong_channels_are_usable_distinct_and_laid_out_as_registered():
    s, up, down = brains.PONG_SENSORY, brains.PONG_UP, brains.PONG_DOWN
    assert len(s) == 8 and len(up) == len(down) == 8 and len(set(s + up + down)) == 24
    assert not set(s + up + down) & (brains.UNUSABLE | brains.CONTROL)
    # sensory: one site per row, zig-zag over columns 1 and 2; motor: columns 5 and 6, rows down-up-down-up in pairs
    assert [(c // 8, c % 8) for c in s] == [(1, 0), (2, 1), (1, 2), (2, 3), (1, 4), (2, 5), (1, 6), (2, 7)]
    assert all(c // 8 in (5, 6) and (c % 8) // 2 % 2 == 1 for c in up)
    assert all(c // 8 in (5, 6) and (c % 8) // 2 % 2 == 0 for c in down)


def test_the_pong_culture_is_the_same_culture_with_the_sensory_electrodes_as_its_inputs():
    a, b = brains.build("culture", seed=3), brains.build("culture", seed=3, layout="pong")
    assert b.stim_channels == brains.PONG_SENSORY and a.stim_channels != b.stim_channels
    assert np.array_equal(a.net.w, b.net.w) and all(np.array_equal(a.pools[c], b.pools[c]) for c in a.pools)


def test_the_pong_worm_reads_dorsal_and_ventral_head_motor_neurons_and_hears_eight_sensory_classes():
    pools = brains.worm_pong_pools()
    assert [pools[c] for c in brains.PONG_SENSORY] == [
        (k + "L", k + "R") for k in ("ADF", "ADL", "AFD", "ASE", "ASG", "ASH", "ASI", "ASJ")]
    up = sorted(n for c in brains.PONG_UP if c in pools for n in pools[c])
    down = sorted(n for c in brains.PONG_DOWN if c in pools for n in pools[c])
    assert up == ["RMDDL", "RMDDR", "SMDDL", "SMDDR"] and down == ["RMDVL", "RMDVR", "SMDVL", "SMDVR"]
    assert set(pools) <= set(brains.PONG_SENSORY + brains.PONG_UP + brains.PONG_DOWN)


def test_the_exact_rules_are_the_doom_rules_with_exact_scaling():
    for name in ("stdp", "rstdp"):
        old, new = brains.RULES[name], brains.RULES[name + "_exact"]
        assert new.exact_scaling and not old.exact_scaling
        assert {**old.__dict__, "exact_scaling": True} == new.__dict__


def test_the_sparing_reward_rule_marks_every_connection_that_leaves_a_stimulated_neuron():
    rule = brains.RULES["rstdp_spare"]
    assert rule.mode == "rstdp" and rule.exact_scaling and rule.punish_spares_input
    assert not brains.RULES["rstdp_exact"].punish_spares_input and not brains.RULES["rstdp"].punish_spares_input
    toy = brains.build("toy", mode="rstdp_spare")           # every toy connection leaves an input neuron
    assert toy.net.p_spared.all()
    assert not brains.build("toy", mode="rstdp_exact").net.p_spared.any()
    c = brains.build("culture", seed=1, mode="rstdp_spare")
    stimulated = np.concatenate([c.pools[ch] for ch in c.stim_channels])
    assert np.array_equal(c.net.p_spared, np.isin(c.net.p_pre, stimulated))
    assert 0 < c.net.p_spared.mean() < 0.5


@pytest.mark.parametrize("name", ["fly", "worm", "generic", "culture", "toy"])
def test_sparing_is_set_for_every_kind_of_brain_from_its_own_stimulated_neurons(name, monkeypatch):
    toy = brains._build("toy", "real", 0, "rstdp_spare", "doom")
    monkeypatch.setattr(brains, "_build", lambda *a: toy)       # the archive's wiring is not in the test run
    b = brains.build(name, mode="rstdp_spare")
    stimulated = np.concatenate([b.pools[c] for c in b.stim_channels])
    assert np.array_equal(b.net.p_spared, np.isin(b.net.p_pre, stimulated)) and b.net.p_spared.any()
