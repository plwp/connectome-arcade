"""The body, muscles, control and measures of the crawl exploration (dives.pong.crawl; findings/crawl.md)."""

import json
import math
import shutil
import subprocess

import numpy as np
import pytest

from dives.pong import crawl

try:                                  # read as the module loads, as test_pong_explore.py does: the table is in the archive
    NAMES = crawl.wormdata.load().names
except Exception:
    NAMES = None
needs_worm = pytest.mark.skipif(NAMES is None, reason="the worm wiring table is not on this machine")

_JS = r"""
const fs=require('fs'),vm=require('vm'); const [file,updates]=[process.argv[1],+process.argv[2]];
const ctx={Math,console,Array,Float32Array}; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(file,'utf8'),ctx);
vm.runInContext(`
var body=new PhysicsWorm(35,6);
for(var i=0;i<35;i++){body.nodes[i].x=i*6;body.nodes[i].y=0;}
var acts=[]; for(var r=0;r<24;r++) acts.push({dorsal:0,ventral:0});
for(var u=0;u<${updates};u++){
  for(var r=0;r<24;r++){var p=Math.sin(2*Math.PI*(u/240 - r/16)); acts[r].dorsal=Math.max(0,3*p); acts[r].ventral=Math.max(0,-3*p);}
  body.update(acts);
}
var out={x:body.nodes.map(n=>n.x),y:body.nodes.map(n=>n.y),bends:body.segmentBends.slice(1)};`,ctx);
console.log(JSON.stringify(vm.runInContext('out',ctx)));
"""


def _wave_acts(u):
    p = np.sin(2 * np.pi * (u / 240 - np.arange(24) / 16))
    return np.maximum(0, 3 * p), np.maximum(0, -3 * p)


def test_the_body_is_worm_sims_node_for_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not on this machine")
    updates = 600
    out = subprocess.run([node, "-e", _JS, "--", str(crawl.VIEWER / "vendor" / "worm-sim" / "body.js"), str(updates)],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    js = json.loads(out.stdout)
    body = crawl.Body()
    for u in range(updates):
        body.update(*_wave_acts(u))
    assert np.allclose(body.x, js["x"], atol=1e-6) and np.allclose(body.y, js["y"], atol=1e-6)
    assert np.allclose(body.bends[1:], js["bends"], atol=1e-9)
    assert abs(body.x[0]) > 1.0                         # and it went somewhere, so the comparison means something


def _drive(body, updates, direction):
    for u in range(updates):
        d, v = _wave_acts(u if direction > 0 else -u)
        body.update(d, v)


def test_a_body_with_no_activation_does_not_move():
    body = crawl.Body()
    for _ in range(200):
        body.update(np.zeros(24), np.zeros(24))
    assert np.array_equal(body.x, np.arange(35) * 6.0) and not body.y.any()


def test_a_bend_travelling_head_to_tail_carries_the_body_forward_and_the_reverse_backward():
    """The head is node 0 at x = 0 and the body lies along +x, so forward is -x."""
    fwd, back = crawl.Body(), crawl.Body()
    _drive(fwd, 2400, +1)
    _drive(back, 2400, -1)
    assert fwd.centroid()[0] < crawl.LENGTH / 2 - 0.3 * crawl.LENGTH
    assert back.centroid()[0] > crawl.LENGTH / 2 + 0.3 * crawl.LENGTH


def test_without_anisotropic_drag_the_same_wave_goes_almost_nowhere():
    slip, grip = crawl.Body(drag_ratio=1.0), crawl.Body()
    _drive(slip, 2400, +1)
    _drive(grip, 2400, +1)
    centre = crawl.LENGTH / 2
    assert abs(slip.centroid()[0] - centre) < 0.1 * abs(grip.centroid()[0] - centre)


def _synthetic(k, f=0.5, seconds=30, joints=33, standing=False):
    t = np.arange(int(seconds * 60))[:, None] / 60
    s = np.arange(1, joints + 1)[None, :] / (joints + 1)
    if standing:
        return 0.2 * np.sin(2 * np.pi * f * t) * np.cos(np.pi * s)
    return 0.2 * np.sin(2 * np.pi * f * t - k * s)


def test_the_wave_measure_reads_frequency_wavelength_and_direction():
    k = 2 * np.pi / 0.65                                # wavelength 0.65 body lengths, head to tail
    w = crawl.wave(_synthetic(k), 60)
    assert w["freq_hz"] == pytest.approx(0.5, abs=0.04)
    assert w["travels"] == "head_to_tail" and w["wavelength_bl"] == pytest.approx(0.65, rel=0.02)
    assert crawl.wave(_synthetic(-k), 60)["travels"] == "tail_to_head"
    assert crawl.wave(_synthetic(k, standing=True), 60)["travels"] == "standing"
    assert crawl.wave(np.zeros((1800, 33)), 60)["travels"] == "none"


def test_measure_reads_forward_speed_along_the_bodys_own_heading():
    ticks = 600
    xy = np.column_stack([-np.arange(ticks) * 0.5, np.zeros(ticks)])          # moving toward -x ...
    heading = np.tile([-1.0, 0.0], (ticks, 1))                              # ... which is where its head is
    rec = crawl.Record(xy=xy, heading=heading, bends=np.zeros((ticks, 34)), spikes=np.zeros(ticks, np.int64))
    m = crawl.measure(rec, start_s=0)
    assert m["forward_bl_s"] == pytest.approx(0.5 * 60 / crawl.LENGTH, rel=0.01)
    back = crawl.measure(crawl.Record(xy=xy, heading=-heading, bends=rec.bends, spikes=rec.spikes), start_s=0)
    assert back["forward_bl_s"] < 0 and not back["crawls"]


@needs_worm
def test_each_muscle_cell_sums_to_one_over_its_excitatory_junctions():
    names = NAMES
    pre, slot, w = crawl.junction_table(names)
    assert set(np.unique(slot)) <= set(range(48))
    pos = np.bincount(slot, weights=np.where(w > 0, w, 0), minlength=48)
    assert pos.max() <= 2 + 1e-9                         # two cells (left, right) a row and side, each summing to one
    assert (w < 0).any()                                 # GABA junctions are kept, as relaxing
    db = names.index("DB1")
    assert all(s % 2 == 0 for s in slot[pre == db])      # DB1 is a dorsal motor neuron
    vb = names.index("VB3")
    assert all(s % 2 == 1 for s in slot[pre == vb])


@needs_worm
def test_muscles_follow_firing_with_their_time_constant_and_never_go_negative():
    names = NAMES
    m = crawl.Muscles(names)
    spikes = np.zeros(len(names))
    spikes[names.index("VB5")] = 1000                    # far over full rate
    for _ in range(120):
        m.tick(spikes, 1 / 60)
    on = m.ventral.copy()
    assert on.max() > 1 and not m.dorsal[:20].any()
    m.tick(np.zeros(len(names)), crawl.TAU_MUSCLE)
    assert m.ventral.max() == pytest.approx(on.max() * math.exp(-1), rel=1e-6)
    gaba = np.zeros(len(names))
    gaba[names.index("VD5")] = 1000
    fresh = crawl.Muscles(names)
    fresh.tick(gaba, 1 / 60)
    assert not fresh.act.any()                           # relaxing a muscle at rest leaves it at rest


@needs_worm
def test_the_real_network_is_the_pong_worm():
    from dives.spiking import brains
    _, net = crawl.network("real")
    pong = brains.worm(layout="pong").net
    assert np.array_equal(net._indptr, pong._indptr) and np.array_equal(net._post, pong._post)
    assert np.array_equal(net.w, pong.w)


@needs_worm
def test_a_shuffle_keeps_every_neurons_counts_signs_and_strengths_but_not_its_partners():
    names, pre, post, count, chem = crawl.edges("real")
    _, spre, spost, scount, schem = crawl.edges(1)
    n = len(names)
    for a, b in ((pre[chem], spre[schem]), (post[chem], spost[schem])):
        assert np.array_equal(np.bincount(a, minlength=n), np.bincount(b, minlength=n))
    assert sorted(count[chem]) == sorted(scount[schem]) and sorted(count) == sorted(scount)
    # a chemical connection's sign still goes with its sender
    gaba = np.array([nm in crawl.wormdata.GABA for nm in names])
    assert ((scount[schem] < 0) == gaba[spre[schem]]).all()
    assert not (spre == spost).any()
    gap = set(zip(spre[~schem].tolist(), spost[~schem].tolist()))
    assert all((b, a) in gap for a, b in gap)
    assert np.array_equal(np.bincount(np.concatenate([pre[~chem]]), minlength=n),
                          np.bincount(np.concatenate([spre[~schem]]), minlength=n))
    same = len(set(zip(pre[chem].tolist(), post[chem].tolist())) & set(zip(spre[schem].tolist(), spost[schem].tolist())))
    assert same < 0.15 * chem.sum()                      # hubs keep some by chance (about 8% for shuffle 1)
    assert not np.array_equal(crawl.edges(2)[2], spost)


@needs_worm
def test_a_b_type_neuron_switches_on_when_the_body_in_front_of_it_bends_to_its_side():
    names = NAMES
    st = crawl.Stretch(names, head_rhythm=False)
    vb6, db4 = names.index("VB6"), names.index("DB4")
    m = {mo.index: mo for mo in st.motors}
    pos = m[vb6].front - crawl.PROPRIO_OFFSET
    bends = np.zeros(34)
    joints = np.arange(1, 34) / 34
    bends[1:][np.abs(joints - pos) <= 0.03] = 0.2        # a belly-ward bend just in front of VB6's muscles
    up, down = st.tick(bends)
    assert vb6 in up and vb6 not in down
    assert names.index("SMDVL") not in up and names.index("SMDVL") not in down   # no head rhythm asked for
    bends[1:][np.abs(joints - (m[db4].front - crawl.PROPRIO_OFFSET)) <= 0.03] = -0.2
    up, _ = st.tick(bends)
    assert db4 in up


@needs_worm
def test_the_head_rhythm_alternates_the_head_motor_neurons():
    names = NAMES
    st = crawl.Stretch(names, head_rhythm=True)
    smdv, smdd = names.index("SMDVL"), names.index("SMDDL")
    seen = []
    for _ in range(130):
        up, _ = st.tick(np.zeros(34))
        seen.append((smdv in up, smdd in up))
    assert seen[0] == (True, False) and (False, True) in seen and seen.count((True, True)) == 0


@needs_worm
def test_left_alone_the_spiking_worm_is_silent_and_its_body_still():
    rec = crawl.run(crawl.Arm("still"), seconds=2.0)
    assert not rec.spikes.any()
    assert np.allclose(rec.xy, rec.xy[0]) and not rec.bends.any()


@needs_worm
def test_replay_puts_recorded_spikes_on_the_right_muscles():
    names = NAMES
    vb = names.index("VB5")
    ticks = np.arange(0, 300, 2)                         # 10 ms tics, a spike every 20 ms for three seconds
    rec = crawl.replay(ticks, np.full(ticks.size, vb), len(names), names, 0.01, seconds=3.0)
    assert rec.spikes.sum() == ticks.size
    assert rec.bends[-1, 10:25].max() > 0.05             # a belly-ward bend about the middle of the body
    swapped = np.arange(len(names))
    swapped[vb] = names.index("DB4")
    other = crawl.replay(ticks, np.full(ticks.size, vb), len(names), names, 0.01, seconds=3.0, relabel=swapped)
    assert other.bends[-1].min() < -0.05


def test_a_recording_is_read_whole_from_the_page_data():
    from dives.pong import crawl_runs
    tics, who, n, tic_s = crawl_runs.recording("worm.straight.stim.s201")
    assert n == 299 and tic_s == 0.01 and tics.size == who.size == 1824337
    assert tics.max() < 120000 and (np.diff(tics) >= 0).all()


@needs_worm
def test_the_recording_control_only_swaps_neurons_that_have_muscles():
    from dives.pong import crawl_runs
    lab = crawl_runs.relabel(NAMES, 1)
    pre, _, _ = crawl.junction_table(NAMES)
    motor = np.unique(pre)
    other = np.setdiff1d(np.arange(len(NAMES)), motor)
    assert np.array_equal(lab[other], other) and sorted(lab[motor]) == sorted(motor)
    assert (lab[motor] != motor).mean() > 0.9


def test_every_arm_is_one_of_the_registered_parts():
    from dives.pong import crawl_runs
    a = crawl_runs.arms()
    assert len(a) == 1 + 4 * len(crawl_runs.RATES)
    assert not a["a"].drive_to and a["d_stretch_head_30"].head_rhythm and not a["d_stretch_30"].head_rhythm
    assert a["c_avb_100"].drive_to == ("AVBL", "AVBR") and not a["c_avb_100"].stretch


@needs_worm
def test_the_follow_ups_add_command_inhibition_and_cut_only_what_they_say():
    import re
    _, plain = crawl.network("real")
    _, inh = crawl.network("real", command_inhibition=20.0)
    assert inh.w.size == plain.w.size + 32 and (inh.w == np.float32(-40.0)).sum() >= 32
    m = crawl.Muscles(NAMES)
    before = {NAMES[j] for j in m.pre}
    m.cut(("DA", "VA", "AS"))
    after = {NAMES[j] for j in m.pre}
    gone = before - after
    assert gone and all(re.fullmatch(r"(DA|VA|AS)\d+", n) for n in gone)
    assert {"DB1", "VB5", "DD3", "VD7"} <= after and not any(re.fullmatch(r"(DA|VA|AS)\d+", n) for n in after)
