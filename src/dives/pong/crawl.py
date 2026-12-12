"""A body for the Pong dive's worm: does the 299-neuron spiking model crawl when its muscles bend one?

Registered in dives/2026-dishbrain-pong/findings/crawl.md (the plan was committed before any run). The pieces:

- `Body`: worm-sim's `PhysicsWorm` (viewer/vendor/worm-sim/body.js; Copyright (c) 2017 Seth Miller, MIT, see
  dives/2026-dishbrain-pong/viewer/vendor/worm-sim/LICENSE.md), ported line for line. 35 nodes, segments
  6 units long, overdamped, 30 times more drag sideways than lengthwise. Each joint's target angle is set by
  the belly-minus-back activation of the muscle row under it. tests/pong/test_pong_crawl.py holds the port to
  the JavaScript, node for node.
- `Muscles`: the published neuromuscular junctions (viewer/build/worm_muscles.csv, OpenWorm c302), each
  junction's count over its muscle cell's total excitatory count, as worm-sim weighs them; acetylcholine
  contracts, GABA relaxes, other transmitters are left out. Activation follows the motor neurons' firing
  with the time constant `TAU_MUSCLE` and never goes below zero.
- `Stretch`: worm-sim's stretch-sensing rule for the B-type motor neurons, and optionally its built-in head
  rhythm, given to the spiking model as pulses. An extra, labelled as one: the wiring has no stretch receptors.
- `edges(k)`: the control. Every connection keeps its sender, sign and strength; receivers are dealt out
  again, so each neuron keeps how many connections it sends and receives but not to and from whom.
- `measure`: forward speed in body lengths a second, undulation frequency, and the phase of the bend along
  the body (which way a bend travels, and the wavelength).

Everything here that is worm-sim's is used under its MIT licence (Copyright (c) 2017 Seth Miller, the LICENSE.md
above): the body, and, translated from its connectome.js, the stretch rule and head rhythm (`Stretch`,
`bend_between`, `motor_role`), the muscle gain, row coupling and junction weighing (`Muscles`, `junction_table`)
and the two command groups that inhibit each other (`network`). THIRD_PARTY.md has the whole account.

Time: the body is stepped as worm-sim steps it, 60 ticks a second and four body updates a tick, so speeds are
comparable with worm-sim's own. The spiking network is stepped 0.2 ms at a time between ticks.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit

from dives.spiking import brains, wormdata
from dives.spiking.engine import Network

VIEWER = Path(__file__).resolve().parents[3] / "dives" / "2026-dishbrain-pong" / "viewer"

# --- the body: worm-sim's, unchanged ---------------------------------------------------------------------
NODES, SEGMENT = 35, 6.0
LENGTH = SEGMENT * (NODES - 1)            # 204 units: one body length
TICK_HZ = 60                              # worm-sim's tick
UPDATES_PER_TICK = 4                      # worm-sim's page and its own update() both do four
DRAG_RATIO = 30.0                         # worm-sim's; see crawl.md for the published range
ROWS = 24


@njit(cache=True)
def _update(x, y, act_d, act_v, seg_len, drag_ratio, bends):
    """PhysicsWorm.update, one call. `bends[i]` gets the sine of joint i's angle (positive toward the belly)."""
    SUBSTEPS = 8
    dt = 0.75
    k_bend = 100.0
    BEND_MAX = 0.4
    k_repel = 1.2
    LENGTH_ITERATIONS = 3
    n = x.shape[0]
    nseg = n - 1
    nact = act_d.shape[0]
    targets = np.zeros(n)
    for i in range(1, nseg):
        idx = min(nact - 1, int(math.floor((i / nseg) * nact)))
        d = act_d[idx]
        v = act_v[idx]
        targets[i] = BEND_MAX * (v - d) / (v + d + 0.6)
    px = x.copy()
    py = y.copy()
    rx = np.zeros(n)
    ry = np.zeros(n)
    for i in range(n):
        for j in range(i + 2, n):
            dx = x[j] - x[i]
            dy = y[j] - y[i]
            dist_sq = dx * dx + dy * dy
            if dist_sq < 144.0:
                dist = math.sqrt(dist_sq)
                if dist == 0.0:
                    dist = 1.0
                f = (12.0 - dist) * k_repel
                fx = (dx / dist) * f
                fy = (dy / dist) * f
                rx[i] -= fx
                ry[i] -= fy
                rx[j] += fx
                ry[j] += fy
    fxs = np.zeros(n)
    fys = np.zeros(n)
    tx = np.zeros(n)
    ty = np.zeros(n)
    for _ in range(SUBSTEPS):
        for i in range(n):
            fxs[i] = rx[i]
            fys[i] = ry[i]
            a = max(0, i - 1)
            b = min(nseg, i + 1)
            tl = math.sqrt((x[a] - x[b]) * (x[a] - x[b]) + (y[a] - y[b]) * (y[a] - y[b]))
            if tl == 0.0:
                tl = 1.0
            tx[i] = (x[a] - x[b]) / tl
            ty[i] = (y[a] - y[b]) / tl
        for i in range(1, nseg):
            v1x = x[i] - x[i - 1]
            v1y = y[i] - y[i - 1]
            v2x = x[i + 1] - x[i]
            v2y = y[i + 1] - y[i]
            len1 = math.sqrt(v1x * v1x + v1y * v1y)
            if len1 == 0.0:
                len1 = 1.0
            len2 = math.sqrt(v2x * v2x + v2y * v2y)
            if len2 == 0.0:
                len2 = 1.0
            cross = v1x * v2y - v1y * v2x
            bends[i] = cross / (len1 * len2)
            angle = math.atan2(cross, v1x * v2x + v1y * v2y)
            torque = k_bend * (targets[i] - angle)
            f1x = (-v1y / len1) * torque / len1
            f1y = (v1x / len1) * torque / len1
            f2x = (-v2y / len2) * torque / len2
            f2y = (v2x / len2) * torque / len2
            fxs[i - 1] += f1x
            fys[i - 1] += f1y
            fxs[i + 1] += f2x
            fys[i + 1] += f2y
            fxs[i] -= f1x + f2x
            fys[i] -= f1y + f2y
        for i in range(n):
            f_along = fxs[i] * tx[i] + fys[i] * ty[i]
            f_across = (fys[i] * tx[i] - fxs[i] * ty[i]) / drag_ratio
            x[i] += (f_along * tx[i] - f_across * ty[i]) * dt
            y[i] += (f_along * ty[i] + f_across * tx[i]) * dt
        for _it in range(LENGTH_ITERATIONS):
            for i in range(nseg):
                dx = x[i + 1] - x[i]
                dy = y[i + 1] - y[i]
                dist = math.sqrt(dx * dx + dy * dy)
                if dist == 0.0:
                    continue
                dx /= dist
                dy /= dist
                a1 = dx * tx[i] + dy * ty[i]
                b1 = (dy * tx[i] - dx * ty[i]) / drag_ratio
                m1x = a1 * tx[i] - b1 * ty[i]
                m1y = a1 * ty[i] + b1 * tx[i]
                a2 = dx * tx[i + 1] + dy * ty[i + 1]
                b2 = (dy * tx[i + 1] - dx * ty[i + 1]) / drag_ratio
                m2x = a2 * tx[i + 1] - b2 * ty[i + 1]
                m2y = a2 * ty[i + 1] + b2 * tx[i + 1]
                lam = (dist - seg_len) / (m1x * dx + m1y * dy + m2x * dx + m2y * dy)
                x[i] += m1x * lam
                y[i] += m1y * lam
                x[i + 1] -= m2x * lam
                y[i + 1] -= m2y * lam
    return px, py


class Body:
    """worm-sim's PhysicsWorm, laid straight along +x from the head at the origin."""

    def __init__(self, drag_ratio: float = DRAG_RATIO, nodes: int = NODES, segment: float = SEGMENT):
        self.x = np.arange(nodes, dtype=np.float64) * segment
        self.y = np.zeros(nodes)
        self.segment, self.drag_ratio = float(segment), float(drag_ratio)
        self.bends = np.zeros(nodes - 1)      # index 0 unused, as in worm-sim (segmentBends[0] is undefined)

    def update(self, dorsal: np.ndarray, ventral: np.ndarray) -> None:
        _update(self.x, self.y, np.asarray(dorsal, np.float64), np.asarray(ventral, np.float64),
                self.segment, self.drag_ratio, self.bends)

    def centroid(self) -> tuple[float, float]:
        return float(self.x.mean()), float(self.y.mean())


# --- muscles --------------------------------------------------------------------------------------------
TAU_MUSCLE = 0.1          # s; Boyle, Berri and Cohen 2012 (crawl.md, section 2)
MUSCLE_GAIN = 7.0         # worm-sim's: full drive holds a muscle at 7, where the bend saturates
MUSCLE_COUPLING = 0.25    # worm-sim's share of excitation passed to neighbouring rows (Liu et al. 2006)
RATE_FULL = 50.0          # spikes a second at which a motor neuron counts as fully on (crawl.md, 3.2)
EXCITES, RELAXES = ("Acetylcholine",), ("GABA",)


def junction_table(names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(neuron index, slot, weight) for every neuromuscular junction. Slot is row x 2, plus 1 on the belly.
    Weight: the junction's count over the total excitatory count onto its muscle cell, negative for GABA."""
    lines = (VIEWER / "build" / "worm_muscles.csv").read_text().splitlines()
    rows = [ln.split(",") for ln in lines if ln and not ln.startswith("#")][1:]
    index = {name: i for i, name in enumerate(names)}
    kept, innervation = [], {}
    for neuron, muscle, count, transmitter in rows:
        m = re.fullmatch(r"M([DV])[LR](\d\d)", muscle)
        sign = 1 if any(t in transmitter for t in EXCITES) else -1 if transmitter in RELAXES else 0
        if not m or not sign or neuron not in index:
            continue
        kept.append((index[neuron], muscle, (int(m.group(2)) - 1) * 2 + (m.group(1) == "V"), sign * int(count)))
        if sign > 0:
            innervation[muscle] = innervation.get(muscle, 0) + int(count)
    out = [(j, slot, c / innervation[muscle]) for j, muscle, slot, c in kept if innervation.get(muscle)]
    j, slot, w = (np.array(v) for v in zip(*out))
    return j.astype(np.int64), slot.astype(np.int64), w.astype(np.float64)


@dataclass
class Muscles:
    names: list[str]
    tau: float = TAU_MUSCLE
    rate_full: float = RATE_FULL
    act: np.ndarray = field(init=False)

    def __post_init__(self):
        self.pre, self.slot, self.weight = junction_table(self.names)
        self.act = np.zeros(ROWS * 2)

    def tick(self, spikes_per_neuron: np.ndarray, seconds: float) -> None:
        """Advance by one tick of `seconds` in which each neuron fired `spikes_per_neuron` times."""
        out = np.minimum(1.0, spikes_per_neuron / (self.rate_full * seconds))
        drive = np.bincount(self.slot, weights=self.weight * out[self.pre], minlength=ROWS * 2).reshape(ROWS, 2)
        c = MUSCLE_COUPLING
        prev = np.vstack([drive[:1], drive[:-1]])
        nxt = np.vstack([drive[1:], drive[-1:]])
        shared = (drive * (1 - c) + (prev + nxt) * c / 2).ravel()
        decay = math.exp(-seconds / self.tau)
        self.act = np.maximum(0.0, self.act * decay + shared * MUSCLE_GAIN * (1 - decay))

    def cut(self, prefixes: tuple[str, ...]) -> None:
        """Drop the junctions of every neuron named a prefix followed by a number (DA1, VA12, ...)."""
        keep = np.array([not re.fullmatch("(" + "|".join(prefixes) + r")\d+", self.names[j]) for j in self.pre])
        self.pre, self.slot, self.weight = self.pre[keep], self.slot[keep], self.weight[keep]

    @property
    def dorsal(self) -> np.ndarray:
        return self.act[0::2]

    @property
    def ventral(self) -> np.ndarray:
        return self.act[1::2]


# --- the network, real or shuffled -----------------------------------------------------------------------

def _derange(pre: np.ndarray, post: np.ndarray, rng) -> np.ndarray:
    out = rng.permutation(post)
    for _ in range(100):
        bad = np.flatnonzero(out == pre)
        if not bad.size:
            return out
        for i in bad:
            k = int(rng.integers(len(out)))
            if out[k] != pre[i] and out[i] != pre[k]:
                out[i], out[k] = out[k], out[i]
    raise RuntimeError("could not remove self-connections")


def edges(wiring: str | int) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(names, pre, post, signed count, chemical) for the real wiring ("real") or shuffle number `wiring`.

    The shuffle is the control: every connection keeps its sender, sign and strength and its receiver is dealt
    out again (chemical receivers permuted among the chemical connections, so every neuron keeps how many it
    sends and receives; gap junctions re-paired from the same ends and kept two-way). No neuron connects to
    itself. Neuromuscular junctions are not touched."""
    w = wormdata.load()
    if wiring == "real":
        return w.names, w.pre, w.post, w.signed_count, w.chemical
    rng = np.random.default_rng([int(wiring), 3100])
    chem = np.flatnonzero(w.chemical)
    gap = np.flatnonzero(~w.chemical)[0::2]
    c_pre, c_post = w.pre[chem], _derange(w.pre[chem], w.post[chem], rng)
    g_a, g_b = w.pre[gap], _derange(w.pre[gap], w.post[gap], rng)
    pre = np.concatenate([c_pre, g_a, g_b])
    post = np.concatenate([c_post, g_b, g_a])
    count = np.concatenate([w.signed_count[chem], w.signed_count[gap], w.signed_count[gap]])
    chemical = np.concatenate([np.ones(len(chem), bool), np.zeros(2 * len(gap), bool)])
    return w.names, pre, post, count, chemical


FORWARD_GROUP = ("AVBL", "AVBR", "PVCL", "PVCR")
BACKWARD_GROUP = ("AVAL", "AVAR", "AVDL", "AVDR")


def network(wiring: str | int, seed: int = 0, command_inhibition: float = 0.0) -> tuple[list[str], Network]:
    """The Pong dive's worm (dives.spiking.brains.worm): same neuron, same weights, no learning, no noise.
    `command_inhibition` (a follow-up, not the registered runs) adds worm-sim's hand-made link: every forward
    command neuron inhibits every backward one and back, with that many synapses' weight."""
    names, pre, post, count, chemical = edges(wiring)
    if command_inhibition:
        idx = {n: i for i, n in enumerate(names)}
        pairs = [(idx[a], idx[b]) for a in FORWARD_GROUP for b in BACKWARD_GROUP]
        pairs += [(b, a) for a, b in pairs]
        pre = np.concatenate([pre, [a for a, _ in pairs]])
        post = np.concatenate([post, [b for _, b in pairs]])
        count = np.concatenate([count, np.full(len(pairs), -command_inhibition)])
    net = Network.from_edges(len(names), pre, post, count.astype(np.float32) * np.float32(brains.WORM_MV_PER_SYNAPSE),
                             plastic=None, plasticity=brains.OFF, seed=seed)
    return names, net


# --- stretch sensing (the labelled extra) ---------------------------------------------------------------
# worm-sim's constants (vendor/worm-sim/connectome.js), unchanged
HEAD_END, NECK_END, PROPRIO_OFFSET, PROPRIO_THRESHOLD = 0.12, 0.2, 0.06, 0.03
SWITCH_BEND, HALF_SWING_TICKS, MIN_HALF_SWING_TICKS = 0.1, 60, 45
MAX_ON_TICKS, REFRACTORY_TICKS = 70, 60
PULSE_HZ = 100.0          # an "on" motor neuron gets a +kick at this rate, an "off" one a -kick (crawl.md, 3.3)


def bend_between(bends: np.ndarray, lo: float, hi: float) -> float:
    """worm-sim's BRAIN.bendBetween: mean bend of the joints whose place i / n lies in [lo, hi]."""
    n = len(bends)
    frac = np.arange(1, n) / n
    pick = (frac >= lo) & (frac <= hi)
    return float(bends[1:][pick].mean()) if pick.any() else 0.0


def motor_role(name: str) -> tuple[str, int] | None:
    if re.fullmatch(r"DB\d+", name):
        return "forward", -1
    if re.fullmatch(r"VB\d+", name):
        return "forward", 1
    if re.fullmatch(r"(SMDD|RMDD)[LR]", name):
        return "head", -1
    if re.fullmatch(r"(SMDV|RMDV)[LR]", name):
        return "head", 1
    return None


@dataclass
class _Motor:
    index: int
    circuit: str
    side: int
    front: float
    on: bool = False
    on_ticks: int = 0
    rest: int = 0


class Stretch:
    """worm-sim's forward-crawling proprioception (BRAIN.proprioception with BRAIN.reversing false): each B-type
    motor neuron switches on when the body just in front of its muscles bends to its side, off when that bend
    reverses, and tires after MAX_ON_TICKS. With `head_rhythm`, the head motor neurons also alternate sides on
    worm-sim's built-in clock. Returns, each tick, the neurons to push up and the neurons to push down."""

    def __init__(self, names: list[str], head_rhythm: bool):
        pre, slot, weight = junction_table(names)
        self.head_rhythm = head_rhythm
        self.phase, self.ticks = 1, 0
        self.motors = []
        for i, name in enumerate(names):
            role = motor_role(name)
            rows = slot[(pre == i) & (weight > 0)] // 2
            if role and rows.size and (role[0] == "forward" or head_rhythm):
                self.motors.append(_Motor(i, role[0], role[1], rows.min() / ROWS))

    def tick(self, bends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.head_rhythm:
            head = bend_between(bends, 0, HEAD_END)
            self.ticks += 1
            if (self.phase * head > SWITCH_BEND and self.ticks >= MIN_HALF_SWING_TICKS) or self.ticks >= HALF_SWING_TICKS:
                self.phase, self.ticks = -self.phase, 0
        up, down = [], []
        for m in self.motors:
            if m.circuit == "head":
                m.on = m.side == self.phase
            else:
                pos = m.front - PROPRIO_OFFSET
                bend = bend_between(bends, 0, HEAD_END) if pos < NECK_END else bend_between(bends, pos - 0.03, pos + 0.03)
                sensed = m.side * bend
                if m.on:
                    if sensed < -PROPRIO_THRESHOLD:
                        m.on = False
                    elif m.on_ticks > MAX_ON_TICKS:
                        m.on, m.rest = False, REFRACTORY_TICKS
                elif m.rest > 0:
                    m.rest -= 1
                elif sensed > PROPRIO_THRESHOLD:
                    m.on = True
            m.on_ticks = m.on_ticks + 1 if m.on else 0
            (up if m.on else down).append(m.index)
        return np.array(up, np.int64), np.array(down, np.int64)


# --- a run ----------------------------------------------------------------------------------------------
HEAD_MOTOR = ("SMDDL", "SMDDR", "SMDVL", "SMDVR", "RMDDL", "RMDDR", "RMDVL", "RMDVR")
FORWARD_COMMAND = ("AVBL", "AVBR")
CHUNK_STEPS = 5           # 1 ms of network between draws of the drive's pulses


@dataclass(frozen=True)
class Arm:
    name: str
    drive_to: tuple[str, ...] = ()
    drive_hz: float = 0.0
    stretch: bool = False
    head_rhythm: bool = False
    command_inhibition: float = 0.0     # follow-up only: synapses of inhibition each way, forward and backward commands
    cut: tuple[str, ...] = ()           # follow-up only: name prefixes whose muscle junctions are cut


@dataclass
class Record:
    """Per tick: centroid, head direction, joint bends, and spikes in the tick of every neuron."""
    xy: np.ndarray            # (ticks, 2)
    heading: np.ndarray       # (ticks, 2) unit vector from centroid to head
    bends: np.ndarray         # (ticks, NODES - 1); column 0 unused
    spikes: np.ndarray        # (ticks,) spikes of the whole network in the tick
    nodes: np.ndarray | None = None   # (ticks, NODES, 2) when asked for
    per_neuron: np.ndarray | None = None   # spikes of each neuron over the whole run (closed loop only)


def _sample(body: Body, rec: dict, k: int, keep_nodes: bool) -> None:
    cx, cy = body.centroid()
    hx, hy = body.x[0] - cx, body.y[0] - cy
    d = math.hypot(hx, hy) or 1.0
    rec["xy"][k] = cx, cy
    rec["heading"][k] = hx / d, hy / d
    rec["bends"][k] = body.bends
    if keep_nodes:
        rec["nodes"][k, :, 0], rec["nodes"][k, :, 1] = body.x, body.y


def _blank(ticks: int, keep_nodes: bool) -> dict:
    return dict(xy=np.zeros((ticks, 2)), heading=np.zeros((ticks, 2)), bends=np.zeros((ticks, NODES - 1)),
                spikes=np.zeros(ticks, np.int64), nodes=np.zeros((ticks, NODES, 2)) if keep_nodes else None)


def run(arm: Arm, wiring: str | int = "real", seconds: float = 35.0, seed: int = 0,
        drag_ratio: float = DRAG_RATIO, rate_full: float = RATE_FULL, keep_nodes: bool = False) -> Record:
    """The spiking worm in closed loop with the body. Drive: independent Poisson pulses of the published input
    weight (68.75 mV onto v) to each driven neuron at `drive_hz`."""
    names, net = network(wiring, seed, arm.command_inhibition)
    index = {n: i for i, n in enumerate(names)}
    driven = np.array([index[n] for n in arm.drive_to], np.int64)
    muscles = Muscles(names, rate_full=rate_full)
    if arm.cut:
        muscles.cut(arm.cut)
    body = Body(drag_ratio)
    stretch = Stretch(names, arm.head_rhythm) if arm.stretch else None
    rng = np.random.default_rng([seed, 31])
    steps_per_s = round(1000.0 / net.p.dt)
    ticks = int(round(seconds * TICK_HZ))
    rec = _blank(ticks, keep_nodes)
    kick = net.p.kick
    done_steps = 0
    per_neuron = np.zeros(len(names))
    for k in range(ticks):
        upto = (k + 1) * steps_per_s // TICK_HZ
        steps = upto - done_steps
        done_steps = upto
        up = down = np.zeros(0, np.int64)
        if stretch is not None:
            up, down = stretch.tick(body.bends)
        counts = np.zeros(len(names))
        left = steps
        while left > 0:
            n = min(CHUNK_STEPS, left)
            p_drive = arm.drive_hz * n * net.p.dt / 1000.0
            if driven.size and p_drive > 0:
                net.kick(driven[rng.random(driven.size) < p_drive], kick)
            if stretch is not None:
                p_on = PULSE_HZ * n * net.p.dt / 1000.0
                if up.size:
                    net.kick(up[rng.random(up.size) < p_on], kick)
                if down.size:
                    net.kick(down[rng.random(down.size) < p_on], -kick)
            _, who, _ = net.run(n)
            if who.size:
                counts += np.bincount(who, minlength=len(names))
            left -= n
        rec["spikes"][k] = int(counts.sum())
        per_neuron += counts
        muscles.tick(counts, 1.0 / TICK_HZ)
        for _ in range(UPDATES_PER_TICK):
            body.update(muscles.dorsal, muscles.ventral)
        _sample(body, rec, k, keep_nodes)
    return Record(**rec, per_neuron=per_neuron)


def replay(spike_ticks: np.ndarray, spike_who: np.ndarray, n_neurons: int, names: list[str], tic_seconds: float,
           seconds: float | None = None, drag_ratio: float = DRAG_RATIO, rate_full: float = RATE_FULL,
           relabel: np.ndarray | None = None, keep_nodes: bool = False) -> Record:
    """Open loop: recorded spikes (tic of each, neuron of each) through the muscles and body. `relabel` maps each
    neuron to the one whose junctions it drives instead (the control for recorded output)."""
    total = float(spike_ticks.max() + 1) * tic_seconds if seconds is None else seconds
    ticks = int(round(total * TICK_HZ))
    t_body = np.minimum(((spike_ticks + 0.5) * tic_seconds * TICK_HZ).astype(np.int64), ticks)
    who = spike_who if relabel is None else relabel[spike_who]
    order = np.argsort(t_body, kind="stable")
    t_body, who = t_body[order], who[order]
    bounds = np.searchsorted(t_body, np.arange(ticks + 1))
    muscles = Muscles(names, rate_full=rate_full)
    body = Body(drag_ratio)
    rec = _blank(ticks, keep_nodes)
    for k in range(ticks):
        sel = who[bounds[k]:bounds[k + 1]]
        counts = np.bincount(sel, minlength=n_neurons).astype(np.float64)
        rec["spikes"][k] = sel.size
        muscles.tick(counts, 1.0 / TICK_HZ)
        for _ in range(UPDATES_PER_TICK):
            body.update(muscles.dorsal, muscles.ventral)
        _sample(body, rec, k, keep_nodes)
    return Record(**rec)


# --- measures --------------------------------------------------------------------------------------------
BAND = (0.05, 3.0)        # Hz searched for the undulation
CRAWL_SPEED = 0.05        # body lengths a second: the least forward speed called a crawl (crawl.md, 3.5)


def measure(rec: Record, start_s: float = 5.0) -> dict:
    """Forward speed, undulation frequency and the bend's travel along the body over the ticks after `start_s`."""
    k0 = int(round(start_s * TICK_HZ))
    xy, heading, bends = rec.xy[k0:], rec.heading[k0:], rec.bends[k0:, 1:]
    seconds = len(xy) / TICK_HZ
    step = np.diff(xy, axis=0)
    forward = float((step * heading[1:]).sum() / LENGTH / seconds)
    net_disp = float(np.hypot(*(xy[-1] - xy[0])) / LENGTH / seconds)
    rms = float(np.sqrt((bends - bends.mean(0)) ** 2).mean()) if len(bends) else 0.0
    out = dict(seconds=round(seconds, 3), forward_bl_s=forward, net_bl_s=net_disp, bend_rms=rms,
               spikes_per_s=float(rec.spikes[k0:].sum() / seconds))
    out.update(wave(bends, TICK_HZ))
    out["crawls"] = bool(out["forward_bl_s"] >= CRAWL_SPEED and out["travels"] == "head_to_tail"
                         and BAND[0] <= out["freq_hz"] <= 2.0)
    return out


def wave(bends: np.ndarray, hz: float) -> dict:
    """Dominant frequency over all joints, then each joint's complex amplitude z at it.

    A bend travelling head to tail lags further behind the head the further back it is, so z turns one way
    from joint to joint; `step` is the amplitude-weighted turn between neighbours, angle(sum z_i conj z_i+1),
    positive head to tail. A standing wave has every z on one line (all joints in phase or half a cycle out):
    `travelling` = 1 - |sum z^2| / sum |z|^2 is 0 for a standing wave and 1 for a pure travelling one.
    Called a travelling wave when `travelling` >= 0.5, the bend turns at least a quarter cycle from head to
    tail, and at least half the joints move with a quarter of the largest amplitude or more."""
    none = dict(freq_hz=0.0, peak_share=0.0, wavelength_bl=None, travelling=0.0, phase_span=0.0, extent=0.0,
                travels="none")
    t, j = bends.shape
    if t < 8 or not np.isfinite(bends).all():
        return none
    b = bends - bends.mean(0)
    if float(np.abs(b).max()) < 1e-6:
        return none
    spec = np.fft.rfft(b, axis=0)
    freqs = np.fft.rfftfreq(t, 1.0 / hz)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    power = (np.abs(spec) ** 2).sum(1)
    if not band.any() or power[band].sum() <= 0:
        return none
    k = int(np.flatnonzero(band)[np.argmax(power[band])])
    near = band & (np.abs(np.arange(len(freqs)) - k) <= 2)
    z = spec[k]                                     # one complex amplitude a joint
    amp = np.abs(z)
    step = float(np.angle((z[:-1] * np.conj(z[1:])).sum()))
    travelling = float(1 - abs((z ** 2).sum()) / (amp ** 2).sum())
    span = abs(step) * (j - 1)
    extent = float((amp >= 0.25 * amp.max()).mean())
    if extent < 0.5:
        travels = "local"
    elif travelling >= 0.5 and span >= math.pi / 2:
        travels = "head_to_tail" if step > 0 else "tail_to_head"
    else:
        travels = "standing"
    return dict(freq_hz=float(freqs[k]), peak_share=float(power[near].sum() / power[band].sum()),
                wavelength_bl=float(2 * math.pi / (abs(step) * (j + 1))) if step else None,
                travelling=travelling, phase_span=float(span), extent=extent, travels=travels)


# --- the positive control: worm-sim itself, headless ------------------------------------------------------
_WORM_SIM = r"""
const fs=require('fs'),vm=require('vm'),path=require('path');
const [dir,seconds,seed]=[process.argv[1],+process.argv[2],+process.argv[3]];
let z=seed>>>0; const ctx={Math:Object.create(Math),console,Float32Array,Float64Array,Int32Array,Array,window:{}};
ctx.Math.random=()=>((z=(1664525*z+1013904223)>>>0)/4294967296);
vm.createContext(ctx);
for(const f of ['constants.js','connectome.js','body.js']) vm.runInContext(fs.readFileSync(path.join(dir,f),'utf8'),ctx,{filename:f});
const out=vm.runInContext(`(function(T){
  BRAIN.setup(); BRAIN.reversing=false; BRAIN.reversalTicks=0; BRAIN.turning=0; BRAIN.reverseDrive=0;
  BRAIN.headRhythm={phase:1,ticks:0}; BRAIN.tailRhythm={phase:1,ticks:0};
  var body=new PhysicsWorm(35,6); for(var i=0;i<35;i++){body.nodes[i].x=i*6; body.nodes[i].y=0;}
  var xy=[],head=[],bends=[],back=[],nodes=[];
  for(var t=0;t<T;t++){
    BRAIN.foodGradient=0; BRAIN.stimulateNoseTouchNeurons=false; BRAIN.stimulateTailTouchNeurons=false;
    BRAIN.stimulateHungerNeurons=true;
    BRAIN.update(body.segmentBends);
    for(var q=0;q<4;q++) body.update(BRAIN.segmentActivations);
    var cx=0,cy=0; for(var i=0;i<35;i++){cx+=body.nodes[i].x; cy+=body.nodes[i].y} cx/=35; cy/=35;
    xy.push([cx,cy]); head.push([body.nodes[0].x,body.nodes[0].y]); nodes.push(body.nodes.map(n=>[n.x,n.y]));
    var b=[0]; for(var i=1;i<34;i++) b.push(body.segmentBends[i]||0); bends.push(b); back.push(BRAIN.reversing?1:0);
  }
  return {xy:xy,head:head,bends:bends,reversing:back,nodes:nodes};
})(${Math.round(seconds*60)})`,ctx);
console.log(JSON.stringify(out));
"""


def worm_sim(seconds: float = 35.0, seed: int = 0) -> tuple[Record, np.ndarray]:
    """worm-sim's own closed loop (graded neurons, its stretch rule, head rhythm, command inhibition) on the same
    body, with nothing touching it but its built-in hunger drive. Returns the record and, per tick, whether it
    was reversing. Needs node."""
    import json
    import shutil
    import subprocess

    vendor = VIEWER / "vendor" / "worm-sim"
    missing = [f for f in ("constants.js", "connectome.js") if not (vendor / f).exists()]
    if missing:
        raise FileNotFoundError(f"worm-sim's {' and '.join(missing)} not downloaded: run tools/fetch_data.py --worm")
    node = shutil.which("node")
    if not node:
        raise RuntimeError("node is not on this machine")
    out = subprocess.run([node, "-e", _WORM_SIM, "--", str(vendor), str(seconds), str(seed)],
                         capture_output=True, text=True, timeout=600, check=True)
    d = json.loads(out.stdout)
    xy, head = np.array(d["xy"]), np.array(d["head"])
    v = head - xy
    heading = v / np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-12)[:, None]
    rec = Record(xy=xy, heading=heading, bends=np.array(d["bends"]), spikes=np.zeros(len(xy), np.int64),
                 nodes=np.array(d["nodes"]))
    return rec, np.array(d["reversing"], bool)
