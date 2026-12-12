"""The networks that can sit behind the Cortical Labs API: fly, worm, dish culture, generic.

Each builder returns a `Brain`: the network, which neurons each MEA channel stimulates and reads, and
how it is stepped. A channel's pool is fixed by a rule (cell type and side, neuron name, or distance
from the electrode), never picked by hand. Every constant here is registered in the dive README
(amendment 3) and was set before any test-seed episode.

Wiring variants, the same for every brain that has a left and a right:
    "real"     the published wiring
    "lateral"  each connection keeps its sender, sign and strength and lands on its target or on the
               target's opposite-side partner with equal chance, so signals still travel but no longer
               know their side (the control the first run's review asked for)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from dives.fly_doom.lif import Params, default_params

from .engine import Extras, Network, Plasticity

# The Cortical Labs array: channel = column x 8 + row (cl/analysis/_metrics/_mea_layout.py).
GRID = 8
UNUSABLE = frozenset({0, 4, 7, 56, 63})
# Simulator-only control channels. A pulse on one never reaches a neuron.
REWARD, PUNISH, SAVE = 1, 2, 3
CONTROL = frozenset({REWARD, PUNISH, SAVE})

# The Doom game's channels (dives.fly_doom.channels), reused for every brain.
STIM_LEFT, STIM_RIGHT = (9, 10), (14, 13)
READ_LEFT, READ_RIGHT = (49, 50, 51, 57), (54, 53, 52, 62)

# Learning-rule constants, one set for every brain (README amendment 3).
# Reward-modulated: only the causal half of the timing rule (sender before receiver) builds eligibility. With
# the depression half included, a strongly driven input that fires more often than its target collects
# net negative eligibility and reward then weakens the very pathway that acted (seen in a unit test).
# Eligibility saturates at 1 after about twenty causal pairings; a reward pulse then moves a fully eligible
# connection by 2% of its ceiling. Unbounded, the always-active worm and generic networks were wiped to
# zero by their first punishment in the pilot.
RSTDP = Plasticity(mode="rstdp", a_plus=0.05, a_minus=0.0, tau_pre=20.0, tau_post=20.0, tau_elig=1000.0,
                   rate=0.02, elig_max=1.0, ceiling_factor=3.0)
STDP = Plasticity(mode="stdp", a_plus=1.0, a_minus=1.05, tau_pre=20.0, tau_post=20.0,
                  rate=0.0001, ceiling_factor=3.0)
OFF = Plasticity(mode="off", ceiling_factor=3.0)
RULES = {"off": OFF, "rstdp": RSTDP, "stdp": STDP,
         # the Pong dive: the same rules with exact synaptic scaling (engine.Network.normalise)
         "stdp_exact": replace(STDP, exact_scaling=True), "rstdp_exact": replace(RSTDP, exact_scaling=True),
         # the Doom dive's amendment 8: as rstdp_exact, and punishment spares the connections that leave
         # the stimulated neurons
         "rstdp_spare": replace(RSTDP, exact_scaling=True, punish_spares_input=True)}

# The Pong layout (dives/2026-dishbrain-pong README): the paper's arrangement at the scale of an 8 x 8 array.
# Eight sensory sites, one per row, zig-zag over columns 1 and 2; two motor blocks in columns 5 and 6, each
# split into a "down" pair of rows and an "up" pair, as the paper's configuration 3 (down, up | down, up).
PONG_SENSORY = tuple((1 + r % 2) * 8 + r for r in range(8))
PONG_UP = tuple(c * 8 + r for c in (5, 6) for r in (2, 3, 6, 7))
PONG_DOWN = tuple(c * 8 + r for c in (5, 6) for r in (0, 1, 4, 5))


@dataclass
class Brain:
    name: str
    net: Network
    pools: dict[int, np.ndarray]          # channel -> neurons stimulated by it and read through it
    stim_channels: tuple[int, ...]
    rests: bool = True                    # silent without input, so quiet stretches can be skipped
    facts: dict = field(default_factory=dict)


def lateral(post: np.ndarray, partner: np.ndarray, seed: int) -> np.ndarray:
    """Targets with each connection's side scrambled. `partner[i]` is i's opposite-side twin, or i."""
    rng = np.random.default_rng(seed)
    swap = rng.random(len(post)) < 0.5
    return np.where(swap, partner[post], post).astype(post.dtype)


def pathway(n: int, pre: np.ndarray, post: np.ndarray, weight: np.ndarray,
            sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Mask of the excitatory connections on a path of one or two steps from `sources` to `targets`."""
    exc = weight > 0
    is_s = np.zeros(n, dtype=bool)
    is_s[sources] = True
    is_t = np.zeros(n, dtype=bool)
    is_t[targets] = True
    after_s = np.zeros(n, dtype=bool)
    after_s[post[is_s[pre] & exc]] = True
    before_t = np.zeros(n, dtype=bool)
    before_t[pre[is_t[post] & exc]] = True
    mid = after_s & before_t & ~is_s & ~is_t
    return exc & ((is_s[pre] & (is_t[post] | mid[post])) | (mid[pre] & is_t[post]))


# fly ---------------------------------------------------------------------------------------------

def fly(wiring: str = "real", seed: int = 0, mode: str = "off") -> Brain:
    """The FlyWire model of the first run. Plastic: the excitatory connections on paths of at most two
    steps from the looming detectors (LPLC2, LC4) to the steering neuron DNa02, both sides."""
    from dives.fly_doom import connectome as C
    from dives.fly_doom.channels import CHANNEL_MAP
    from dives.fly_doom.flysource import real_network

    kind = {"real": "fly", "lateral": "lateral"}[wiring]
    real_network(kind, seed)                                  # builds the cache if it is not there
    z = np.load(C.archive() / "derived" / f"network_{kind}_{0 if kind == 'fly' else seed}.npz")
    n, indptr, post, count = int(z["n"]), z["indptr"], z["post"], z["weight"]
    pools = {c.channel: z[f"pool_{c.channel}"] for c in CHANNEL_MAP}
    stim = tuple(c.channel for c in CHANNEL_MAP if c.role == "stim")
    pre = np.repeat(np.arange(n), np.diff(indptr))
    plastic = pathway(n, pre, post, count, np.concatenate([pools[c] for c in stim]),
                      np.concatenate([pools[49], pools[54]]))
    params = default_params()
    net = Network(n, indptr, post, count.astype(np.float32) * np.float32(params.w_syn), params=params,
                  plasticity=RULES[mode], plastic=plastic, seed=seed)
    return Brain("fly", net, pools, stim, facts=dict(neurons=n, plastic=int(plastic.sum())))


# worm --------------------------------------------------------------------------------------------

WORM_STIM = {9: ("ASHL",), 10: ("ADLL", "AWBL"), 14: ("ASHR",), 13: ("ADLR", "AWBR")}
WORM_MOTOR = ("SMDD", "SMDV", "RMD", "RMDD", "RMDV")        # head motor neuron classes, each with L and R
WORM_READ = {49: tuple(c + "L" for c in WORM_MOTOR), 54: tuple(c + "R" for c in WORM_MOTOR),
             41: ("AVAL",), 46: ("AVAR",)}                   # 41/46: backward command neurons, recorded only
WORM_MV_PER_SYNAPSE = 2.0
GENERIC_MV_PER_SYNAPSE = 5.0


def worm_partner(names: list[str]) -> np.ndarray:
    """Opposite-side twin by name: a final L or R swapped, where that names another neuron."""
    index = {name: i for i, name in enumerate(names)}
    partner = np.arange(len(names))
    for i, name in enumerate(names):
        if name[-1] in "LR":
            twin = name[:-1] + ("R" if name[-1] == "L" else "L")
            partner[i] = index.get(twin, i)
    return partner


# Pong: the first eight amphid sensory classes in alphabetical order, one class (left and right) a site;
# the head motor neurons that bend the head dorsally read as "up", ventrally as "down".
WORM_PONG_SENSORY = ("ADF", "ADL", "AFD", "ASE", "ASG", "ASH", "ASI", "ASJ")
WORM_PONG_UP = ("SMDDL", "SMDDR", "RMDDL", "RMDDR")
WORM_PONG_DOWN = ("SMDVL", "SMDVR", "RMDVL", "RMDVR")


def worm_pong_pools() -> dict[int, tuple[str, ...]]:
    pools = {ch: (k + "L", k + "R") for ch, k in zip(PONG_SENSORY, WORM_PONG_SENSORY)}
    pools.update({ch: (name,) for ch, name in zip(PONG_UP, WORM_PONG_UP)})
    pools.update({ch: (name,) for ch, name in zip(PONG_DOWN, WORM_PONG_DOWN)})
    return pools


def worm(wiring: str = "real", seed: int = 0, mode: str = "off", layout: str = "doom") -> Brain:
    """The C. elegans hermaphrodite connectome as integrate-and-fire neurons (README amendment 3).

    Chemical synapses are signed by the sender's transmitter (GABA inhibitory, everything else
    excitatory); a gap junction is an excitatory connection each way. Plastic: every excitatory chemical
    connection.
    """
    from . import wormdata

    w = wormdata.load()
    names, n = w.names, len(w.names)
    post = w.post if wiring == "real" else lateral(w.post, worm_partner(names), seed)
    index = {name: i for i, name in enumerate(names)}
    members_of = worm_pong_pools() if layout == "pong" else {**WORM_STIM, **WORM_READ}
    pools = {ch: np.array([index[x] for x in members]) for ch, members in members_of.items()}
    net = Network.from_edges(n, w.pre, post, w.signed_count.astype(np.float32) * np.float32(WORM_MV_PER_SYNAPSE),
                             plastic=(w.signed_count > 0) & w.chemical, plasticity=RULES[mode], seed=seed)
    return Brain("worm", net, pools, PONG_SENSORY if layout == "pong" else tuple(WORM_STIM),
                 facts=dict(neurons=n, connections=len(w.pre), plastic=int(net.p_edge.size)))


def generic(seed: int = 0, mode: str = "off") -> Brain:
    """A random network the size of the worm's: the same number of neurons and connections and the same
    weights, with sender and receiver of every connection drawn at random. Input and read-out pools are
    random neurons, as many as the worm's. Plastic: every excitatory connection."""
    from . import wormdata

    w = wormdata.load()
    n = len(w.names)
    rng = np.random.default_rng(seed)
    inhibitory = rng.permutation(n) < round(n * w.inhibitory_share)
    count = np.abs(rng.permutation(w.signed_count))
    pre = rng.integers(0, n, len(count))
    post = rng.integers(0, n, len(count))
    count = np.where(inhibitory[pre], -count, count)
    order = rng.permutation(n)
    pools, k = {}, 0
    for ch, members in {**WORM_STIM, **WORM_READ}.items():
        pools[ch] = order[k:k + len(members)]
        k += len(members)
    net = Network.from_edges(n, pre, post, count.astype(np.float32) * np.float32(GENERIC_MV_PER_SYNAPSE),
                             plastic=count > 0, plasticity=RULES[mode], seed=seed)
    return Brain("generic", net, pools, tuple(WORM_STIM), facts=dict(neurons=n, plastic=int(net.p_edge.size)))


# dish culture ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CultureSpec:
    neurons: int = 4000
    inhibitory_share: float = 0.2
    out_degree: int = 60           # connections each neuron makes
    reach: float = 1.0             # length constant of the fall-off with distance, in electrode pitches
    w_exc: float = 16.0            # mV on the synaptic variable
    w_inh: float = -50.0
    electrode_radius: float = 0.45  # pitches: who an electrode stimulates and who it hears
    extras: Extras = Extras(std_u=0.4, std_tau=1500.0, adapt_inc=1.0, adapt_tau=1500.0,
                            noise_hz=1.0, noise_mv=50.0)


def electrode_xy(channel: int) -> tuple[float, float]:
    return channel // GRID + 0.5, channel % GRID + 0.5


def culture(seed: int = 0, mode: str = "off", spec: CultureSpec = CultureSpec(), layout: str = "doom") -> Brain:
    """A simulated dissociated culture on the 8 x 8 array: neurons scattered on a flat sheet one array
    wide, 80% excitatory, wired at random with probability falling off with distance, with short-term
    depression, spike-frequency adaptation and background input, so it bursts on its own. Plastic: every
    excitatory-to-excitatory connection."""
    rng = np.random.default_rng(seed)
    n = spec.neurons
    xy = rng.random((n, 2)) * GRID
    inhibitory = rng.permutation(n) < round(n * spec.inhibitory_share)
    pre, post = [], []
    for i in range(n):
        d = np.hypot(*(xy - xy[i]).T)
        p = np.exp(-d / spec.reach)
        p[i] = 0.0
        post.append(rng.choice(n, size=spec.out_degree, replace=False, p=p / p.sum()))
        pre.append(np.full(spec.out_degree, i))
    pre, post = np.concatenate(pre), np.concatenate(post)
    weight = np.where(inhibitory[pre], spec.w_inh, spec.w_exc).astype(np.float32)
    pools = {}
    for ch in range(GRID * GRID):
        if ch in UNUSABLE or ch in CONTROL:
            continue
        ex, ey = electrode_xy(ch)
        pools[ch] = np.flatnonzero(np.hypot(xy[:, 0] - ex, xy[:, 1] - ey) < spec.electrode_radius)
    net = Network.from_edges(n, pre, post, weight, plastic=~inhibitory[pre] & ~inhibitory[post],
                             plasticity=RULES[mode], extras=spec.extras, seed=seed)
    return Brain("culture", net, pools, PONG_SENSORY if layout == "pong" else STIM_LEFT + STIM_RIGHT, rests=False,
                 facts=dict(neurons=n, connections=len(pre), plastic=int(net.p_edge.size), xy=xy,
                            inhibitory=inhibitory))


def toy(seed: int = 0, mode: str = "off") -> Brain:
    """Ten input neurons wired to two outputs on their own side, weakly to the other. For tests."""
    pools = {9: np.arange(0, 3), 10: np.arange(3, 5), 14: np.arange(5, 8), 13: np.arange(8, 10),
             49: np.array([10]), 54: np.array([11])}
    pre = np.concatenate([np.arange(10), np.arange(10)])
    post = np.concatenate([np.repeat([10, 11], 5), np.repeat([11, 10], 5)])
    weight = np.concatenate([np.full(10, 14.0), np.full(10, 6.0)]).astype(np.float32)
    net = Network.from_edges(12, pre, post, weight, plastic=np.ones(20, dtype=bool), plasticity=RULES[mode],
                             seed=seed)
    return Brain("toy", net, pools, (9, 10, 14, 13))


def build(brain: str, wiring: str = "real", seed: int = 0, mode: str = "off", layout: str = "doom") -> Brain:
    """`layout` "pong" gives the worm and the culture the Pong dive's channels; the fly's are the same in both."""
    b = _build(brain, wiring, seed, mode, layout)
    if RULES[mode].punish_spares_input:
        b.net.spare(np.concatenate([b.pools[c] for c in b.stim_channels]))
    return b


def _build(brain: str, wiring: str, seed: int, mode: str, layout: str) -> Brain:
    if layout not in ("doom", "pong"):
        raise ValueError(f"unknown layout {layout!r}")
    if brain == "fly":
        return fly(wiring, seed, mode)
    if brain == "worm":
        return worm(wiring, seed, mode, layout)
    if wiring != "real":
        raise ValueError(f"{brain} has no left and right to scramble")
    if brain == "culture":
        return culture(seed, mode, layout=layout)
    if layout != "doom":
        raise ValueError(f"{brain} has no Pong layout")
    return {"generic": generic, "toy": toy}[brain](seed, mode)
