"""The fly model as a culture: a cl-sdk simulator data source that answers stimulation.

cl-sdk 1.0.0 lets a program register its own source of simulated activity
(`cl.sim.set_simulator_data_source`), and passes every committed stimulation pulse to the source's
`on_stim`. This source holds the leaky integrate-and-fire network. A pulse on a mapped channel is one
input event on each neuron of that channel's pool; a spike of a pool neuron is reported as a spike on
its channel. A game written against `cl.open()` therefore cannot tell this from a dish, except that
the built-in sources never answer stimulation and this one does.

The voltage frames are zeros: the model has no extracellular potential, and spikes are reported
directly rather than detected from a trace. Pulse amplitude and width are ignored.
"""

from __future__ import annotations

import os

import numpy as np
from cl.sim import DataSourceBatch, DataSourceSpike, DataSourceStim, SimulatorDataSource, SimulatorDataSourceMetadata

from . import lif
from .channels import CHANNEL_MAP, EXPLORE_MAP

FRAMES_PER_STEP = 5   # 0.2 ms at 25 kHz
MAPPED = frozenset(c.channel for c in CHANNEL_MAP)   # the exploration channels are read, never stimulated
METADATA = dict(channel_count=64, duration_frames=None, seekable=False, supports_accelerated=True)


def toy_network() -> tuple[lif.Network, dict[int, np.ndarray]]:
    """Two input pools of five neurons, each driving one output neuron on its own side. For tests."""
    stim = [c for c in CHANNEL_MAP if c.role == "stim"]
    read = [c for c in CHANNEL_MAP if c.role == "read"]
    pools: dict[int, np.ndarray] = {}
    pre, post, n = [], [], 0
    for c in stim:
        pools[c.channel] = np.arange(n, n + 5)
        n += 5
    for c in read:
        pools[c.channel] = np.array([n])
        if "dna02" in c.name:
            for s in stim:
                if s.side == c.side:
                    pre += pools[s.channel].tolist()
                    post += [n] * 5
        n += 1
    net = lif.Network(n, np.array(pre), np.array(post), np.full(len(pre), 30))
    return net, pools


def real_network(kind: str, seed: int) -> tuple[lif.Network, dict[int, np.ndarray]]:
    """The whole-brain network and the channel pools, from a prebuilt cache so a busy machine loads it fast."""
    from . import connectome as C

    cache = C.archive() / "derived" / f"network_{kind}_{0 if kind == 'fly' else seed}.npz"
    if not cache.exists():
        con = C.load_connectome()
        ann = C.load_annotations()
        pools = {c.channel: C.pool(con, ann, c.cell_types, c.side) for c in CHANNEL_MAP}
        if kind == "shuffled":
            con = C.shuffled(con, seed)
        elif kind == "lateral":
            con = C.lateral_shuffled(con, ann, seed)
        post, weight, indptr = lif.sort_edges(con.n, con.pre, con.post, con.weight)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, n=con.n, post=post, weight=weight, indptr=indptr,
                 **{f"pool_{ch}": idx for ch, idx in pools.items()})
        tmp.replace(cache)
    z = np.load(cache)
    net = lif.Network(int(z["n"]), z["indptr"], z["post"], z["weight"], presorted=True)
    return net, {c.channel: z[f"pool_{c.channel}"] for c in CHANNEL_MAP}


def explore_pools() -> dict[int, np.ndarray]:
    """The exploration channels' pools (channels.EXPLORE_MAP), worked out afresh: they are not in the cache
    the registered arms load, and that cache is left as it is."""
    from . import connectome as C

    con, ann = C.load_connectome(), C.load_annotations()
    return {c.channel: C.pool(con, ann, c.cell_types, c.side) for c in EXPLORE_MAP}


class FlySource(SimulatorDataSource):
    def __init__(self, connectome: str = "fly", seed: int = 0, explore: bool = False):
        self._kind, self._seed, self._explore = connectome, seed, explore
        self._net: lif.Network | None = None

    @property
    def metadata(self) -> SimulatorDataSourceMetadata:
        return SimulatorDataSourceMetadata(**METADATA)

    def open(self) -> None:
        # The SDK gives a source 15 s to open, so the network is built at the first read instead.
        self._pending: list[tuple[int, int]] = []
        self._step = 0
        self._resting = True
        # replay logging only: every spike of every neuron as (25 kHz timestamp, neuron index) int64 pairs
        log = os.environ.get("FLY_SPIKE_LOG")
        self._log = open(log, "ab") if log else None

    def _build(self) -> None:
        net, pools = toy_network() if self._kind == "toy" else real_network(self._kind, self._seed)
        self._net, self._pools = net, pools
        self._channel_of = np.full(net.n, -1, dtype=np.int16)
        for c in CHANNEL_MAP:
            self._channel_of[pools[c.channel]] = c.channel
            if c.role == "stim":
                net.no_refractory(pools[c.channel])
        if self._explore:                                   # extra pools that are only read; a neuron is in one pool
            for channel, cells in explore_pools().items():
                if (self._channel_of[cells] >= 0).any():
                    raise ValueError(f"channel {channel}: a neuron of its pool is already in another")
                pools[channel] = cells
                self._channel_of[cells] = channel

    def close(self) -> None:
        self._net = None

    def on_stim(self, stim: DataSourceStim) -> None:
        if stim.channel in MAPPED:
            self._pending.append((stim.timestamp, stim.channel))

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        if self._net is None:
            self._build()
        net = self._net
        end = from_timestamp + frame_count
        spikes: list[DataSourceSpike] = []
        while (self._step + 1) * FRAMES_PER_STEP <= end:
            step_end = (self._step + 1) * FRAMES_PER_STEP
            due = [p for p in self._pending if p[0] < step_end]
            if due:
                self._pending = [p for p in self._pending if p[0] >= step_end]
                for _, channel in due:
                    net.kick(self._pools[channel])
                self._resting = False
            if self._resting:
                net.skip()
            else:
                fired = net.step()
                if fired.size:
                    if self._log is not None:
                        rec = np.empty((fired.size, 2), dtype=np.int64)
                        rec[:, 0] = self._step * FRAMES_PER_STEP
                        rec[:, 1] = fired
                        self._log.write(rec.tobytes())
                    ts = min(max(self._step * FRAMES_PER_STEP, from_timestamp), end - 1)
                    for ch in self._channel_of[fired]:
                        if ch >= 0:
                            spikes.append(DataSourceSpike(timestamp=ts, channel=int(ch)))
                elif self._step % 50 == 0:
                    self._resting = net.at_rest()
            self._step += 1
        if self._log is not None:
            self._log.flush()
        return DataSourceBatch(frames=np.zeros((frame_count, 64), dtype=np.int16), spikes=spikes)


def factory(connectome: str = "fly", seed: int = 0, explore: bool = False) -> SimulatorDataSource:
    return FlySource(connectome=connectome, seed=seed, explore=explore)
