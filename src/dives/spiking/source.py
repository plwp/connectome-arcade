"""A learning brain as a culture: a cl-sdk simulator data source that answers stimulation and changes.

Register it with `cl.sim.set_simulator_data_source("dives.spiking.source:factory", config=...)`. A pulse
on a mapped channel is one input event on every neuron in that channel's pool; a spike of a pool neuron
is a spike on its channel, exactly as `dives.fly_doom.flysource` does it. Pulse amplitude and width are
ignored, and the voltage frames are zeros.

Three channels are controls that exist only in this simulator. A pulse on one never reaches a neuron:

    1  reward       turns eligibility into strengthening (reward-modulated plasticity only)
    2  punishment   turns eligibility into weakening
    3  save         writes the plastic weights to `save`.npy, and the count of pulses received on each
                    channel to `save`.json

A real CL1 has no such channels: there, reward can only be more stimulation, which is what the DishBrain
protocol is (`dives.spiking.protocols`).

Config: brain ("fly", "worm", "generic", "culture", "toy"), wiring ("real", "lateral"), seed,
mode (a key of `brains.RULES`: "off", "stdp", "rstdp", and the same with "_exact" scaling), load (path of
saved plastic weights or ""), save (path or ""), layout ("doom" or "pong": which channels are the brain's
inputs and read-outs, `brains.build`).
"""

from __future__ import annotations

import json
import os

import numpy as np
from cl.sim import DataSourceBatch, DataSourceSpike, DataSourceStim, SimulatorDataSource, SimulatorDataSourceMetadata

from . import brains

FRAMES_PER_STEP = 5            # 0.2 ms at 25 kHz
NORMALISE_EVERY = 5000         # steps: synaptic scaling once a second in "stdp" mode
METADATA = dict(channel_count=64, duration_frames=None, seekable=False, supports_accelerated=True)


class BrainSource(SimulatorDataSource):
    def __init__(self, brain: str = "toy", wiring: str = "real", seed: int = 0, mode: str = "off",
                 load: str = "", save: str = "", layout: str = "doom"):
        self._cfg = dict(brain=brain, wiring=wiring, seed=seed, mode=mode)
        if layout != "doom":             # left out of the Doom runs' config so their logs read as they did
            self._cfg["layout"] = layout
        self._load, self._save = load, save
        self._brain: brains.Brain | None = None

    @property
    def metadata(self) -> SimulatorDataSourceMetadata:
        return SimulatorDataSourceMetadata(**METADATA)

    def open(self) -> None:
        # The SDK gives a source 15 s to open, so the network is built at the first read instead.
        self._pending: list[tuple[int, int]] = []
        self._step = 0
        self._resting = True
        self._received: dict[int, int] = {}
        # replay logging only: every spike of every neuron as (25 kHz timestamp, neuron index) int64 pairs,
        # the format `dives.fly_doom.flysource` writes
        log = os.environ.get("FLY_SPIKE_LOG")
        self._log = open(log, "ab") if log else None

    def _build(self) -> None:
        b = self._brain = brains.build(**self._cfg)
        if self._load:
            b.net.set_plastic_weights(np.load(self._load))
        self._channel_of = np.full(b.net.n, -1, dtype=np.int16)
        for channel, pool in b.pools.items():
            self._channel_of[pool] = channel
        for channel in b.stim_channels:
            b.net.no_refractory(b.pools[channel])
        self._resting = b.rests

    def close(self) -> None:
        self._brain = None

    def on_stim(self, stim: DataSourceStim) -> None:
        self._pending.append((stim.timestamp, stim.channel))
        self._received[stim.channel] = self._received.get(stim.channel, 0) + 1

    def _deliver(self, channel: int) -> None:
        net = self._brain.net
        if channel in (brains.REWARD, brains.PUNISH):
            # Reward moves weight between a neuron's inputs; synaptic scaling then restores each neuron's
            # total, so punishment cannot silence a network nor reward saturate it.
            net.reward(1.0 if channel == brains.REWARD else -1.0)
            net.normalise()
        elif channel == brains.SAVE:
            if self._save:
                tmp = f"{self._save}.{os.getpid()}.tmp.npy"
                np.save(tmp, net.plastic_weights())
                with open(f"{self._save}.json", "w") as fh:      # what arrived, for the sender to check
                    json.dump({str(k): v for k, v in self._received.items()}, fh)
                os.replace(tmp, f"{self._save}.npy")
        elif channel in self._brain.pools:
            net.kick(self._brain.pools[channel])
            self._resting = False

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        if self._brain is None:
            self._build()
        b, net = self._brain, self._brain.net
        end = from_timestamp + frame_count
        last = end // FRAMES_PER_STEP            # steps [self._step, last) fit in this batch
        spikes: list[DataSourceSpike] = []
        while self._step < last:
            step_end = (self._step + 1) * FRAMES_PER_STEP
            upto = last
            if self._pending:
                due = [p for p in self._pending if p[0] < step_end]
                if due:
                    self._pending = [p for p in self._pending if p[0] >= step_end]
                    for _, channel in due:
                        self._deliver(channel)
                if self._pending:                # stop this stretch where the next pulse lands
                    upto = min(last, max(self._step + 1, min(p[0] for p in self._pending) // FRAMES_PER_STEP))
            want = upto - self._step
            if self._resting:
                net.skip(want)
                self._step += want
                continue
            done, who, when = net.run(want, check_every=50 if b.rests else 0)
            if who.size:
                if self._log is not None:
                    self._log.write(np.column_stack([when * FRAMES_PER_STEP, who]).astype(np.int64).tobytes())
                channels = self._channel_of[who]
                for ch, s in zip(channels.tolist(), when.tolist()):
                    if ch >= 0:
                        ts = min(max(s * FRAMES_PER_STEP, from_timestamp), end - 1)
                        spikes.append(DataSourceSpike(timestamp=ts, channel=ch))
            if b.rests and done and not (when.size and when[-1] == self._step + done - 1) \
                    and (self._step + done - 1) % 50 == 0:
                self._resting = net.at_rest()
            if net.plasticity.mode == "stdp" and (self._step + done) // NORMALISE_EVERY > self._step // NORMALISE_EVERY:
                net.normalise()
            self._step += done
        if self._log is not None:
            self._log.flush()
        push_log = os.environ.get("FLY_PUSH_LOG")   # diagnostic for amendment 7, item 6; changes nothing played
        if push_log and net.max_old_list_pushes > getattr(self, "_pushes_logged", -1):
            self._pushes_logged = net.max_old_list_pushes   # a session's simulator is killed, so log as it grows
            with open(push_log, "a") as fh:
                fh.write(json.dumps(dict(config=self._cfg, load=self._load, n=net.n,
                                         max_old_list_pushes=self._pushes_logged)) + "\n")
        return DataSourceBatch(frames=np.zeros((frame_count, 64), dtype=np.int16), spikes=spikes)


def factory(**config) -> SimulatorDataSource:
    return BrainSource(**config)
