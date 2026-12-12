"""The two ways a game answers a brain back, written against the Cortical Labs API only.

A protocol is told of two kinds of event, a good outcome and a bad one, and replies with how many game
tics the game should hold still while feedback is delivered. `during(...)` is called once on each held
tic. Both protocols use `neurons.stim` and nothing else, so the game stays an ordinary `cl` program.

`Reward`: reward-modulated plasticity. One pulse on the simulator's reward channel after a good outcome,
`PUNISH_PULSES` on its punishment channel after a bad one (`dives.spiking.source`). No hold. A real CL1 has no such
channels.

`DishBrain`: Kagan et al. 2022, Neuron 110, 3952 (STAR Methods; quotes in the dive's sources.yaml).
No reward signal; the only feedback is stimulation of the sensory electrodes.
  - good outcome, "Predictable stimulus": "delivered at 75mV at 100Hz over 100ms ... across all 8
    stimulation electrodes simultaneously". Here: 10 pulses at 100 Hz on every sensory channel at once.
  - bad outcome, "Unpredictable stimulus": "150 mV voltage and 5 Hz. This stimulation occurred at random
    sites at a random timescale over the 8 predefined input electrodes, for a period of four seconds,
    followed by a configurable rest period of four seconds where stimulation is paused". Here: for four
    seconds each sensory channel independently gets a single pulse with probability 5 Hz x one tic, then
    one second of nothing (the paper's rest is four seconds and "configurable"; shortened to save time).
Departures, because the Cortical Labs API takes current and this game is not Pong: pulses are the game's
own (1 uA; the paper's two voltages are not reproduced and the simulated brains ignore amplitude); the
paper does not give the random process, so independent Poisson pulses are our reading; the game is held
during both kinds of feedback, where in Pong the predictable stimulus "replaced other sensory information
for the 100ms period" while play went on and the unpredictable one fell between rallies.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .brains import PUNISH, REWARD

PREDICTABLE_HZ, PREDICTABLE_MS = 100, 100
UNPREDICTABLE_HZ, UNPREDICTABLE_S, REST_S = 5.0, 4.0, 1.0   # the paper's rest is four seconds, "configurable"
PUNISH_PULSES = 4     # punishment pulses per bad outcome, against one reward pulse per good one


class Stimulator:
    """`neurons.stim` with the game's one pulse shape, counting every pulse sent per channel so a run can
    check that the source received them all."""

    def __init__(self, cl, neurons):
        self._cl, self._neurons = cl, neurons
        self._design = cl.StimDesign(160, -1.0, 160, 1.0)   # biphasic, 160 us a phase, 1 uA
        self._sets: dict[tuple[int, ...], object] = {}
        self.sent: Counter[int] = Counter()

    def send(self, channels: tuple[int, ...], pulses: int = 1, hz: float = 0.0) -> None:
        cs = self._sets.get(channels) or self._sets.setdefault(channels, self._cl.ChannelSet(*channels))
        if pulses == 1:
            self._neurons.stim(cs, self._design)
        else:
            self._neurons.stim(cs, self._design, self._cl.BurstDesign(pulses, hz))
        for ch in channels:
            self.sent[ch] += pulses


class Reward:
    name = "reward"

    def __init__(self, stim: Stimulator, sensory: tuple[int, ...], tics_per_second: float, seed: int = 0):
        self._stim = stim

    def good(self) -> int:
        self._stim.send((REWARD,))
        return 0

    def bad(self) -> int:
        self._stim.send((PUNISH,), PUNISH_PULSES, 100)
        return 0

    def during(self, remaining: int) -> None:
        pass


class DishBrain:
    name = "dishbrain"

    def __init__(self, stim: Stimulator, sensory: tuple[int, ...], tics_per_second: float, seed: int = 0):
        self._stim, self._sensory = stim, tuple(sensory)
        self._rng = np.random.default_rng(seed)
        self._p = UNPREDICTABLE_HZ / tics_per_second
        self._good_tics = int(np.ceil(PREDICTABLE_MS / 1000 * tics_per_second))
        self._noise_tics = round(UNPREDICTABLE_S * tics_per_second)
        self._rest_tics = round(REST_S * tics_per_second)

    def good(self) -> int:
        self._stim.send(self._sensory, round(PREDICTABLE_HZ * PREDICTABLE_MS / 1000), PREDICTABLE_HZ)
        return self._good_tics

    def bad(self) -> int:
        return self._noise_tics + self._rest_tics

    def during(self, remaining: int) -> None:
        if remaining > self._rest_tics:                      # still inside the four seconds of noise
            for channel in self._sensory:
                if self._rng.random() < self._p:
                    self._stim.send((channel,))


PROTOCOLS = {"reward": Reward, "dishbrain": DishBrain}
