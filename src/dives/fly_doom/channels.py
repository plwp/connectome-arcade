"""The channel map: which Cortical Labs MEA channel stands for which pool of fly neurons.

The CL1's array is 8 x 8, channels 0 to 63. In cl-sdk 1.0.0, channels 0, 7, 56 and 63 cannot be
stimulated and channel 4 is the reference (src/cl/neurons.py, src/cl/analysis/_metrics/_mea_layout.py),
which leaves 59. On a real culture a channel is one electrode among whatever neurons grew near it. In
the stand-in a channel is a named pool of FlyWire neurons: a stimulation pulse on the channel is one
input event on every neuron in the pool, and a spike of any neuron in the pool is a spike on the channel.

The map is fixed in the pre-registration. Pools are (cell type, side) pairs resolved against the FlyWire
annotation table, so no neuron is hand-picked.
"""

from __future__ import annotations

from dataclasses import dataclass

UNUSABLE = frozenset({0, 4, 7, 56, 63})


@dataclass(frozen=True)
class Channel:
    channel: int
    role: str            # "stim" or "read"
    name: str            # e.g. "loom_left"
    cell_types: tuple[str, ...]
    side: str            # "left" or "right"


# Input: looming energy in the left half of the view goes to the left eye's looming detectors.
# Output: steering descending neurons, by the side of the brain they sit on.
CHANNEL_MAP: tuple[Channel, ...] = (
    Channel(9, "stim", "loom_left_lplc2", ("LPLC2",), "left"),
    Channel(10, "stim", "loom_left_lc4", ("LC4",), "left"),
    Channel(14, "stim", "loom_right_lplc2", ("LPLC2",), "right"),
    Channel(13, "stim", "loom_right_lc4", ("LC4",), "right"),
    Channel(49, "read", "steer_left_dna02", ("DNa02",), "left"),
    Channel(54, "read", "steer_right_dna02", ("DNa02",), "right"),
    Channel(50, "read", "steer_left_dna01", ("DNa01",), "left"),
    Channel(53, "read", "steer_right_dna01", ("DNa01",), "right"),
    Channel(51, "read", "steer_left_dnb05", ("DNb05",), "left"),
    Channel(52, "read", "steer_right_dnb05", ("DNb05",), "right"),
    Channel(57, "read", "steer_left_dng13", ("DNg13",), "left"),
    Channel(62, "read", "steer_right_dng13", ("DNg13",), "right"),
    Channel(41, "read", "giant_fibre_left", ("DNp01",), "left"),
    Channel(46, "read", "giant_fibre_right", ("DNp01",), "right"),
)

# Exploration, 10 December 2026, not part of any registered run: a read-out wired to the reflex the wiring has.
# In the probe (findings/data/probe.json) these descending types answer the looming detectors of their own
# side and stay silent for the other side's: 47 to 115 spikes each in half a second, against DNa02's 8 to 29
# on the opposite side. Several are known targets of LC4 and LPLC2 on the escape pathways.
ESCAPE_TYPES = ("DNp02", "DNp03", "DNp04", "DNp05", "DNp11")
EXPLORE_MAP: tuple[Channel, ...] = (
    Channel(17, "read", "escape_left", ESCAPE_TYPES, "left"),
    Channel(22, "read", "escape_right", ESCAPE_TYPES, "right"),
)

for _c in CHANNEL_MAP + EXPLORE_MAP:
    assert _c.channel not in UNUSABLE and 0 <= _c.channel < 64, _c
assert len({c.channel for c in CHANNEL_MAP + EXPLORE_MAP}) == len(CHANNEL_MAP + EXPLORE_MAP)


def by_name(name: str) -> Channel:
    return next(c for c in CHANNEL_MAP if c.name == name)


STIM_LEFT = tuple(c.channel for c in CHANNEL_MAP if c.role == "stim" and c.side == "left")
STIM_RIGHT = tuple(c.channel for c in CHANNEL_MAP if c.role == "stim" and c.side == "right")

# Decoders: which read channels vote for a step to the left and to the right.
DECODERS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    # primary: DNa02 alone (Rayshubskiy et al. 2025: turning velocity follows its right-left difference)
    "dna02": ((49,), (54,)),
    # secondary: the four types Yang et al. 2024 found correlated with ipsiversive steering
    "steer4": ((49, 50, 51, 57), (54, 53, 52, 62)),
}

# Exploration only (EXPLORE_MAP). Looming on a side fires that side's escape pool, and the step is away from
# it: the left pool votes for a step right. "escape_swapped" is the same pools read the wrong way round.
EXPLORE_DECODERS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "escape": ((22,), (17,)),
    "escape_swapped": ((17,), (22,)),
}
