"""Which Cortical Labs channels are the sensory sites and the paddle's "up" and "down" for each brain.

Registered in dives/2026-dishbrain-pong/README.md, section 4. `config` "swapped" exchanges up and down, as
the paper counterbalanced its motor regions: a brain with wiring of its own (fly, worm) may already turn
towards or away from what it senses, and the two configurations show which.
"""

from __future__ import annotations

from dataclasses import dataclass

from dives.spiking.brains import PONG_DOWN, PONG_SENSORY, PONG_UP

BASELINES = ("still", "noise", "tracker")        # no neurons at all
CONFIGS = ("straight", "swapped")

# Paddle units moved for each spike of difference between the up and down channels in a tic. Set from pilot
# sessions on seeds 9000 and up (README section 5), before any registered session.
GAIN = {"culture": 0.75, "worm": 25.0, "fly": 20.0, "cl_random": 6.0}

# Second pass (README, amendment A1): the share of a brain's motor spikes the paddle hears, set so that each
# motor region is heard at about the pilot replay's 0.09 spikes a tick in learning-off pilot sessions. Never
# above 1: a brain quieter than that is heard in full.
LISTEN = {"culture": 0.02}


def listen_of(brain: str) -> float:
    return LISTEN.get(brain, 1.0)


@dataclass(frozen=True)
class Layout:
    sites: tuple[tuple[int, ...], ...]     # the channels pulsed for each of the eight positions of the ball
    up: tuple[int, ...]
    down: tuple[int, ...]


_ARRAY = Layout(tuple((c,) for c in PONG_SENSORY), PONG_UP, PONG_DOWN)
# The fly has two eyes, not eight electrodes: the four positions on one side of the paddle's centre go to
# that eye's looming detectors (LPLC2 and LC4, the Doom run's input channels), and the steering neuron
# DNa02 on each side is the read-out, right for "up".
_FLY = Layout(((9, 10),) * 4 + ((14, 13),) * 4, (54,), (49,))
_LAYOUTS = {"culture": _ARRAY, "worm": _ARRAY, "cl_random": _ARRAY, "fly": _FLY}


def layout_of(brain: str, config: str = "straight") -> Layout:
    lay = _LAYOUTS[brain]
    if config == "swapped":
        return Layout(lay.sites, lay.down, lay.up)
    if config != "straight":
        raise ValueError(f"unknown config {config!r}")
    return lay
