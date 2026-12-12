"""The variants tried in each round of `dives.pong.explore`, with the hypothesis behind each. Exploration:
see that module's warning. What each round found is in dives/2026-dishbrain-pong/findings/exploration.md.

The place code gives the ball's position relative to the paddle's centre in eight steps of 75 units: sites
0 to 3 are the ball on the low-y side (the paddle must go "down"), 4 to 7 on the high-y side ("up").
The paddle is 250 tall, so with the ball at sites 3 or 4 it is already in the way.
"""

from __future__ import annotations

import numpy as np

from dives.spiking import brains

from .explore import Variant, expand

HEAD_UP, HEAD_DOWN = brains.WORM_PONG_UP, brains.WORM_PONG_DOWN
BODY_UP = tuple(f"DA{i}" for i in range(1, 10)) + tuple(f"DB{i}" for i in range(1, 8))        # drive the dorsal muscles
BODY_DOWN = tuple(f"VA{i}" for i in range(1, 13)) + tuple(f"VB{i}" for i in range(1, 12))     # and the ventral
QUIET = ("ASJ",)       # a sensory class with no path of one or two steps to any motor pool here: a site that says "stay"


def sided(down: tuple[str, ...], up: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    """Sites from the classes for each side: the three sites on a side all pulse that side's classes; the two
    middle sites, where the paddle is already in the ball's way, pulse a class that does nothing."""
    return (down, down, down, QUIET, QUIET, up, up, up)


def premotor(up: tuple[str, ...], down: tuple[str, ...], k: int = 3) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The `k` neurons with the most one-sided direct wiring onto each motor pool, by synapse count
    (excitatory minus inhibitory), leaving out the motor pools themselves: where an electrode beside a motor
    region would be put. Returns (for down, for up), strongest first."""
    from dives.spiking import wormdata
    w = wormdata.load()
    index = {name: i for i, name in enumerate(w.names)}
    U, D = ([index[c] for c in expand(p, w.names)] for p in (up, down))
    to_up, to_down = np.zeros(len(w.names)), np.zeros(len(w.names))
    for a, b, c in zip(w.pre, w.post, w.signed_count):
        if b in U:
            to_up[a] += c
        if b in D:
            to_down[a] += c
    bias = to_up - to_down
    bias[U + D] = 0.0
    order = np.argsort(bias)
    return tuple(w.names[i] for i in order[:k]), tuple(w.names[i] for i in order[::-1][:k])


SENSE_DOWN, SENSE_UP = ("IL1D", "OLQV", "CEPD"), ("IL1V", "CEPV", "OLQD")


def round1() -> list[Variant]:
    """Inputs and outputs for the worm, judged with learning off. Question: can any wiring of the game to the
    worm make its paddle go where the ball is, before learning is asked to do anything?

    Found while setting it up: a pulse makes its own neurons fire once however hard it kicks, and one class
    firing once rarely carries a motor neuron over its threshold, so "stronger" has to mean a burst."""
    pre_down, pre_up = premotor(HEAD_UP, HEAD_DOWN, k=6)
    body_down, body_up = premotor(BODY_UP, BODY_DOWN)
    return [
        Variant("registered", note="the second pass's worm: eight amphid classes in alphabetical order, head motor neurons"),
        Variant("registered_burst5", pulses=5,
                note="H: the input is only too weak. The registered sites, five kicks a pulse"),
        Variant("dv_sensors", sites=sided(SENSE_DOWN, SENSE_UP),
                note="H: the worm's own dorsal and ventral head sensors (IL1, OLQ, CEP), each on the side its direct synapses favour"),
        Variant("dv_sensors_burst3", sites=sided(SENSE_DOWN, SENSE_UP), pulses=3, note="dv_sensors, three kicks a pulse"),
        Variant("dv_crossed_burst3", sites=sided(SENSE_UP, SENSE_DOWN), pulses=3,
                note="control: the same classes on the wrong sides. Should play worse than a paddle moved by noise if the wiring is what plays"),
        Variant("premotor", sites=sided(pre_down, pre_up),
                note="H: stimulate the six neurons one synapse from each motor side, as an electrode beside a motor region would"),
        Variant("premotor_burst3", sites=sided(pre_down, pre_up), pulses=3, note="premotor, three kicks a pulse"),
        Variant("body_motor_burst3", sites=sided(SENSE_DOWN, SENSE_UP), up=BODY_UP, down=BODY_DOWN, pulses=3,
                note="H: body-wall motor neurons (16 dorsal, 23 ventral) are a better read-out; inputs as dv_sensors_burst3"),
        Variant("premotor_body", sites=sided(body_down, body_up), up=BODY_UP, down=BODY_DOWN,
                note="premotor inputs chosen for the body-wall pools: they turn out to be the command neurons, which drive both sides"),
    ]


def round2() -> list[Variant]:
    """Learning, on the wiring where round one left room for it. With single pulses on its dorsal and ventral
    head sensors the worm returned 62% of balls with learning off and 71% with it on (eight seeds). Questions:
    does that hold on new seeds; is it the game's feedback or only the timing rule strengthening whatever
    path is in use; and can any rule rescue a worm wired the wrong way round?

    If the timing rule only strengthens the path in use, the crossed worm should get worse with learning on,
    and silence should do about as well as the paper's feedback."""
    right, wrong = sided(SENSE_DOWN, SENSE_UP), sided(SENSE_UP, SENSE_DOWN)
    return [
        Variant("dv_sensors", sites=right, note="round one's finding, on new seeds"),
        Variant("dv_crossed", sites=wrong, note="H: learning strengthens the path in use whichever way it points; this should get worse"),
        Variant("dv_sensors_fast", sites=right, rule_changes=(("rate", 0.0003),), note="the timing rule three times as fast"),
        Variant("dv_sensors_slow", sites=right, rule_changes=(("rate", 0.00003),), note="and a third as fast: the effect should scale"),
    ]


def _column(col: int, rows) -> tuple[str, ...]:
    return tuple(str(col * 8 + r) for r in rows)


# The culture laid out by position: the ball's eight positions on the eight rows of column 3, and beside
# them in columns 4 and 5 the motor region each should drive (rows 0 to 3 down, rows 4 to 7 up). Wiring in
# the model culture falls off with distance, so each sensory electrode's neurons reach mostly the motor
# neurons beside it. The registered layout (the paper's) interleaves up and down rows and sits three columns away.
NEAR_SITES = tuple(_column(3, (r,)) for r in range(8))
NEAR_DOWN, NEAR_UP = _column(4, range(4)) + _column(5, range(4)), _column(4, range(4, 8)) + _column(5, range(4, 8))


def round3() -> list[Variant]:
    """The simulated culture. In the registered run it played like noise whatever was done to it, and its
    connections moved under 3%. Questions: does putting each sensory electrode beside the motor region it
    should drive give it any play at all; and with that in place, does faster learning do anything?"""
    near = dict(brain="culture", sites=NEAR_SITES, up=NEAR_UP, down=NEAR_DOWN)
    return [
        Variant("culture_registered", brain="culture", note="the second pass's culture, in this harness"),
        Variant("culture_near", **near, note="H: the ball never reaches the motor neurons; put each site beside its side's motor region"),
        Variant("culture_near_burst3", **near, pulses=3, note="culture_near, three kicks a pulse"),
        Variant("culture_near_fast", **near, rule_changes=(("rate", 0.001),), note="the timing rule ten times as fast"),
        Variant("culture_near_faster", **near, rule_changes=(("rate", 0.01),), note="a hundred times as fast"),
        Variant("culture_near_quiet", **near, noise_hz=0.1,
                note="H: the ball is drowned by the culture's own activity; a tenth of the background input. This changes the brain, not only its wiring"),
        Variant("culture_near_quiet_fast", **near, noise_hz=0.1, rule_changes=(("rate", 0.001),), note="quiet and learning ten times as fast"),
        Variant("culture_fast", brain="culture", rule_changes=(("rate", 0.001),), note="the registered layout, ten times as fast"),
    ]


def round4() -> list[Variant]:
    """What is the worm's learning made of? Round two: with its head sensors on single pulses the worm
    returned 60% of balls with learning off and 70% with it on, 88% with the rule three times as fast, and
    as much with the feedback swapped. But the learning-off twin there was played under full feedback only,
    and silence, which leaves the connections alone, did as well as learning: the feedback stimulation
    itself knocks the paddle about. So here every condition has its own learning-off twin, the feedback is
    taken apart (after a hit only, after a miss only), and the worm wired the wrong way round gets the fast
    rule: if learning is steered by the game it should mend; if it only strengthens what is there it should not."""
    right, wrong = sided(SENSE_DOWN, SENSE_UP), sided(SENSE_UP, SENSE_DOWN)
    fast, faster = (("rate", 0.0003),), (("rate", 0.001),)
    return [
        Variant("dv_fast", sites=right, rule_changes=fast, note="round two's best, each condition beside its own twin"),
        Variant("dv_crossed_fast", sites=wrong, rule_changes=fast, note="wired the wrong way round: does fast learning mend it or not?"),
        Variant("dv_faster", sites=right, rule_changes=faster, note="ten times the registered rate: does it keep climbing or break?"),
    ]


def round5() -> list[Variant]:
    """Does the stimulation have to follow the game at all? Round four: the worm's learning needs the
    feedback stimulation (under silence nothing changes), works with either kind after either outcome, and
    does not mend a worm wired the wrong way round. If that is right, the same bursts and random pulses
    given on a clock of their own ("yoked"), with the game answering nothing, should teach as well."""
    right = sided(SENSE_DOWN, SENSE_UP)
    return [
        Variant("dv_fast", sites=right, rule_changes=(("rate", 0.0003),)),
        Variant("dv_faster", sites=right, rule_changes=(("rate", 0.001),)),
    ]


def round6() -> list[Variant]:
    """Round five's yoked worm still got one cue about its misses: the ball's own pulses stop for eight
    seconds after each (a reader's point, taken). Here the game has no reset after a miss (the paper's
    no-feedback game), with and without the yoked stimulation: the pause is gone. (Not every cue: a miss still restarts the
    rhythm of the ball's pulses.)"""
    return [Variant("dv_fast", sites=sided(SENSE_DOWN, SENSE_UP), rule_changes=(("rate", 0.0003),))]


def confirm() -> list[Variant]:
    """The confirming run (README amendment A2): the weak-reflex worm and the worm wired the wrong way
    round, both with the timing rule three times as fast, exactly as rounds four and five played them."""
    fast = (("rate", 0.0003),)
    return [Variant("dv_fast", sites=sided(SENSE_DOWN, SENSE_UP), rule_changes=fast),
            Variant("dv_crossed_fast", sites=sided(SENSE_UP, SENSE_DOWN), rule_changes=fast)]


ROUNDS = {"1": round1, "2": round2, "3": round3, "4": round4, "5": round5, "6": round6, "confirm": confirm}
