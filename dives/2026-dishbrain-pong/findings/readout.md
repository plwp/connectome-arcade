# DishBrain Pong in software: read-out

Run 9 December 2026. Design, sources, what the paper did and the decision rules are in the dive's
[README](../README.md), which was committed and pushed (commit `ee8591e`) before any registered session was
played. Figures here come from `findings/data/summary.json`, written by `dives.pong.analyse` from the
468 sessions in `findings/data/sessions.jsonl`. Numbers in square brackets are the README's source
list.

**Corrected later on 9 December, after scoring and after the adversarial read.** Pat looked at the
still paddle's drift and said it was a bad sign for the design. He was right. Checked against Cortical
Labs' own records, this pass's paddle did not move like theirs: it stayed near one spot, where theirs
sweeps the court. A paddle parked on one spot drifts upward in their game as well as ours; the fault here
is that every player in this pass was close to parked
(["The game was not theirs"](#the-game-was-not-theirs) below). The figures in this read-out stand as
what the registered sessions gave. What they were first said to mean about the paper's measure does not
stand, and is struck out below. A second pass with the paddle put right is registered in the README
(amendment A1) and will get its own read-out.

**Everything here is a simulation. No living neurons, no CL1, no Cortical Labs account, no spend, and
Cortical Labs was not contacted.**

## The short answer

**No. Neither the simulated culture nor the worm's wiring learned Pong under the paper's protocol, by the
rules set before the sessions were played. The fly's sessions were stopped unfinished (below).**

**And the game they played was not quite the paper's.** In this build **a paddle that never moves** saw
its rally length go from 0.69 to 1.30, a rise of +0.61 (+0.31 to +0.97), bigger than the rise the paper
reports for human cells (0.67 to 1.13). That was first written up here as a caution about the paper's
measure. That was wrong. A parked paddle is not a player the paper had: Cortical Labs' paddle carries
its speed and sweeps the court, which breaks up the long rallies a parked paddle collects, and the
paper's control with no cells did not rise. The fault is in this build, where the paddle moved a little
each tick and stayed near where it was, so that even a paddle moved by noise rose by +0.32. So a rise within a session cannot be read as learning in this pass, and the
tests that count compare a brain with itself: the same sessions with learning switched off, and the same
game with and without the feedback.

On those tests:

- **The culture came closest and did not pass.** Its rise beat its learning-off twin on the share of
  balls returned (+0.056 (+0.011 to +0.106)) but not clearly on rally length
  (+0.24 (-0.01 to +0.48)), and all three were needed. The gap comes from the learning culture playing
  worse in the first five minutes (43% returned against 49%), not better later
  (49% against 49%). And it did the same with or without the feedback
  (+0.10 (-0.14 to +0.33)).
- **The worm showed nothing**, and barely plays: without the feedback stimulation its paddle hardly moves.

This says how one textbook learning rule behaves in two model networks in a game whose paddle was wrong.
It says nothing about what living neurons did in the dish, and nothing against the paper's measure.

## What was run

In 2022 Cortical Labs reported that neurons grown on an electrode array played Pong better in the last
fifteen minutes of a twenty-minute session than in the first five, when the game answered a hit with a
regular burst of stimulation and a miss with four seconds of random stimulation [1]. Here the same game
and protocol were written against the `cl` programming interface Cortical Labs publishes for its CL1 [2],
and three model networks were put behind that interface in place of a dish:

- a **simulated culture**: 4,000 model neurons scattered over an 8 by 8 electrode array, a new one for
  each session;
- the **worm's wiring** (*C. elegans*, 299 neurons) run as spiking neurons;
- the **fly's wiring** (FlyWire, 138,639 neurons), which is slow and still running (below).

Each played twenty-minute sessions under the paper's four conditions and three of ours, with their
connections changing by a textbook spike-timing rule. The same sessions were also played with the
connections fixed ("learning off"), and by four players with no brain at all: a paddle that never moves,
a paddle moved by noise, a paddle that follows the ball, and Cortical Labs' own random-spike source.

## The yardstick moves on its own, in this build

![Rally length early and late](charts/rally_length.png)

The paper scores a session by the average number of hits in a rally during minutes 0 to 5 against
minutes 6 to 20. Four players with no brain were run through the same sessions as the brains:

| Paddle never moves | Sessions | Rally length, minutes 0 to 5 | Minutes 6 to 20 | Change (95% interval) | Balls returned, minutes 0 to 5 | Minutes 6 to 20 |
|---|---:|---:|---:|---|---:|---:|
| Full feedback | 20 | 0.69 | 1.30 | +0.61 (+0.31 to +0.97) | 44% | 54% |
| Silent after a miss | 20 | 0.69 | 1.30 | +0.61 (+0.31 to +0.97) | 44% | 54% |
| No feedback | 20 | 0.68 | 0.71 | +0.02 (-0.01 to +0.06) | 40% | 42% |

| Paddle moved by noise | Sessions | Rally length, minutes 0 to 5 | Minutes 6 to 20 | Change (95% interval) | Balls returned, minutes 0 to 5 | Minutes 6 to 20 |
|---|---:|---:|---:|---|---:|---:|
| Full feedback | 20 | 0.67 | 0.99 | +0.32 (+0.13 to +0.55) | 41% | 48% |
| Silent after a miss | 20 | 0.67 | 0.99 | +0.32 (+0.13 to +0.55) | 41% | 48% |
| No feedback | 20 | 0.67 | 0.70 | +0.03 (-0.02 to +0.09) | 41% | 41% |

A paddle that never moves "improves" by +0.61 (+0.31 to +0.97) hits a rally, and returns 44% of balls
early and 54% late. A paddle moved by noise improves by +0.32 (+0.13 to +0.55). Neither
improves when there is no feedback, so two of the paper's three comparisons between conditions (feedback
against no feedback) "pass" for a paddle that cannot learn: +0.59 (+0.28 to +0.95) for the still one.

Two things cause it, both found in the pilots and written into the registration before any scored
session. A rally is counted in the window where it ends, so the short first window gets few of the long
ones. And in this game a flat serve comes straight back to a paddle that is 250 units tall on a 600-unit
wall, sometimes without end, so more of the later minutes sit inside long rallies whoever is playing.
With no feedback the ball is not re-served after a miss and those rallies do not build up.

The size is uncertain: the registered 20 sessions gave 0.61; 200 pilot sessions on other seeds
gave +0.29 (+0.16 to +0.42). Either way it is of the size the paper reports for cells (+0.46
human, +0.24 mouse).

**What this says about the paper: nothing.** The paper's own control with no cells did not rise (0.90
to 0.87). The first version of this read-out took the difference to be something the published sources
did not give, and said the early-against-late measure "needs a cannot-learn player run through the
identical game before a rise means anything". The paper had one, its no-cells control, and it was flat.
The difference is in this build, and the next section finds it.

## The game was not theirs

Cortical Labs publish no game code. They do publish two records of the game being played, both already
in this dive's archive: the paper's deposited rally data, one row a rally, 34,046 rallies [3]; and the
ball and paddle at every tick of one twenty-minute pilot session, in the replay file of their visualiser
[4]. `dives.pong.fidelity` sets this pass beside both (`findings/data/fidelity.json`).

| | Rallies | No hits | Five hits or more | Ten or more | Longest |
|---|---:|---:|---:|---:|---:|
| Paper: cells | 21,551 | 55.4% | 1.7% | 0.32% | 26 |
| Paper: no cells | 4,516 | 56.0% | 1.6% | 0.07% | 12 |
| Paper: its own software control | 7,979 | 56.3% | 1.4% | 0.06% | 17 |
| This pass: paddle never moves | 1,237 | 57.6% | 3.7% | 0.97% | 72 |
| This pass: paddle moved by noise | 1,338 | 57.4% | 2.6% | 0.75% | 33 |
| This pass: culture, full feedback | 1,306 | 56.4% | 4.1% | 0.69% | 49 |
| This pass: worm, full feedback | 780 | 54.9% | 3.2% | 1.28% | 24 |
| This pass: Cortical Labs' random-spike source | 1,386 | 57.9% | 1.9% | 0.51% | 21 |

The share of serves missed outright is the same, so the court, the paddle's size and the serve are right.
The long rallies are not: against the paper's no-cells control this pass has 1.2 times (the random-spike
source) to 2.6 times (the culture) the share of rallies of five hits or more, and 7 to 18 times the share
of ten or more. A few very long rallies in a session are what make its
average swing, and they are what made the still paddle "improve".

The replay shows why. Rule by rule the game matches (the ball's speed, the serve, the angle kept at the
paddle, the paddle put back to the centre after a miss), with two small exceptions: the paddle's face
stands ten units off its wall, the pause after a miss is a tick longer than this pass had it, and the
ball turns at a side wall from up to two units past it where this pass mirrored it. The
paddle's movement does not match:

| | Size of a step (sd, units a tick) | Moved after three seconds (median, units) | Share of one tick's step still there the next |
|---|---:|---:|---:|
| Cortical Labs' pilot session | 4.15 | 100 | 0.45 |
| This pass: culture | 4.96 | 24 | 0.12 |
| This pass: paddle moved by noise | 1.98 | 17 | 0.00 |
| This pass: Cortical Labs' random-spike source | 3.62 | 29 | 0.00 |
| This pass: worm | 3.49 | 0 | -0.28 |

Their paddle has momentum. In 84% of ticks while the ball is in play its step is exactly nine tenths of
the step before; on the rest something has kicked it. Tick for tick the steps are about as big as ours,
but theirs add up: in the three seconds a ball takes to cross the court their paddle has gone 100 units,
ours 17 to 29. A paddle that sweeps like that leaves the spot where a flat ball keeps coming back. Ours,
moved afresh each tick by `gain x (up spikes - down spikes)` (the README's section 3 says the paper's
formula "is not given", and this was our guess), jitters about one place, and a paddle near one place is
close to a paddle that never moves.

The replay's other columns give the rule exactly. Each motor region keeps a running rate of its own
spikes (0.999 of itself plus a thousandth of this tick's count); each spike kicks the paddle's speed by
0.2 over that rate; and the speed keeps nine tenths of itself each tick. Worked back from the replay, the
rule gives every recorded kick, and the corrected game, set to the record at each serve and given the
recorded kicks, plays the 70 of the replay's 71 rallies that follow a pause to the same hits and the same
final tick. With that
paddle and a noise player, 200 unscored sessions of this build gave 56.1% of rallies with no hits, 1.62%
with five or more, 0.06% with ten or more, the longest 13, and a change from early to late of +0.03
(-0.02 to +0.07): the paper's no-cells control. That is the second pass's game (README, amendment A1).

**The paddle that never moves still rises in the corrected game**, since no rule for moving the paddle
touches a paddle that gets no spikes: the same 20 seeds give +0.65 (+0.34 to +1.02) there against +0.61
here, and 200 other seeds +0.30 (+0.17 to +0.45). So the drift of a parked paddle is real arithmetic in
their game too. What was wrong here is narrower: players that do move (noise, the culture, the random
source) were close enough to parked to share it. In the corrected game the noise player does not, and
neither did the paper's dish without cells.

What this does to the results below: each test that counts compares a brain with itself in the same
game, so the verdicts stand as verdicts about this game. But this game let a paddle do well by staying
put, and that is not the game the dish played. The second pass asks the question again in the right one.

The paddle that follows the ball never missed, so it has no rally length to score. Cortical Labs' own
random-spike source rose by +0.10 (-0.11 to +0.34): no difference shown.

## The culture

| Condition | Sessions | Rally length, minutes 0 to 5 | Minutes 6 to 20 | Change (95% interval) | Balls returned, minutes 0 to 5 | Minutes 6 to 20 |
|---|---:|---:|---:|---|---:|---:|
| Full feedback | 20 | 0.80 | 1.09 | +0.29 (+0.03 to +0.58) | 43% | 49% |
| Full feedback, learning off | 20 | 1.03 | 1.07 | +0.05 (-0.29 to +0.40) | 49% | 49% |
| Silent after a miss | 20 | 0.80 | 0.99 | +0.19 (-0.06 to +0.50) | 42% | 48% |
| No feedback | 20 | 0.70 | 0.72 | +0.02 (-0.04 to +0.08) | 42% | 42% |
| No game input | 20 | 0.90 | 0.93 | +0.02 (-0.20 to +0.25) | 46% | 47% |
| Feedback swapped | 20 | 0.83 | 1.12 | +0.29 (-0.01 to +0.60) | 46% | 50% |
| Reward rule | 20 | 0.87 | 0.99 | +0.12 (-0.12 to +0.36) | 46% | 48% |

| Player | Test | Difference (95% interval) | Verdict | Sessions above zero |
|---|---|---|---|---:|
| Culture | Rise within the session (L1) | +0.29 (+0.03 to +0.58) | higher | 15 of 20 |
| Culture | Rise against the same sessions with learning off (L2) | +0.24 (-0.01 to +0.48) | no difference shown | 13 of 20 |
| Culture | The same, on the share of balls returned (L2h) | +0.056 (+0.011 to +0.106) | higher | 14 of 20 |
| Culture | Full feedback against silence after a miss (F1) | +0.10 (-0.14 to +0.33) | no difference shown | 16 of 20 |
| Culture | The same, on the share of balls returned (F1h) | +0.005 (-0.045 to +0.048) | no difference shown | 13 of 20 |

By the registered words the culture "learns Pong under the paper's protocol" only if L1, L2 and L2h are
all "higher". L1 and L2h are; L2's interval reaches just below zero. So: **not shown.**

Three things say the near-miss is not learning to play:

- **The learning-off twin ends in the same place.** In minutes 6 to 20 the culture with learning on
  returned 49% of balls and its twin 49%; rally length 1.09 against
  1.07. The difference is in minutes 0 to 5, where the learning culture did worse (43%
  against 49%). So in minutes 6 to 20, taken as a level and not a rise, the two
  were the same (+0.01 (-0.18 to +0.17) hits a rally). Changing connections cost a little early and gave
  nothing back.
- **The feedback made no difference.** Full feedback against silence after a miss: +0.10 (-0.14 to +0.33)
  on rally length, +0.005 (-0.045 to +0.048) on balls returned. By the registered words the culture does
  not "respond to the feedback stimulation".
- **The connections barely moved.** 2.7% on average under full feedback, and the
  same with no game input at all (2.7%). The model culture's motor electrodes carry
  about 450 spikes a second each way of ongoing activity; the paddle is driven mostly by that.

![The share of balls returned through a session](charts/time_course.png)

## The worm

| Condition | Sessions | Rally length, minutes 0 to 5 | Minutes 6 to 20 | Change (95% interval) | Balls returned, minutes 0 to 5 | Minutes 6 to 20 |
|---|---:|---:|---:|---|---:|---:|
| Full feedback | 12 | 1.01 | 0.99 | -0.02 (-0.36 to +0.30) | 49% | 48% |
| Full feedback, learning off | 12 | 1.06 | 1.10 | +0.04 (-0.33 to +0.43) | 49% | 50% |
| Silent after a miss | 12 | 0.81 | 1.46 | +0.65 (+0.26 to +1.13) | 49% | 57% |
| No feedback | 12 | 0.68 | 0.71 | +0.03 (-0.04 to +0.10) | 39% | 41% |
| No game input | 12 | 0.81 | 1.46 | +0.65 (+0.26 to +1.13) | 49% | 57% |
| Feedback swapped | 12 | 0.83 | 1.59 | +0.76 (+0.27 to +1.36) | 49% | 58% |
| Reward rule | 12 | 0.81 | 1.46 | +0.65 (+0.26 to +1.13) | 49% | 57% |

| Player | Test | Difference (95% interval) | Verdict | Sessions above zero |
|---|---|---|---|---:|
| Worm | Rise within the session (L1) | -0.02 (-0.36 to +0.30) | no difference shown | 7 of 12 |
| Worm | Rise against the same sessions with learning off (L2) | -0.06 (-0.38 to +0.26) | no difference shown | 6 of 12 |
| Worm | The same, on the share of balls returned (L2h) | -0.016 (-0.073 to +0.041) | no difference shown | 5 of 12 |
| Worm | Full feedback against silence after a miss (F1) | -0.67 (-1.30 to -0.17) | lower | 3 of 12 |
| Worm | The same, on the share of balls returned (F1h) | -0.086 (-0.211 to +0.023) | no difference shown | 4 of 12 |
| Worm, motor sides swapped | Rise within the session (L1) | +0.18 (-0.00 to +0.35) | no difference shown | 9 of 12 |
| Worm, motor sides swapped | Rise against the same sessions with learning off (L2) | +0.07 (-0.08 to +0.22) | no difference shown | 7 of 12 |
| Worm, motor sides swapped | The same, on the share of balls returned (L2h) | +0.020 (-0.015 to +0.056) | no difference shown | 6 of 12 |
| Worm, motor sides swapped | Full feedback against silence after a miss (F1) | -0.47 (-0.90 to -0.14) | lower | 2 of 12 |
| Worm, motor sides swapped | The same, on the share of balls returned (F1h) | -0.038 (-0.136 to +0.070) | no difference shown | 4 of 12 |

**Nothing learned, either way round.** And the table shows why the worm is a poor test: with silence
after a miss, with no game input, and under the reward rule its sessions are rally for rally the same as
the paddle that never moves (all 12 seeds, checked). Its "up" and "down" motor neurons fired almost
always together (67 spikes each a session under silence) or not at all (no game input), so the paddle
stayed put or, in two of the twelve silent sessions, twitched 25 units and came back. It moves only when the
feedback stimulation is shaking the whole network, which is why full feedback looks *worse* than silence
(-0.67 (-1.30 to -0.17)): the stimulation pushes the paddle off the spot where a still paddle collects long
rallies. Every large rise in the worm's table is the still-paddle effect above.

Under full feedback the worm's connections moved 19% on average, so the rule was working; it
changed nothing about play. This is a weak model more than a finding about worms: real worm neurons
mostly do not spike, the senses were assigned to sites arbitrarily, and the constants were set for
another game and not retuned.

## The fly

Not in this pass. The fly's wiring has 138,639 neurons and one twenty-minute session takes about three
hours, so its 36 registered sessions ran as their own job. That job was stopped on 9 December at 11:48,
about four hours in, when the paddle fault was found: no session had finished, nothing was scored, and
nothing of it is kept. Two and a half days of sessions in the wrong game were not worth having. The fly
plays in the second pass. In the two-minute pilot its paddle leaned to one wall (its right steering
neuron fired about four times as often as its left).

## How big, beside the paper

| | Rally length, minutes 0 to 5 | Minutes 6 to 20 | Change |
|---|---:|---:|---:|
| Paper: human cells | 0.67 | 1.13 | +0.46 |
| Paper: mouse cells | 0.78 | 1.02 | +0.24 |
| Paper: media only, no cells | 0.90 | 0.87 | -0.03 |
| Paper: cells at rest | 0.77 | 0.81 | +0.05 |
| Here: simulated culture, full feedback | 0.80 | 1.09 | +0.29 |
| Here: simulated culture, learning off | 1.03 | 1.07 | +0.05 |
| Here: paddle never moves | 0.69 | 1.30 | +0.61 |
| Here: paddle moved by noise | 0.67 | 0.99 | +0.32 |

The paper's figures are from its Table S2 [1]. The culture's raw rise here is about the size of the
paper's for mouse cells, and it means little, because doing nothing produces a bigger one. The honest
effect size is the paired one against learning off: +0.24 (-0.01 to +0.48) hits a rally, not distinguishable
from zero; and in minutes 6 to 20 the culture and its twin played level.

## Predictable against unpredictable

The paper's explanation is that neurons act to make their input predictable, so a regular burst after a
hit and noise after a miss should teach, and the reverse should not. Swapping the two (noise after a
hit, the regular burst after a miss):

- **Culture:** swapped against the paper's way round, +0.00 (-0.24 to +0.25). No difference shown,
  which is not the same as shown to be equal: the interval allows a quarter of a hit a rally either way.
  The swapped sessions rose as much (+0.29 (-0.01 to +0.60)) as the proper ones (+0.29 (+0.03 to +0.58)).
- **Worm:** swapped did "better" (+0.78 (+0.22 to +1.48)), which is the still-paddle effect again:
  four seconds of noise after a miss moves the paddle; a tenth of a second of burst leaves it where it is.

So neither model shows the paper's way round doing better than the reverse. The culture's result is too
wide to say order makes no difference, and the worm's difference is about where the paddle sits, not
about learning. The swapped condition also differs in a second way: the game stands still for four
seconds after every hit while the noise plays. None of this bears on the free-energy account or the
dish.

The reward rule (three-factor learning: a hit strengthens what just fired; a miss does nothing, and
there is no stimulation feedback at all) did no
better than learning off in the culture (+0.08 (-0.16 to +0.34)).

## What the connections did

| | Average change in a connection | Strength left on connections from the sensory sites |
|---|---:|---:|
| Culture, full feedback | 2.7% | 0.99 |
| Culture, no game input | 2.7% | 1.00 |
| Culture, reward rule | 4.5% | 1.02 |
| Worm, full feedback | 18.8% | 1.08 |
| Worm, silent after a miss | 0.2% | 1.01 |
| Worm, reward rule | 0.8% | 1.03 |

Each figure compares a session's final connections with its learning-off twin's. The Doom dive's second
run failed partly because feedback wore away the pathway carrying the warning. That did not happen
here: strength on the connections leaving the sensory sites ended within 2% of where it began in the
culture and 8% up in the worm. The total into the motor neurons was held (1.00) by the exact scaling
carried over from that dive. One caveat on that scaling, found by the other-family read of the Doom
job: it multiplies, so a connection that reaches zero stays at zero.

Through a session (one culture and one worm session, seed 1, played again with the connections saved
every five minutes; that replay is not tic for tic the scored session):

| Average change since the start | 5 min | 10 min | 15 min | 20 min |
|---|---:|---:|---:|---:|
| Culture, full feedback | 0.8% | 1.5% | 2.3% | 3.1% |
| Worm, full feedback | 12.8% | 15.9% | 17.4% | 18.9% |

The culture's connections drift steadily; the worm's move most in the first five minutes. Total strength
stayed at its starting value throughout in both. None of the culture's 153,969 changeable connections
reached zero; 5 of the worm's 2,190 had by the end.

## What software can and cannot say about living neurons

- **Nothing here is about living neurons.** The culture is 4,000 model neurons with one textbook rule
  for changing connections. It has no development, no glia, no chemistry, and its "electrodes" are lists
  of neurons. A dish that learned Pong and a model that did not are both possible at once.
- **It is not a verdict on the paper.** A null here says that this rule in these networks does not
  produce the effect. It does not say the dish did not.
- **The still paddle's drift is no caution about the paper's measure.** The first version of this
  read-out said it was. A parked paddle does drift, in their game as in ours, but nothing in the paper
  was parked: its no-cells control was flat, and this pass's moving players were nearly parked only
  because its paddle did not move like theirs (above). What carries over is narrower: check a build of the game against the paper's own
  no-cells data before playing a brain in it. That was not done here until after scoring.
- **It is not a test of the paper's explanation** (the free-energy principle). The swapped-feedback and
  silent conditions bear on whether predictability matters to this model only.
- **The worm and fly results rest on arbitrary choices** of which sense goes to which site and which
  motor neurons move the paddle. The motor sides were run both ways for that reason.
- **A real CL1 run would differ** in every departure listed in the README's section 3.

## Watch it

Pat asked on 4 December to "see the game and neurons in real time". Three scored sessions can be
replayed in a browser: the culture with full feedback (seed 1), the same culture with learning off, and
the worm with full feedback. The page shows the court, every worm neuron or a sample of 948 of the
culture's 4,000 firing tic by tic, the stimulation as it lands, and the chain from ball to site to motor
neurons to paddle. Open `viewer/index.html` through any web server (`python -m http.server` in the
`viewer` folder). The trace format and how to rebuild the data are in [the viewer's
README](../viewer/README.md).

The worm is drawn to scale from published cell positions, and it bends: each motor neuron's spike adds
to the muscles it has junctions on in the published table [6], and each stretch of the body bends
towards the back or the belly as one side's muscles outdo the other's. How strongly activation bends
the body is set by eye, there is no ground, and the model's neurons have none of a real worm's stretch
sensing, so it bends but does not crawl. The bending has no bearing on the game.

The recordings are the scored sessions themselves: a test checks that each replays to the same rallies,
hit times and spike totals as its row in `sessions.jsonl`.

Could a brain run live in the browser rather than as a recording? The worm (299 neurons) and the
culture (4,000) are small enough; the fly (138,639 neurons, about three hours a session here) is not.
It would need the spiking engine ported to JavaScript and checked spike for spike against this one.
That was not done.

## How the run went

- **Registered before play.** The design was pushed as commit `ee8591e` before any registered session.
  468 sessions were then played once each on the registered seeds: none repeated, none dropped.
- **One change to the runner during the run.** Commit `346159a` added a switch that logs spikes for the
  viewer. Sessions run without the switch do exactly what they did before; the registered sessions did
  not use it.
- **The viewer's recordings were made separately**, not during the registered sessions as section 9 of
  the README said they would be: three sessions were played again with every spike logged, and a test
  checks each against its scored row.
- **The players without a brain left no traces when scored**, though the registration said every
  session would. Their 140 sessions were played again with traces on; all 140 rows came out identical to
  the registered ones.
- **Connections every five minutes** were not saved in the registered sessions either. One culture and
  one worm session were played again to get them (above).
- **One session lost stimulation.** Culture, feedback swapped, seed 18: 72 of 21,720 pulses did not
  reach the model. No other session lost any.
- **Time.** About six minutes a culture session with learning on and two for the worm.
- **The fly's job was stopped unfinished** when the paddle fault was found (above).
- **Not done:** the fly, and any retuning. The culture and worm constants were set for the
  Doom dive under earlier model rules and were left alone.
- **A source added after registration:** published worm cell positions and neuromuscular junctions, for
  the viewer's drawing only [6].

## The adversarial read

After scoring, the branch was read by a model from another family (Codex, GPT), told to look for
claims the data does not support, figures that differ from the data, analysis bent after the fact, and
a bug behind the still-paddle result. It did not dispute the still-paddle result or the verdicts, and it
confirmed that the analysis code and decision rules were unchanged after registration. It found, and
these are now fixed:

- **A wrong statistic in this read-out.** A draft said the culture and its learning-off twin were level
  "over the whole session" and quoted the figure for minutes 6 to 20. Over the whole session the
  difference is -0.04 (-0.17 to +0.07) hits a rally. The text now says minutes 6 to 20.
- **The viewer invented the random pulses.** The page lit random sites of its own after a miss. It now
  shows the pulses the session sent, made again from the session's seed and checked against its count.
- **Missing records.** No traces for the players without a brain, and no connection snapshots at
  intervals. Both now exist (see "How the run went").
- **The viewer applied some tics twice** during playback, so the worm's bend depended on frame rate.
- **Overstatements.** "No difference which stimulation follows which outcome" (the culture's interval
  is too wide to say that, and the worm's conditions do differ); "the silent worm's paddle stayed put"
  (it twitched in two of twelve sessions); and the reward rule described as weakening on a miss (a miss
  does nothing).
- **Tests that could not fail**: the second measure's gate on "learns" and "responds", the
  dropped-session guard, the swapped condition's hold, the ball's travel across the court, and where the
  recording's spikes sit in time. Each now has a test that fails when the thing is removed.

A second read, of the fixes alone, found one more fault and three checks still too weak: pressing Play at
the end of a recording started again without the opening spikes; and the checks on playback, on the
no-brain traces and on the random pulses' sites would each have passed with the thing they check broken.
All four are fixed.

Neither read caught the paddle. Both were asked to look for a bug behind the still-paddle result and
both checked the game against its registration, which had the paddle wrong; neither set the game beside
the paper's deposited rallies. Pat's question did that.

Not looked at by the reviewer: the fly, a full rerun of the simulator, the page in a real browser, and
the original provenance of the worm tables.

## Reproduce

```
uv run --extra fly python -m dives.pong.run --brains culture --conditions stim,silent,nofb,rest,swap,reward,frozen \
    --configs straight --seeds 1-20 --out sessions.jsonl --root <archive>
uv run --extra dev --extra fly python -m dives.pong.analyse dives/2026-dishbrain-pong <archive>
```

`uv run --extra fly python -m dives.pong.fidelity dives/2026-dishbrain-pong <archive>` writes
`findings/data/fidelity.json`, the comparison with Cortical Labs' records.

The first line is one of the five blocks in the README's section 7; the others differ only in brains,
configurations and seeds. `analyse` reads `findings/data/sessions.jsonl` and writes `summary.json` and
the charts. The connection snapshots it compares are in the archive, outside git.
