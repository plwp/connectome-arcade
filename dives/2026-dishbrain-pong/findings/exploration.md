# Tinkering after the registered runs: what would make a simulated brain play Pong?

9 December 2026. Pat, after the second pass was registered and running: "Do we need to wire up more of
the worm inputs?", then "do a few rounds of improvement hypothesis testing (mostly playing around with
the input/output/learning space)".

**This is exploration, not a registered result.** Variants were thought up after seeing earlier rounds,
several were tried at once, and the best were followed up. Each round used fresh seeds (9400 upward,
never a registered one), 8 or 12 a variant, so a finding that came back in a later round has been seen
twice. The central finding has a confirming run on fresh seeds, registered beforehand as amendment A2 of
the [README](../README.md); its result is at the end. The registered answer is in
[readout_pass2.md](readout_pass2.md) and nothing here changes it.

**Everything here is a simulation; nothing is about living neurons.**

## How it was run

`dives.pong.explore` steps a brain directly against the second pass's game (the same `Play`, the same
paddle rule), without Cortical Labs' simulator in the loop, so that hundreds of sessions fit in an hour.
A pulse lands at the start of the tick after the one that asked for it, so a session here is close to,
and not the same as, one played through the registered runner. The registered worm layout played here
gives what it gave there: a paddle that barely moves and 47% to 49% of balls returned.

Every learning session is set beside a twin on the same seed with the connections fixed. From round
four on each condition has its own twin; in rounds one and two the twin was played under full feedback
only, which turned out to matter. "Returned" is hits over hits plus misses for the whole session; a
paddle moved by noise returns about 44%. Intervals are 95% bootstrap intervals over seeds, paired.

The variants and the hypothesis behind each are in `src/dives/pong/explore_rounds.py`; the rows are in
the archive under `explore/`.

## The short version

1. **Wiring decides whether the worm plays.** Fed through its own dorsal and ventral head sensors, on
   the side each already drives, the worm returns 99% of balls with learning switched off. The same
   sensors on the wrong sides: 37%, worse than noise. The registered layout: 47%.
2. **With that wiring turned down to a weak reflex, the worm gets much better with experience:** from
   63% of balls returned to 92%, and to 97% with a faster rule, the improvement building through the
   session. With silence in place of the feedback stimulation it does not improve at all.
3. **But the stimulation does not have to say anything about hits and misses.** The worm improves as
   much with the two kinds of feedback swapped, nearly as much with feedback after hits only or after
   misses only, and **as much when the same kinds of stimulation come on a clock of their own, unconnected
   to the game** (92%, 96%), including in a game with no pause and no reset after a miss (89%), where what is left of a miss is
   in the ball's own pulses (their rhythm restarts, and the ball's path differs). In these
   sessions learning did not mend a worm wired the wrong way round, which stayed at 33%.
4. A reading that fits, and that these rounds do not prove: the stimulation drives activity, the timing
   rule strengthens paths already in use, and a weak reflex becomes a strong one. That would give "better
   with feedback, no better without" from added stimulation alone. A control of this kind, the same
   stimulation at times unrelated to the game, is not among the paper's conditions.
5. **The simulated culture could not be made to play.** Moving its electrodes, bursting its input,
   quietening it and speeding its learning a hundredfold all left it returning 41% to 50% of balls, as a
   paddle moved by noise does. A probe afterwards found that the ball's place does reach its motor
   regions, more strongly for their noise than in the worm, and that the culture then swings back by
   nearly as much; why it does not play is still open.

## Round one: inputs and outputs for the worm (8 seeds)

The worm model is hard to excite: a pulse makes its own neurons fire once however hard it kicks, and one
sensory class firing once rarely carries a motor neuron over its threshold. So "stronger input" here
means a short burst (three or five kicks spread over the tick).

| How the worm is wired to the game | Motor spikes a tick a side | Balls returned, learning off |
|---|---:|---:|
| Registered: eight amphid classes by alphabet, head motor neurons | 0.02 | 47% |
| Registered, bursts of five | 0.27 | 49% |
| Dorsal and ventral head sensors (IL1, OLQ, CEP), each on the side it drives; single pulses | 0.02 | 62% |
| The same, bursts of three | 0.11 | 99.4% |
| The same sensors on the wrong sides, bursts of three (control) | 0.23 | 37% |
| Six neurons one synapse from each motor side ("premotor"), single pulses | 0.12 | 99.9% |
| Premotor, bursts of three | 0.43 | 95% |
| Body-wall motor neurons as output, head sensors as input, bursts of three | 9.0 | 44% |
| Premotor inputs chosen for the body-wall pools | 12.4 | 43% |

- **Stronger input alone does nothing** (49%): the registered sites carry no "which way".
- **Sided input plays by reflex.** The head sensors were picked by their direct synapses onto the head
  motor neurons: IL1V, CEPV and OLQD favour the dorsal side, IL1D, OLQV and CEPD the ventral. The
  sites nearest the paddle's centre pulse a class with no path to the motor neurons, so the paddle
  rests when the ball is already in front of it.
- **The control says the wiring is what plays:** crossed, it is worse than noise.
- **Body-wall motor neurons were no better as an output.** The neurons one synapse from them are the
  command neurons, which drive both sides at once.

A near-perfect reflex leaves nothing for learning to add: with bursts of three, learning on and off both
returned 99%.

## Rounds two, four, five and six: what the worm's learning is made of (12 seeds each)

Taken on the weak-reflex wiring (head sensors, single pulses), where there is room.

**Round two** found the effect and its dose: against the learning-off twin, +3 points with the rule a
third as fast, +10 at the registered rate, +28 three times as fast. It also showed the comparison was
unfair: under silence the connections barely move (0.1%) and the worm still returned 71%, ten points
above the twin, because the twin was played under full feedback and the feedback stimulation itself
knocks the paddle about. Rounds four and five give every condition its own twin.

| Balls returned, learning off → on | Rule three times as fast | Rule ten times as fast |
|---|---|---|
| Paper's feedback (round four) | 63% → 92%, +29 (+25 to +33) | 63% → 97%, +34 (+30 to +38) |
| Paper's feedback (round five, new seeds) | 63% → 90%, +27 (+24 to +30) | 63% → 97%, +34 (+31 to +37) |
| Feedback swapped | 71% → 89%, +17 (+13 to +21) | 71% → 96%, +25 (+20 to +30) |
| Burst after a hit only | 65% → 77%, +12 (+7 to +17) | 65% → 90%, +25 (+20 to +30) |
| Random pulses after a miss only | 71% → 80%, +9 (+5 to +14) | 71% → 94%, +24 (+19 to +29) |
| **The same stimulation on its own clock ("yoked")** | 72% → 92%, +20 (+18 to +22) | 72% → 96%, +25 (+22 to +27) |
| Silence | 71% → 69%, -2 (-3 to -1) | 71% → 68%, -3 (-4 to -2) |

| Worm wired the wrong way round, rule three times as fast | Balls returned, learning off → on |
|---|---|
| Paper's feedback | 32% → 33%, +0 (-3 to +4) |
| Feedback swapped | 39% → 41%, +2 (+0 to +4) |
| Silence | 41% → 42%, +1 (+0 to +2) |

- **It needs stimulation, and any will do.** Under silence the connections move 0.2% to 1% and play
  does not change. Under every stimulated condition they move 20% to 45% and play improves, more with
  more stimulation and with a faster rule.
- **It does not need the added stimulation to follow the game.** Yoked stimulation, which the game does
  not trigger, did as well as the paper's feedback: both end at 90% to 92% (97% and 96% with the faster
  rule). The yoked worm's gain over its twin is smaller because its twin starts higher, there being no
  four-second barrage after every miss. A yoked session's rows undercount its stimulation: rounds five's
  rows hold the game's pulses only (about 19,000 site pulses a session from the clock are not in them;
  from round six on they are counted as `extra_pulses`).
- **Round six: nor does it need the pause after a miss.** In round five the yoked worm still got one: the
  ball's own pulses stop for eight seconds after a miss while the game waits (a reader's point). Round six
  plays the game with no reset after a miss, so the ball's pulses never pause. Traces of a miss
  are left even so (a second reader's point): the game restarts the rhythm of the ball's pulses on a miss,
  which shifts the pulses that follow, and a ball that was missed comes back from the wall and not from
  the paddle, so its path differs. The ball's pulses always depend on how the game goes. So this control
  removes the pause and the feedback stimulation, not every cue:

  | Game with no reset after a miss, rule three times as fast | Balls returned, learning off → on |
  |---|---|
  | Yoked stimulation | 67% → 89%, +23 (+20 to +25) |
  | No stimulation | 42% → 42%, no session changed |
  | (same seeds, usual game) yoked | 71% → 91%, +20 (+18 to +22) |
  | (same seeds, usual game) paper's feedback | 63% → 90%, +27 (+24 to +29) |

  The no-reset game is a different game to score (the ball comes back off the wall behind the paddle), so
  its percentages are not comparable with the usual game's; the comparison is each row with its own twin.
- **In these sessions it did not reverse a reflex.** The crossed worm's connections moved as much (29%)
  and its play did not. Twenty minutes at these rates; nothing here says it never could.

**A reading that fits.** The ball's position reaches the motor neurons along a path that already points
the right way. Stimulation makes the network fire; the timing rule strengthens connections whose sender
fires just before their receiver; the path in use gets stronger; the paddle follows the ball better.
Nothing in that needs to know whether the ball was hit. These rounds show the behaviour; they did not
trace which connections changed, so the pathway is an account, not a finding.

**What it would look like from outside.** A culture that improved within a session under the paper's
protocol, did not improve under silence, and did not improve without the game's input would pass the
paper's comparisons. This worm does the first two under stimulation that carries no feedback about its
performance. The yoked conditions tell the two apart here. That is an observation about this
model; whether anything like it happens in a dish is not something software can say.

## Round three: the simulated culture (8 seeds)

In the registered run the culture played like noise whatever was done to it. Tried here: each sensory
electrode placed beside the motor region it should drive ("near"), bursts of three, the timing rule ten
and a hundred times as fast, and a culture with a tenth of its background input ("quiet"; this changes
the brain, not only its wiring). Conditions: the paper's feedback, silence, and the reward rule.

| Culture | Balls returned, learning off | Paper's feedback, learning on | Silence | Reward rule | Connections moved (feedback) |
|---|---:|---:|---:|---:|---:|
| Registered layout | 45% | 44% | 41% | 45% | 3% |
| Registered, rule ten times as fast | 45% | 46% | 47% | 45% | 39% |
| Near | 44% | 45% | 47% | 42% | 3% |
| Near, bursts of three | 46% | 50% | 47% | 47% | 3% |
| Near, rule ten times as fast | 44% | 44% | 50% | 48% | 39% |
| Near, rule a hundred times as fast | 44% | 42% | 44% | 47% | 104% |
| Near, quiet | 46% | 47% | 47% | 47% | 3% |
| Near, quiet, rule ten times as fast | 46% | 45% | 49% | 45% | 45% |

The "times as fast" rows set the timing rule's rate to 0.001 or 0.01 (registered: 0.0001). The reward rule
has a rate of its own, 0.02 as registered, and the same setting replaced it: so in those rows the reward
column was played with the reward rule at a twentieth or a half of its registered rate, slower, not faster.

**Nothing made it play.** Every cell is between 41% and 50%; a paddle moved by noise returns about 44%.
Under the paper's feedback no variant's share of balls returned differs from its learning-off twin's
(the largest difference is +5 points, interval -0 to +11, for bursts). Connections changing by a third,
or by more than their own starting size, made no difference to how many balls came back.

Each variant and condition was also compared with its twin on three other measures (the share returned
after minute five, and the two within-session measures of the registered analysis): 96 comparisons in
all, of which 14 have intervals clear of zero, 11 above and 3 below. Two things about them:

- **One is worth a second look.** The registered layout with the rule ten times as fast, under the
  paper's feedback and against its own fair twin, rose within the session on three measures (hit rate
  late minus early +12 points, +4 to +19; rally-length gain +0.38, +0.12 to +0.62; late share +4, +1 to
  +8), while its whole-session share did not differ (+1, -3 to +5) and stayed at 46%. That is the shape
  the paper reports, at a size that leaves play at noise level, seen once on eight seeds among 96
  comparisons. It has not been run again and is not a finding.
- **The rest are mostly silence and the reward rule on the near layout** (up to +6 points), where the
  twin was played under the paper's feedback: the unfair comparison that round four fixed for the worm.
  The reward rule on the near layout at half its registered rate fell within the session.

**A guess at why, not shown by these sessions.** The worm had a working path from the ball's place to the
right motor neurons, and learning strengthened it. In the model culture the near layout does give each
sensory site more direct connections to its own side's motor region than to the other (on one seed a
reader counted 346 against 16), but that did not make a reflex: play with learning off was at noise level
on every layout. The motor regions fire 3 to 5 spikes a tick, of which the paddle hears 2% to 3%, and
whether a ball pulse changes that count enough to steer was not measured here. So the wiring is not
simply absent; what is missing is any sign that it carries the ball's position to the paddle. This is a
model culture built to match recorded firing statistics, not to play, and none of it is about a living one.
(The probe after this round measures it.)

## A probe after round three: does the ball's place reach the paddle at all? (8 seeds)

Round three left one thing unmeasured: whether a pulse for the ball changes the spikes in the motor
regions the paddle listens to by enough to steer. This measures it (`dives.pong.path_probe`; rows in
`findings/data/path_probe.json`; seeds 9800 to 9807, used nowhere else). It is exploration, like the rounds.

**How.** In learning-off sessions under the paper's feedback, each pulse for the ball's place was sent to
a site drawn at random, not to the site the game asked for. That matters: in ordinary play the site
depends on where the paddle is, the paddle on what the motor regions just did, and what they just did on
what they do next, so sorting ordinary pulses by site shows a difference even when no pulse is delivered
(a first version of this probe did exactly that, and a reviewer caught it; its numbers are withdrawn).
With the site drawn by a die, a difference can only come from the pulse. Because the pulses no longer
follow the ball, how these sessions played says nothing and is not given.

**Steering** is how much larger "up less down" (spikes in the up motor region less those in the down one)
is after a pulse on the four sites the game uses for a ball beyond the paddle's centre, where up is the
helpful way, than after a pulse on the other four. It is read in the tick the pulse is delivered and the
two after. **Spread** is how much "up less down" wanders from tick to tick with no such pulse about: what
the steering has to be heard through.

| | steering, first tick (95% interval over seeds) | second tick | third tick | spread, spikes a tick | largest of the three as a share of spread | share of motor spikes the paddle hears | the same push as a share of the spread the paddle hears |
|---|---|---|---|---|---|---|---|
| Culture, registered layout | +0.03 (-0.04 to +0.10) | +0.06 (-0.03 to +0.14) | +0.42 (+0.33 to +0.51) | 5.1 | 8% | 1.8% | 2% |
| Culture, each site beside its side's motor region | +1.82 (+1.49 to +2.16) | +2.79 (+2.25 to +3.32) | +3.16 (+2.70 to +3.61) | 10.2 | 31% | 2.0% | 13% |
| The same, a tenth of the background input | +1.28 (+1.03 to +1.53) | +3.28 (+2.84 to +3.72) | +3.23 (+2.84 to +3.62) | 9.1 | 36% | 3.3% | 21% |
| The same at full background, bursts of three | +3.67 (+3.01 to +4.32) | +8.07 (+7.14 to +9.00) | +5.60 (+4.94 to +6.26) | 10.7 | 75% | 1.8% | 32% |
| Worm wired by its head sensors (`dv_fast`) | +0.022 (+0.022 to +0.023) | +0.004 (+0.004 to +0.005) | +0.017 (+0.016 to +0.018) | 0.20 | 11% | all | 11% |

(The share-of-spread columns take whichever tick came out largest, chosen after looking. The last column
is worked out, not recorded: the paddle keeps each motor spike or not by a coin, so what it hears has the
population's spread scaled down by the share heard, plus the coins' own rattle, which for the culture is
most of it.)

The same pulses followed for thirty ticks (0.3 seconds), summed:

| | ticks 1 to 4 | ticks 5 to 30 | all thirty (95% interval over seeds) |
|---|---|---|---|
| Culture, registered layout | +1.12 | -1.13 | -0.01 (-0.29 to +0.28) |
| Culture, each site beside its side's motor region | +9.57 | -8.79 | +0.79 (+0.11 to +1.47) |
| The same, a tenth of the background input | +8.94 | -8.05 | +0.89 (+0.53 to +1.26) |
| The same at full background, bursts of three | +20.53 | -18.30 | +2.23 (+1.26 to +3.19) |
| Worm wired by its head sensors (`dv_fast`) | +0.05 | +0.00 | +0.05 (+0.04 to +0.07) |

What this says:

- **The ball's place does reach the paddle's motor regions, and not faintly.** On the near layout a
  single pulse moves the two regions apart by two to three spikes in each of the next three ticks, about
  a third of what they wander by on their own; bursts of three, three quarters. Every seed agrees. On the
  registered layout nothing shows for two ticks and a smaller push arrives on the third.
- **Tick for tick, the near culture is steered at least as hard as the worm.** The worm, which returns
  60% of balls, is pushed by 11% of its spread. The near culture is pushed by 31% to 75% of its own, and
  by 13% to 32% of what the paddle hears once it has sampled one spike in fifty. So "the ball's signal is
  drowned in the culture's own activity", the account round three leaned towards, does not hold for a
  single tick: the near culture has as much signal for its noise as the worm, and returned 41% to 50% of
  balls in round three all the same.
- **The culture takes its push back.** Summed over ticks 5 to 30 the difference runs the other way, and
  about nine tenths of the push is undone (on the registered layout, all of it). Most of the swing back
  falls in ticks 6 to 12; after that the tick-by-tick means are small and not all of one sign. The
  worm's push is small and is kept. With bursts of three the means were still below zero at tick thirty.

So the first guess was wrong, and the probe points at a second: the model culture answers a pulse with a
kick and then a rebound of nearly the same size, so over the time a ball takes to cross the court the
paddle is pushed one way and then back. That is a reading of these two tables, not a test of it. Nothing
here shows that a culture without the rebound would play, and the game was not played with the rebound
removed. None of it bears on a living culture, whose electrodes hear a few cells and not three hundred.

## The confirming run (README amendment A2): confirmed

Registered and pushed (commit 4bc2949) before any of its sessions: both wirings, four conditions, twenty
seeds nothing had used (9700 to 9719), 320 sessions, six predictions, judged by `explore.confirm`. Rows
and verdict: `data/confirm_a2.jsonl`, `data/confirm_a2_verdict.json`. **All six held.**

| Weak-reflex worm, rule three times as fast | Balls returned, learning off → on | Prediction | Held |
|---|---|---|---|
| Paper's feedback | 60% → 90%, +29 (+28 to +31) | above its twin | yes |
| Yoked stimulation | 70% → 90%, +20 (+18 to +22) | above its twin | yes |
| Yoked, game with no reset after a miss | 65% → 89%, +24 (+23 to +25) | above its twin | yes |
| Silence | 72% → 71%, -0.6 (-1.1 to -0.2) | within 5 points of its twin | yes |
| Yoked minus paper's feedback, learning on | +0.2 points (-1.2 to +1.6) | not more than 5 points worse | yes |
| Wired the wrong way round, paper's feedback | 32% → 33%, +1 (-1 to +4) | under 50%, under 10 points gained | yes |

Not among the predictions, reported for completeness: the crossed worm under yoked stimulation 30% → 30%,
under yoked with no reset 32% → 29%, under silence 49% → 51%.

So, in this harness and this model: the weak-reflex worm improves by twenty to thirty points with added
stimulation, whether or not that stimulation depends on the game and with or without the pause after a
miss (in the no-reset game the ball's own pulses still differ after a miss, so "no cue of any
kind" is not shown); it does not improve without it; and the same learning leaves a reversed reflex reversed. What this
does and does not show is as A2.4 says.

## What has not been done

- **Not through the registered runner.** The confirming run (below) uses this harness, not Cortical
  Labs' simulator.
- **A changed definition under an old name** could once have been resumed into an old file; no round was
  resumed that way, and rows now carry their variant's full definition and a file is refused if it differs.
- **Nothing on the fly.** Its sessions take hours; the same questions (sided input, then learning) would
  be asked of its looming detectors and steering neurons.
- **The choice of sensors was made by looking at the wiring**, which is the point of the exercise and
  also means the worm was handed the answer. The interesting part is what learning then does and does
  not add.
- **Real worm neurons mostly do not spike**; this model makes them. None of this is a claim about worms.
