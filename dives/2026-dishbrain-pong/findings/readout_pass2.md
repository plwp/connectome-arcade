# DishBrain Pong in software, second pass: read-out

Run 9 to 11 December 2026. This is the dive's answer for the simulated culture, the worm and the fly. The first pass
([readout.md](readout.md)) played a game whose paddle did not move like Cortical Labs'; this pass plays
the game their own pilot replay shows, registered as amendment A1 of the [README](../README.md) before
any session on a registered seed. Figures come from `findings/data/summary_pass2.json`, written by
`dives.pong.analyse` from the 484 sessions in `findings/data/sessions_pass2.jsonl` (448 played on
9 December; the fly's 36 finished on 11 December and were added then, changing no earlier figure). Numbers in square
brackets are the README's source list.

**Everything here is a simulation. No living neurons, no CL1, no Cortical Labs account, no spend, and
Cortical Labs was not contacted.**

## The short answer

**No. In the corrected game neither the simulated culture nor the worm's wiring learned Pong under the
paper's protocol, and neither responded to the feedback, by the rules set before the sessions were
played. No test came close. The fly's wiring did not learn it either. One way round it runs from the
ball and, thinly, meets the registered word for responding to feedback; the other way round it returns
nearly every ball with learning switched off, which is a reflex and not learning.**

- **The culture played like noise and stayed there.** It returned 40% of balls in the first five minutes
  and 43% after, with learning on and with learning off alike. Its rise against its learning-off twin
  was +0.03 hits a rally (-0.13 to +0.21), and on the share of balls returned +0.001 (-0.057 to +0.063).
  Full feedback against silence: +0.01 (-0.20 to +0.21).
- **The worm, wired as registered, barely plays,** as in the first pass.
- **The game now behaves as the paper's did for a player with no brain.** A paddle moved by noise did
  not rise (-0.01, -0.19 to +0.16) and nor did Cortical Labs' random-spike source (+0.05, -0.09 to
  +0.21); the paper's control with no cells went from 0.90 to 0.87.

The first pass's one near-miss (the culture's rise beating its twin's on the share of balls returned)
did not come back. It belonged to the wrong game.

This says that one textbook rule for changing connections, in a random model network of 4,000 neurons,
does not produce what the paper reported. It says nothing about what living neurons did in the dish.

## What was run

The paper's game and protocol [1], written against the `cl` programming interface Cortical Labs publish
for the CL1 [2], with a model network in the dish's place: a **simulated culture** (4,000 model neurons
on an 8 by 8 electrode array, a new one each session) and the **worm's wiring** (299 neurons, run as
spiking neurons, both ways round at the paddle). Twenty-minute sessions under the paper's four
conditions and three of ours, with connections changing by a spike-timing rule; the same sessions with
connections fixed; and three players with no brain: a paddle that never moves, a paddle moved by noise,
and Cortical Labs' own random-spike source.

What differs from the first pass is the game (README A1.2). The paddle has momentum: its speed keeps
nine tenths of itself each tick, and each motor spike kicks it by 0.2 over that motor region's running
firing rate. The rule is read from the last columns of Cortical Labs' pilot replay [4]; played through
that replay with its recorded kicks, the game here ends each of its rallies on the same tick with the
same hits. Because the rule divides by firing rate, and the model culture's motor electrodes fire about
fifty times as often as the replay's, the paddle hears 2% of the culture's motor spikes; that share was
set from learning-off pilots before registration.

## The game was checked before any brain played

The registration (A1.5) held every brain back until the 20 registered noise sessions showed the game to
be the paper's for a player with no brain. They did: 1.95% of their rallies had five hits or more (the
band was 0.8% to 2.5%; the paper's no-cells control has 1.6%; the first pass's noise paddle had 2.6%),
and their change from early to late was -0.01 (-0.19 to +0.16).

| | Rallies | No hits | Five hits or more | Ten or more | Longest |
|---|---:|---:|---:|---:|---:|
| Paper: cells | 21,551 | 55.4% | 1.7% | 0.32% | 26 |
| Paper: no cells | 4,516 | 56.0% | 1.6% | 0.07% | 12 |
| Here: paddle moved by noise | 1,386 | 58.7% | 2.0% | 0 | 9 |
| Here: Cortical Labs' random-spike source | 1,400 | 60.3% | 2.1% | 0 | 8 |
| Here: culture, full feedback | 1,411 | 57.5% | 1.6% | 0 | 7 |
| Here: worm, full feedback | 801 | 57.8% | 3.1% | 0.75% | 22 |
| Here: paddle never moves | 1,285 | 58.8% | 4.9% | 1.01% | 31 |

The players that move now have the paper's kind of rallies. The two that do not are the paddle that
never moves and the worm, whose paddle nearly never does.

![Rally length early and late](charts/pass2/rally_length.png)

| Player with no brain | Condition | Rally length, minutes 0 to 5 | Minutes 6 to 20 | Change (95% interval) | Balls returned, early | Late |
|---|---|---:|---:|---|---:|---:|
| Paddle moved by noise | Full feedback or silence | 0.80 | 0.79 | -0.01 (-0.19 to +0.16) | 44% | 43% |
| Paddle moved by noise | No feedback | 0.74 | 0.79 | +0.05 (-0.04 to +0.14) | 42% | 44% |
| Random-spike source | Full feedback | 0.73 | 0.78 | +0.05 (-0.09 to +0.21) | 42% | 43% |
| Paddle never moves | Full feedback or silence | 0.87 | 1.08 | +0.22 (+0.03 to +0.43) | 46% | 51% |
| Paddle never moves | No feedback | 0.64 | 0.69 | +0.05 (+0.02 to +0.09) | 39% | 41% |

**A paddle that never moves still rises**, as the registration said it would (A1.6): no rule for moving
the paddle touches a paddle that gets no spikes, and parked in the middle it collects the long rallies.
No player in the paper was parked. Here it matters for the worm only.

## The culture

| Condition | Sessions | Rally length, minutes 0 to 5 | Minutes 6 to 20 | Change (95% interval) | Balls returned, minutes 0 to 5 | Minutes 6 to 20 |
|---|---:|---:|---:|---|---:|---:|
| Full feedback | 20 | 0.67 | 0.76 | +0.10 (-0.05 to +0.25) | 40% | 43% |
| Full feedback, learning off | 20 | 0.71 | 0.77 | +0.06 (-0.08 to +0.21) | 40% | 43% |
| Silent after a miss | 20 | 0.76 | 0.85 | +0.09 (-0.04 to +0.22) | 43% | 45% |
| No feedback | 20 | 0.73 | 0.74 | +0.01 (-0.10 to +0.12) | 42% | 42% |
| No game input | 20 | 0.73 | 0.81 | +0.08 (-0.09 to +0.25) | 42% | 44% |
| Feedback swapped | 20 | 0.71 | 0.78 | +0.07 (-0.09 to +0.22) | 42% | 44% |
| Reward rule | 20 | 0.84 | 0.76 | -0.08 (-0.20 to +0.06) | 46% | 43% |

| Test | Difference (95% interval) | Verdict | Sessions above zero |
|---|---|---|---:|
| Rise within the session (L1) | +0.10 (-0.05 to +0.25) | no difference shown | 12 of 20 |
| Rise against the same sessions with learning off (L2) | +0.03 (-0.13 to +0.21) | no difference shown | 9 of 20 |
| The same, on the share of balls returned (L2h) | +0.001 (-0.057 to +0.063) | no difference shown | 10 of 20 |
| Full feedback against silence after a miss (F1) | +0.01 (-0.20 to +0.21) | no difference shown | 9 of 20 |
| The same, on the share of balls returned (F1h) | +0.009 (-0.061 to +0.080) | no difference shown | 10 of 20 |
| Full feedback against no feedback (F2) | +0.09 (-0.08 to +0.26) | no difference shown | 11 of 20 |
| Silence against no feedback (F3) | +0.08 (-0.11 to +0.26) | no difference shown | 12 of 20 |

By the registered words the culture "learns Pong under the paper's protocol" only if L1, L2 and L2h are
all "higher". None is. It "responds to the feedback stimulation" only if F1 and F1h are. Neither is.

Every condition sits where the noise player sits: 40% to 46% of balls returned, 0.67 to 0.85 hits a
rally. With no game input at all the culture did as well as with the full protocol (in minutes 6 to 20,
full feedback against no input: -0.05 hits a rally, -0.15 to +0.06). In minutes 6 to 20 learning on and
learning off were level (-0.00, -0.10 to +0.10).

Swapping which outcome gets the predictable stimulus changed nothing (+0.07 against +0.10; the
difference -0.03, -0.23 to +0.18). The reward rule did no better than learning off (-0.14, -0.30 to
+0.02), and if anything worse.

The connections moved 2.7% on average under full feedback and the same with no game input (2.8%). The
strength on connections leaving the sensory sites ended within 2% of where it began.

![The share of balls returned through a session](charts/pass2/time_course.png)

## The worm, as registered

| Condition | Sessions | Rally length, minutes 0 to 5 | Minutes 6 to 20 | Change (95% interval) | Balls returned, minutes 0 to 5 | Minutes 6 to 20 |
|---|---:|---:|---:|---|---:|---:|
| Full feedback | 12 | 0.94 | 0.89 | -0.05 (-0.33 to +0.20) | 47% | 47% |
| Full feedback, learning off | 12 | 0.99 | 0.89 | -0.10 (-0.41 to +0.18) | 49% | 46% |
| Silent after a miss | 12 | 0.96 | 1.06 | +0.11 (-0.14 to +0.39) | 49% | 50% |
| No feedback | 12 | 0.65 | 0.68 | +0.04 (+0.01 to +0.06) | 40% | 41% |
| No game input | 12 | 0.96 | 1.06 | +0.11 (-0.14 to +0.39) | 49% | 50% |
| Feedback swapped | 12 | 0.88 | 1.14 | +0.26 (-0.09 to +0.62) | 48% | 52% |
| Reward rule | 12 | 0.96 | 1.06 | +0.11 (-0.14 to +0.39) | 49% | 50% |

| Player | Test | Difference (95% interval) | Verdict | Sessions above zero |
|---|---|---|---|---:|
| Worm | Rise within the session (L1) | -0.05 (-0.33 to +0.20) | no difference shown | 5 of 12 |
| Worm | Rise against learning off (L2) | +0.05 (-0.07 to +0.16) | no difference shown | 7 of 12 |
| Worm | The same, on balls returned (L2h) | +0.017 (-0.012 to +0.043) | no difference shown | 8 of 12 |
| Worm | Full feedback against silence (F1) | -0.16 (-0.41 to +0.04) | no difference shown | 5 of 12 |
| Worm | The same, on balls returned (F1h) | -0.021 (-0.062 to +0.013) | no difference shown | 5 of 12 |
| Worm, motor sides swapped | Rise within the session (L1) | -0.07 (-0.38 to +0.26) | no difference shown | 5 of 12 |
| Worm, motor sides swapped | Rise against learning off (L2) | -0.04 (-0.15 to +0.07) | no difference shown | 5 of 12 |
| Worm, motor sides swapped | The same, on balls returned (L2h) | -0.011 (-0.033 to +0.008) | no difference shown | 5 of 12 |
| Worm, motor sides swapped | Full feedback against silence (F1) | -0.17 (-0.35 to -0.01) | lower | 3 of 12 |
| Worm, motor sides swapped | The same, on balls returned (F1h) | -0.029 (-0.064 to +0.003) | no difference shown | 4 of 12 |

**Nothing learned, either way round.** With silence after a miss, with no game input and under the
reward rule, the worm's sessions are rally for rally the sessions of the paddle that never moves (all 12
seeds of each, checked): its motor neurons fire rarely and both sides together, so the paddle stays
put. It moves only when the feedback stimulation shakes the whole network, which is why full feedback
looks a little worse than silence: the stimulation knocks the paddle off the spot where a parked paddle
does well. The one "lower" in the table is that.

Under full feedback the worm's connections moved 18% on average, so the rule was working; it changed
nothing about play.

**Why the worm does not play is its wiring to the game, not the worm.** The eight sensory classes that
carry the ball's position were chosen by alphabet and have no sided path to the motor neurons that move
the paddle. What happens when they are chosen by the worm's own wiring is in the exploration notes
([exploration.md](exploration.md)); that is tinkering after the fact and is kept apart from this
registered result.

## The fly

36 sessions: full feedback, silence and learning off, both motor arrangements, seeds 201 to 206. The
fly's wiring has 138,639 neurons and a session took between 1.8 and 7 hours.

**By the registered rules the fly did not learn Pong, in either arrangement.** Straight, its rally length
did not rise. Swapped, it was at the ceiling from the first ball and most of its tests could not be scored.

| Arrangement | Condition | Balls returned | Hits a rally, minutes 0 to 5 | After | Paddle follows the ball |
|---|---|---:|---:|---:|---:|
| Straight | learning off | 86 of 613 (14.0%) | 0.18 | 0.15 | −0.53 |
| Straight | full feedback | 93 of 618 (15.0%) | 0.17 | 0.18 | −0.62 |
| Straight | silence | 79 of 610 (13.0%) | 0.17 | 0.14 | −0.54 |
| Swapped | learning off | 1,208 of 1,213 (99.6%) | | | +0.80 |
| Swapped | full feedback | 1,212 of 1,215 (99.8%) | | | +0.87 |
| Swapped | silence | 1,212 of 1,215 (99.8%) | | | +0.90 |

"Paddle follows the ball" is the correlation between the ball's height and the paddle's over a session,
from the per-tick traces: +1 is a paddle that shadows the ball, −1 one that runs from it. It is reported
beside the tests and is not one of them.

- **Straight: it runs from the ball.** It returned about one ball in seven, a third of what a paddle
  moved by noise returns (43%). The fly model's wiring carries something on one side to a steering
  neuron that turns away from it, which is what let it dodge fireballs in Doom; in Pong that takes the
  paddle away from the ball. Its rally length did not rise over the session (+0.013, interval −0.055 to
  +0.081), so the first half of "learns" fails.
- **Straight: by the registered word, it "responds to the feedback stimulation".** That word needs
  full feedback's rise to beat silence's on both measures, and it did: hits a rally +0.044 (+0.016 to
  +0.078), share of balls returned +0.028 (+0.010 to +0.050), five of six sessions above zero. Its rise
  also beat its learning-off twin's (+0.035, +0.007 to +0.063; share returned +0.022, +0.003 to +0.043;
  four of six sessions above zero). It is reported because the rule was written first, and it is thin:
  93 balls returned with feedback against 79 in silence, out of about 610 each, and one seed supplies 7
  of those 14. It is six sessions, at a level a third of noise's, and the registration expected two or
  three chance passes among its intervals. The first five minutes are identical with and without
  feedback, hit for hit, so all of the difference arises after.
- **Swapped: it returns nearly every ball, and learning has nothing to do with it.** With up and down
  exchanged the same turn-away wiring steers the paddle toward the ball. The fly missed 5 balls of
  1,213 with its connections fixed, and 3 of 1,215 with learning on. (These are not 1,213 separate
  trials: an unbroken rally keeps replaying one serve, so the 18 sessions are about six serves. The
  ball still arrives all over the wall, from 1 to 599 of its 600, and a paddle that never moves
  returns half.) In the traces a pulse on one half of the sites is followed by spikes on one
  steering neuron and none on the other, and the other half the reverse: a clean side-to-side relay.
  Swapping changes only which way the paddle moves for each. 10 of its 18 sessions are one unbroken
  rally of 203 hits. That is why its rally-length tests are "not scorable": a rally has to end to be
  counted, and at most two ended in a session. On the share of balls returned, which can always be
  scored, nothing differed: rise against the learning-off twin +0.002 (0.000 to +0.004), full feedback
  against silence 0.000 (−0.003 to +0.003).
- **So the fly "plays Pong" perfectly one way round and dreadfully the other, and neither is learning.**
  The README said beforehand that a brain with wiring of its own might start above chance in one
  arrangement and below in the other, and that learning is judged within each. It did not say how far.
  Which arrangement is "right" was our choice of which motor neuron means up. A demo that showed only
  the swapped fly would look like a brain that has mastered the game.
- The fly's connections moved a little under the learning rule (mean change 2% to 8% of a connection's
  strength), and the summed strength into the motor neurons and out of the sensory ones ended where it
  started.

**How it ran.** As its own job, 9 December 12:40 to 11 December 03:56. On 10 December at 07:41 the job
was stopped and started again to play seven sessions at a time, where it had been playing two, to
finish sooner; sessions on file were kept and those in progress were played again from their start. No
rule or seed changed. No stimulation was lost in any session.

## How big, beside the paper

| | Rally length, minutes 0 to 5 | Minutes 6 to 20 | Change |
|---|---:|---:|---:|
| Paper: human cells | 0.67 | 1.13 | +0.46 |
| Paper: mouse cells | 0.78 | 1.02 | +0.24 |
| Paper: media only, no cells | 0.90 | 0.87 | -0.03 |
| Paper: cells at rest | 0.77 | 0.81 | +0.05 |
| Here: simulated culture, full feedback | 0.67 | 0.76 | +0.10 |
| Here: simulated culture, learning off | 0.71 | 0.77 | +0.06 |
| Here: simulated culture, no game input | 0.73 | 0.81 | +0.08 |
| Here: paddle moved by noise | 0.80 | 0.79 | -0.01 |
| Here: random-spike source | 0.73 | 0.78 | +0.05 |

The paper's figures are from its Table S2 [1]. The culture starts where the paper's human cells start
and ends where the paper's controls end. Its rise of a tenth of a hit is the size of the rise the paper
reports for cells at rest, and the culture shows it whether or not it is learning and whether or not it
is shown the ball.

## The two passes side by side

| Culture | First pass (wrong paddle) | Second pass |
|---|---|---|
| Rise within the session (L1) | +0.29 (+0.03 to +0.58), higher | +0.10 (-0.05 to +0.25) |
| Rise against learning off (L2) | +0.24 (-0.01 to +0.48) | +0.03 (-0.13 to +0.21) |
| The same, on balls returned (L2h) | +0.056 (+0.011 to +0.106), higher | +0.001 (-0.057 to +0.063) |
| Full feedback against silence (F1) | +0.10 (-0.14 to +0.33) | +0.01 (-0.20 to +0.21) |
| Paddle moved by noise, rise | +0.32 (+0.13 to +0.55), higher | -0.01 (-0.19 to +0.16) |

The second pass is the answer (A1.7). Everything that looked like something in the first pass went away
when the game was put right, in the brain and in the players without one.

## What software can and cannot say about living neurons

- **Nothing here is about living neurons.** The culture is 4,000 model neurons with one textbook rule
  for changing connections. It has no development, no glia, no chemistry, and its "electrodes" are lists
  of neurons. A dish that learned Pong and a model that did not are both possible at once.
- **It is not a verdict on the paper.** A null says this rule in these networks does not produce the
  effect. The paper's own no-cells control was flat, and so is ours now; nothing here bears on whether
  the measure is sound.
- **The game is the paper's as far as the public records show,** which is one pilot session from
  December 2020 and the deposited rally data. The sensory side (which site, how often) is our reading of
  the paper's text; the replay does not record it.
- **How much of the culture the paddle hears is ours.** The rule divides by firing rate and the model
  culture fires far more per electrode than a real one, so the share heard (2%) was set to bring it to
  the replay's rate. That discards most of the culture's motor spikes, as a real electrode does, and it
  makes the paddle noisier for any signal the culture carries.
- **It is not a test of the paper's explanation** (the free-energy principle). The swapped and silent
  conditions bear on whether predictability matters to this model only.
- **The worm and fly results rest on arbitrary choices** of which sense goes to which site.
- **A real CL1 run would differ** in every departure listed in the README's sections 3 and A1.2.

## How the run went

- **Registered before play.** Amendment A1 was pushed, read three times by another model family, and
  final at commit `eeb420b` before any session on a registered seed. The 448 sessions here were played
  once each from a checkout pinned at that commit: none repeated, none dropped.
- **The game check ran first and passed** (above); the runner would not have started a brain otherwise.
- **A false start.** The first command for the brains named the wrong sessions (the worm on 20 seeds,
  the random source under every condition). It was stopped within seconds: no session had finished,
  nothing was written, nothing was seen. The registered list was then run.
- **The registered seeds were moved once before play,** from 101 upward to 201 upward, because a test
  had played the noise sessions of 101 to 120 (A1.6a).
- **No stimulation was lost** in any session.
- **Time.** About five minutes a culture session and a minute and a half a worm session.
- **Not done yet:** the replay viewer's recordings for the fly; the replay viewer's page for this pass (the recordings and
  five-minute connection snapshots for seed 201 are made, in the archive).

## The adversarial reads

Before any scored session, another model family (Codex, GPT) read the amendment and its code three
times, told to break the game and the gate. What it found and what was done:

- **The correction overstated its cause.** A draft said the still paddle's drift came from the wrong
  paddle rule. It does not: a paddle that gets no spikes drifts under any rule. The read-outs now say
  what the rule fixes (players that move) and what it does not.
- **The game was not yet the replay's.** A ball caught behind the paddle's face came back from the wrong
  place; a hit or a miss showed a tick early; the paddle kept its speed if it landed exactly on a wall.
  Each was fixed and the game was then checked by playing it through the whole replay.
- **The gate was prose.** The runner would have started a brain without the game check, and could be
  talked round by shortening a session. It now refuses.
- **A test had played the registered noise seeds.** The seeds were moved.
- **Two runs could mix rules in one file.** The file is now locked and checked at each write.
- **Tests that could not fail**, eleven of them across the three reads, each shown by breaking the code
  and watching the test stay green. Each now fails when its claim is broken.
- **Figures overstated**: "two to three times the paper's long rallies in every player" (1.2 to 2.6
  times), and the replay check described as whole-game when it compared only the ball's distance along
  the court. Both corrected; the check now compares the sideways position too.

A read of this read-out and the scored data follows before the branch is merged.

## Reproduce

```
uv run --extra fly python -m dives.pong.run --rules 2 --brains still,noise --conditions stim,silent,nofb \
    --seeds 201-220 --out sessions_pass2.jsonl --root <archive>/run2
uv run --extra fly python -m dives.pong.run --rules 2 --brains culture --configs straight \
    --conditions frozen,stim,silent,nofb,rest,swap,reward --seeds 201-220 --out sessions_pass2.jsonl --root <archive>/run2
uv run --extra dev --extra fly python -m dives.pong.analyse dives/2026-dishbrain-pong <archive>/run2 2
uv run --extra fly python -m dives.pong.fidelity dives/2026-dishbrain-pong <archive>
```

The first line must come first: the second refuses to start until the noise sessions pass the game
check. The random source (`--brains cl_random --conditions stim`) and the worm (`--brains worm --configs
straight,swapped`, seeds 201 to 212) are run the same way. `analyse` with a trailing `2` reads
`sessions_pass2.jsonl` and writes `summary_pass2.json` and the charts.
