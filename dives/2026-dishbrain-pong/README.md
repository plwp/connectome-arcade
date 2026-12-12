# Can a simulated dish of neurons, a fly's wiring and a worm's wiring learn Pong the way DishBrain did?

A reproduction in software. In 2022 Cortical Labs reported that cultured neurons on an electrode array
got better at Pong within twenty minutes when the game answered them with predictable stimulation after a
hit and unpredictable stimulation after a miss (Kagan et al. [1]). Here the same experiment is run against
three simulated networks placed behind the programming interface Cortical Labs sells for its CL1 (the
`cl` simulator API [2]): a simulated dish culture, the fruit fly's wiring diagram, and the worm's. The
question is whether any of them shows what the paper reported: rallies getting longer within a session
under the paper's feedback, and not under its controls.

Pat, 4 December 2026: "Yeah now I kinda want to reproduce their result in software. And with a fly brain."
It follows the Doom dive (`dives/2026-fly-connectome-doom`), whose networks, simulator
source and learning rules it reuses.

Status: **both passes are run and scored for the culture, the worm and the no-brain players (9 December
2026). The answer is the second pass's read-out, [findings/readout_pass2.md](findings/readout_pass2.md):
neither learned Pong and neither responded to the feedback. The fly's second-pass sessions finished on
11 December (A1.8): it did not learn Pong either.** The first pass ([findings/readout.md](findings/readout.md)) played a game whose paddle did not
move like Cortical Labs'; the second, registered below as
[amendment A1](#amendment-a1-9-december-2026-a-second-pass-with-the-paddle-put-right), plays the game
their pilot replay shows. Tinkering after the registered runs (which neurons hear the ball, which move
the paddle, how connections learn) is in `findings/exploration.md` and is not a registered result.
Whether the same worm model crawls when its muscles are given a body (it does not) is in
`findings/crawl.md`, an exploration with its plan committed before its runs.
Sections 1 to 9 are the
first pass's pre-registration, pushed (commit `ee8591e`) before any registered session was played, and
unchanged since apart from this paragraph and source 6; what departed from it in the running is listed
in the read-out under "How the run went". Section 6 says what had been seen when it was written. Nothing
here uses living neurons, a Cortical Labs account or any spend, and Cortical Labs was not contacted.

## 1. What the paper did, and where it is unclear

Every statement below is from the paper's main text, STAR Methods or supplement [1], from its deposited
data and analysis code [3], or from the one session Cortical Labs published as a replay [4]. Which is
which is marked, because the paper leaves several numbers out.

**The game (paper).** One paddle, no opponent: "a ball moving around a play area at a fixed speed,
'bouncing' off the edges of the play area and off the paddle, until it hits the edge of the play area
behind the 'paddle', which marks the end of one 'rally'". Spikes "are counted over a period of 10
milliseconds", and "At each of these 10ms intervals the pong game is also updated". After a miss the ball
restarts "on a random vector".

**The game's numbers (not in the paper).** Court size, paddle size, ball speed and the serve are not
stated. They are read here from the replay [4], a pilot session of December 2020: a 600 by 600 court, a
paddle 250 tall on the left wall, a ball moving 2 units a tick along the court with a sideways speed fixed
within a rally, served from the centre away from the paddle at up to about 45 degrees, bouncing without
change of angle off walls and paddle, a hit when the ball arrives within the paddle's height, and after a
miss the ball and paddle put back and everything held for 8.2 seconds. The paper's deposited rally data [3]
shows the same timing in the main study: 12.6 to 12.7 seconds from one miss to the next when nothing is
hit, and 5.8 to 5.9 seconds more for each hit. With those numbers a rally with no hit takes 12.7 seconds
here and each hit adds 6.0.

**What the neurons were told (paper).** Stimulation on "a predefined sensory area of 8 electrodes". "The
location of the ball relative to the paddle is encoded as stimulation to one of eight stimulation sites",
and the rate "delivered stimuli at 4 Hz when the ball was closest to the opposing wall and increased in a
linear fashion to a max of 40 Hz as the ball reached the paddle wall". Unclear: the exact mapping of
position to site. One passage says the site "corresponded to the position of the ball on the y axis",
another that "distance from the centre of the sensory area was interpreted as distance from the centre of
the paddle aligning with the ball". The second reading is used here.

**How the neurons moved the paddle (paper).** The remaining electrodes were split into regions "defined
either as motor region 1 or motor region 2"; "the region with higher activity would move the paddle in a
corresponding direction". The layout used for all cultures was "configuration 3": two blocks, each split
into a "down" half and an "up" half. Unclear: how many units the paddle moved for a given difference in
activity, and the "multiplier to a target of 20 Hz" that weighted the regions, whose formula is not given.
"No other filtering or machine learning style weights were applied."

**The feedback (paper).** After a hit, the predictable stimulus: "delivered at 75mV at 100Hz over 100ms",
"across all 8 stimulation electrodes simultaneously", and it "replaced other sensory information for the
100ms period". After a miss, the unpredictable stimulus: "150 mV voltage and 5 Hz. This stimulation
occurred at random sites at a random timescale over the 8 predefined input electrodes, for a period of four
seconds, followed by a configurable rest period of four seconds where stimulation is paused, followed then
by the next rally". Unclear: how the random sites and times were drawn.

**The conditions (paper).** *Stimulus*: all of the above. *Silent*: the unpredictable stimulus "replaced
... with no stimulation for the same length of time. Predictable Stimulus feedback was also removed"; the
game still restarts. *No-feedback*: sensory stimulation only, and on a miss "the ball continued the same
trajectory bouncing off the wall behind the paddle – still recorded as a 'miss'". *Rest*: "a gameplay
environment was initiated and activity was recorded to move the paddle, but no stimulation was delivered".
Controls without neurons: arrays holding only culture medium, and an "in-silico" control whose paddle was
"driven by random noise" (its noise is not described).

**The measures (paper and its data).** Average rally length ("a higher hit-miss ratio, which we defined as
the average rally length"), the share of rallies that were aces (missed with no hit), and the share that
were long. The text says long means "greater than 3 consecutive hits"; the deposited data flags three hits
or more, which is what is used here. Sessions ran 20 minutes and were split into T1 (minutes 0 to 5) and T2
(minutes 6 to 20); the analysis code splits at 300 seconds. The session, not the culture, is the unit of
analysis.

**What they reported (supplement Table S2).**

| Group | Rally length, T1 | Rally length, T2 | Aces, T1 | Aces, T2 |
|---|---:|---:|---:|---:|
| Human cortical cells (138 sessions) | 0.674 | 1.129 | 54.5% | 48.2% |
| Mouse cortical cells (101 sessions) | 0.780 | 1.020 | 53.4% | 49.9% |
| Media only, no cells (80 sessions) | 0.900 | 0.872 | 50.8% | 53.0% |
| Their in-silico control (38 sessions) | 0.832 | 0.801 | 53.5% | 55.6% |
| Rest (42 sessions) | 0.765 | 0.815 | 58.5% | 57.0% |

In the feedback study the change in rally length against a matched rest recording was 43% under Stimulus,
21% under Silent and 8% under No-feedback. Three things matter for reading these. The effect is under half
a hit a rally. The human cells started below the no-cell controls and ended above them. And the no-cell
baseline is not zero: a paddle 250 tall on a 600 wall is in the right place about four times in ten without
doing anything.

**What is and is not public.** The per-rally data and analysis notebooks are public [3] (CC BY-NC-ND). The
Pong environment and the stimulation software are not. cl-sdk [2] ships no Pong and no DishBrain protocol.
A response to the paper in the same journal disputes its framing [5]; no independent reanalysis of the
learning effect was found, which is not proof there is none.

## 2. The question, and what counts as an answer

For each brain: under the paper's protocol, does the average rally length rise from the first five minutes
of a session to the last fifteen, and is that rise absent when the same brain plays the same games with
its connections unable to change? Then, as the paper claims for neurons: is the rise larger with the full
feedback than with silence, and larger with silence than with no feedback at all?

A null is a result. The Doom dive's learning run showed no learning with these same networks and rules
(its second run), so the prior here is a null.

## 3. The game as built

`src/dives/pong/game.py`. The numbers in section 1, with one tick every 10 ms. A session is 120,000 ticks
(20 minutes). The paddle's position after a miss is the centre. The serve's sideways speed is uniform
between -2 and +2 units a tick. The ball's speed along the court never changes.

Ours, where the paper is silent:

- **Paddle movement.** Each tick the paddle moves `gain x (spikes on the up channels - spikes on the down
  channels)` units, counted over the tick, and stops at the walls. One number per brain, `gain`, set as
  section 5 says. The paper's 20 Hz multiplier is not reproduced (its formula is not given).
- **Place code.** Eight sites. The site is the ball's position along the paddle's wall minus the paddle's
  centre, in eight equal steps of 75 units from -300 to +300; beyond that range the end site.
- **Rate code.** Pulses on that one site at `4 + 36 x (1 - x/600)` a second, x the ball's distance from the
  paddle's wall, delivered as single pulses when a running total passes one.
- **Unpredictable stimulus.** For 400 ticks each sensory site independently gets one pulse with
  probability 0.05 a tick (5 a second a site). The game is held for 820 ticks in all, as in the replay.
- **Predictable stimulus.** Ten pulses at 100 Hz on every sensory site at once; no place-coded pulses for
  those ten ticks; the game goes on.
- **Amplitude.** The `cl` API takes current, and the simulated networks ignore a pulse's size, so the
  paper's 75 mV and 150 mV are not reproduced: the two kinds of feedback differ here in timing and place
  only.

## 4. The brains, and which channel means what

All three are the Doom dive's networks (its README amendment 3 describes them and their sources), on the
model rules corrected in its amendment 6, registered behind `cl.open()` by `dives.spiking.source`. A pulse
on a channel is one input event on every neuron in the channel's pool; a spike of a pool neuron is a spike
on its channel.

| Brain | What it is | Sensory sites | Up / down |
|---|---|---|---|
| Simulated culture | 4,000 model neurons scattered on a sheet the size of the 8 by 8 array, 80% excitatory, bursting on its own. A new culture for every session seed. | 8 electrodes, one per row, zig-zag over columns 1 and 2 | columns 5 and 6: rows 0, 1, 4, 5 down; rows 2, 3, 6, 7 up (the paper's configuration 3 at this scale) |
| Worm | *C. elegans*, 299 neurons, as spiking neurons (real worm neurons mostly do not spike) | the first eight amphid sensory classes in alphabetical order (ADF, ADL, AFD, ASE, ASG, ASH, ASI, ASJ), left and right together, one class a site | head motor neurons: SMDD and RMDD (dorsal) up, SMDV and RMDV (ventral) down |
| Fly | FlyWire, 138,639 neurons | two, not eight: the four positions on one side of the paddle's centre go to that eye's looming detectors (LPLC2 and LC4) | the steering neuron DNa02: right up, left down |

The worm's and the fly's assignments are arbitrary in one respect each, and it is declared rather than
hidden. The worm has no sense that maps to "where the ball is", so eight sensory classes are taken by a
rule (alphabetical) and their order along the paddle's wall means nothing to the worm. The fly has a left
and a right, so the court is in effect turned on its side for it and it is told only which side of the
paddle the ball is on.

**Two configurations for the worm and the fly.** "Straight" is the table above; "swapped" exchanges up and
down. A brain with wiring of its own may already move towards or away from what it senses (the fly model
steps away from looming in Doom), so one configuration may start above chance and the other below. Learning
is judged within each. The culture is random, so it is run straight only.

**Which connections can change.** As in the Doom dive: the culture's excitatory-to-excitatory connections;
the worm's excitatory chemical connections; for the fly, the excitatory connections on paths of at most
two steps from the looming detectors to DNa02.

## 5. Learning rules and conditions

**The rule for the paper's protocol** is the Doom dive's ordinary spike-timing rule (`brains.STDP`: a
connection strengthens when its sender fires shortly before its receiver and weakens for the reverse
order, slightly more), with synaptic scaling once a second. No reward signal exists in this rule, as none
exists in a dish. Its constants are unchanged from the Doom dive.

**Three fixes carried from the Doom dive's learning run** (Pat, 5 December, recorded on the task):

1. *Exact synaptic scaling.* The Doom run's scaling dropped whatever a connection lost at its ceiling, so a
   neuron's total input could fall and networks went quiet. Here the clipped part is handed to the
   neuron's other inputs (`Plasticity.exact_scaling`, with tests).
2. *A learning-off baseline in the same sessions.* The "frozen" condition below: same session seeds, same
   game, same stimulation, connections fixed.
3. *More than one draw of any random yardstick.* Cortical Labs' random source and the noise paddle are run
   once for every session seed, not once.

The task also asks that the feedback not punish the pathway that carries the sensory signal, as the Doom
run's reward rule did. The paper's protocol has no punishment signal. The reward condition below sends
reward only, never punishment.

**Conditions.** Every condition is a 20-minute session; the brain is new at the start of each.

| Condition | Ball shown | After a hit | After a miss | Connections | Whose |
|---|---|---|---|---|---|
| `stim` | yes | predictable | unpredictable, reset | change | paper (Stimulus) |
| `silent` | yes | nothing | 8.2 s of nothing, reset | change | paper (Silent) |
| `nofb` | yes | nothing | nothing, ball plays on | change | paper (No-feedback) |
| `rest` | no | nothing | 8.2 s of nothing, reset | change | paper (Rest) |
| `frozen` | yes | predictable | unpredictable, reset | fixed | ours |
| `swap` | yes | unpredictable (game held 4 s) | predictable, reset | change | ours, secondary |
| `reward` | yes | one pulse on the simulator's reward channel | 8.2 s of nothing, reset | change, reward-modulated rule | ours, secondary |

`swap` asks whether it matters which outcome gets the predictable stimulus. `reward` asks what a designed
reward rule does (the Doom dive's reward-modulated rule with exact scaling); **the reward channel exists
only in this simulator and a real CL1 has no such input.**

**Players without a brain**, on the same session seeds: a paddle that never moves (`still`); a paddle moved
by two independent Poisson counts of mean one a tick (`noise`, our reading of the paper's in-silico
control); a paddle that follows the ball (`tracker`, the ceiling); and Cortical Labs' own random-spike
source read through the culture's channels (`cl_random`).

**Gain.** One number per brain, fixed before any registered session: the value that makes the paddle's
mean movement over unfrozen ticks 1.1 units a tick (the median in the replay [4]) in `frozen` pilot
sessions on seeds 9000 and up, limited to between 0.25 and 25 units a spike. `cl_random` has no
frozen condition and its pilot was `stim`.

| Brain | Pilot movement at 1 unit a spike (seeds 9000, 9001) | Gain used |
|---|---|---:|
| Culture | 1.674, 1.264 units a tick | 0.75 |
| Worm | 0.0094, 0.0086 | 25 (the limit; the rule asks for 122) |
| Fly (two-minute pilots, seed 9000, straight and swapped) | 0.068, 0.041 | 20 |
| cl_random | 0.183, 0.183 | 6 |

The worm's motor neurons fire about twice a second in all, so its paddle moves in rare 25-unit jumps
and travels about a fifth as far as the replay's. That is a limit of this worm model at the paddle, stated
here before it is scored.

## 6. What was seen before this was written

Unscored pilot sessions on seeds 9000 and 9001, at one unit a spike: the culture and the worm in `stim`,
`frozen`, `rest` and `nofb` at full length; the fly in `frozen` and `stim`, both configurations, for two
minutes; the four no-brain players. An earlier one-minute smoke run on seed 9000. No registered seed has
been run with a brain. `still` and `noise` were run on 40 seeds in an early look that may have included
seeds 1 to 20; they have no brain and nothing to tune.

What the pilots showed, and what was changed because of it:

1. **The paper's measure rises for a paddle that never moves.** Over 200 pilot seeds (9000 to 9199) the
   `still` paddle's rally length went from 0.85 in T1 to 1.13 in T2, a gain of +0.29 (95% interval +0.16
   to +0.42), and its hit rate from 0.465 to 0.521 (+0.056, +0.033 to +0.080). The `noise` paddle: gain
   +0.11 (-0.00 to +0.20), hit rate +0.037 (+0.019 to +0.056). Two causes. A rally is counted where it
   ends, so the short first window gets few long rallies. And in this game a flat serve can be returned
   by a still paddle over and over, some without end, so more of a session's later ticks sit inside long
   rallies whatever the player does (in 20 of the 200 the session ended inside a rally of more than 20
   hits, one of 189); the hit rate, which the first cause does not touch, rises too. The
   paper's media-only control did not rise (0.900 to 0.872), so its game differed from ours in some way
   the sources do not give. Because of this, a rise within a session (L1) is not evidence here; the
   tests that count are the paired ones against the same sessions with learning off (L2, L2h) and
   between conditions. This was found before registration and the words in section 7 were written
   around it.
2. **The culture's play barely changed with learning on.** On seed 9001 `stim` and `frozen` gave the
   same rally lengths (0.45 in T1, 0.63 in T2); on seed 9000, 0.61 to 0.92 against 0.53 to 0.82. Its motor
   channels carry about nine spikes a tick of ongoing activity, so the paddle is driven mostly by noise.
   Nothing was tuned in response. The expectation is a null.
3. **Exact scaling holds.** Summed connection strength at the end of every plastic pilot session equalled
   the start to four decimal places; the culture's connections had moved 2.5% on average and the worm's 18%
   under `stim`. Firing stayed level (the culture's motor spike count under `stim` within 1% of `frozen`).
4. **No stimulation was lost.** Every pulse sent was counted by the source in every pilot session.
5. **Two of the paper's three feedback comparisons pass for a paddle that never moves.** With no
   feedback nothing resets, so the game itself differs: the ball is not re-served and the long flat
   rallies of point 1 do not build up. Over the same 200 pilot seeds the `still` paddle's gain under `stim`
   beat its gain under `nofb` by +0.29 (+0.14 to +0.44), and its hit-rate gain by +0.058 (+0.031 to
   +0.084); `silent` against `nofb` is the same, since a still paddle plays `stim` and `silent`
   identically. The `noise` paddle: hit-rate gain +0.032 (+0.010 to +0.053), rally-length gain +0.07 (-0.05
   to +0.17). So F2 and F3 cannot be read as an effect of feedback on a brain. F1, full feedback against
   silence, compares the same game with and without the stimulation, and is the one that counts.
6. **Time.** A full session takes about 5 minutes for the culture with learning on (under 3 frozen), under
   2 for the worm. The fly's two-minute pilots took 17 to 22 minutes each, so a full
   session is about three hours, and at two sessions at a time its 36 sessions are about two and a half
   days. For that reason the fly gets fewer seeds and no `nofb`, `rest`, `swap` or `reward`.
7. **The fly's paddle leans one way.** In the pilot its right steering neuron fired about four times as
   often as its left (485 spikes against 119 with learning off), so the paddle drifts to one wall: 3 hits
   and 8 misses in two minutes straight, 11 and 4 swapped. Nothing was changed; both configurations are
   registered and the lean is reported.
8. **Gains checked.** Fresh pilot sessions (seeds 9002, 9003) at the gains in section 5 gave movement of
   1.2 to 1.4 units a tick for the culture, 1.1 for `cl_random` and 0.2 to 0.26 for the worm.



## 7. Sessions, measures and decision rules

**Sessions.** Session seed `s` sets the serves, the unpredictable stimulus, and for the culture which
culture it is. Registered seeds are 1 upward; pilots used 9000 upward and are not scored.

| Brain | Configurations | Conditions | Seeds | Sessions |
|---|---|---|---|---:|
| Culture | straight | stim, silent, nofb, rest, frozen, swap, reward | 1 to 20 | 140 |
| Worm | straight, swapped | stim, silent, nofb, rest, frozen, swap, reward | 1 to 12 | 168 |
| Fly | straight, swapped | stim, silent, frozen | 1 to 6 | 36 |
| still, noise | | stim, silent, nofb | 1 to 20 | 120 |
| tracker, cl_random | | stim | 1 to 20 | 40 |

The fly is the slow one (section 6) and gets full feedback, silence and the frozen baseline only: the
three conditions the tests that count need (L1, L2, F1 and their hit-rate versions). If the fly's sessions are not finished when the culture and worm are scored, the culture
and worm are reported first and the fly when it finishes, under these same rules.

**Measures**, per session, by `src/dives/pong/analyse.py`. A rally is assigned to the window in which it
ended; a rally unfinished at the end of the session is dropped. T1 is the first 30,000 ticks, T2 the rest.
Average rally length is the mean number of hits in a window's rallies; aces the share with none; long
rallies the share with three or more. A session's **gain** is its T2 rally length minus its T1 rally
length. For `nofb`, where nothing resets, a rally is still the hits between one miss and the next.

**A second measure, ours, because the paper's is biased (section 6).** The **hit rate** in a window is
hits divided by hits plus misses, each counted in the window where it happened, so a long rally cannot
move its early hits into the later window. A session's **hit-rate gain** is its T2 hit rate minus its T1
hit rate.

**Statistic.** A mean over sessions, with a 95% interval from 10,000 bootstrap resamples of the sessions
(resampling seed 2227). Comparisons between conditions are paired by session seed. "Higher" means the
whole interval is above zero, "lower" that it is below, otherwise "no difference shown". A session with no
finished rally in a window has no gain and is dropped from a comparison; a comparison that loses more than
a fifth of its sessions that way is "not scorable".

**Tests**, for each brain and configuration:

| Test | Statement | Passes when |
|---|---|---|
| L1 | Rally length rises within a session under the paper's protocol | gain under `stim` is higher than zero |
| L2 | The rise needs the connections to change | gain under `stim` minus gain under `frozen` is higher than zero |
| F1 | Full feedback beats silence | gain under `stim` minus gain under `silent` is higher |
| F2 | Full feedback beats no feedback | gain under `stim` minus gain under `nofb` is higher |
| F3 | Silence beats no feedback | gain under `silent` minus gain under `nofb` is higher |

Each of the five is also scored on the hit-rate gain (L1h, L2h, F1h, F2h, F3h; `L1_hit_rate` and so on
in the code).

**Words.** A brain **learns Pong under the paper's protocol** if L1, L2 and L2h all pass: rally
length rose, rose more than with the connections frozen, and the hit rate agrees. L1 alone is not
evidence of anything, since a paddle that never moves passes it in expectation (section 6). It **responds to
the feedback stimulation** if F1 and F1h both pass: the same game, with the stimulation after hits and
misses against without. The paper's full ordering (F1, F2 and F3 all passing) is reported as "the
paper's ordering", beside the same three differences for the `still` and `noise` paddles, and is not
read as an effect on the brain, because a paddle that never moves passes F2 and F3 (section 6). Anything else is reported as what it is: for
instance L1 without L2 is "rally length rose, and rose as much with learning off", which is not learning.

**Also reported, not tests:** each condition's gain against zero; rally length, aces and long rallies in
T1 and T2 for every condition and every no-brain player, beside the paper's Table S2; `stim` against
`frozen` and against `rest` in T2, with Hedges' g beside the paper's (human cells against rest 1.135,
mouse cells 0.817); the secondary conditions (`swap` gain, `swap` against `stim`, `reward` gain, `reward`
against `frozen`); how far the paddle travelled; and how much the connections changed.

**Multiple comparisons.** Up to ten tests on each of five brain-and-configuration groups is up to 50 intervals, with
no correction, so two or three spurious "higher" or "lower" are expected by chance. Single passes are read
with that in mind; the two-test and three-test words above are harder to pass by luck.

## 8. What this cannot show, whatever the result

- Nothing about living neurons. The culture is 4,000 model neurons with one plasticity rule; it has no
  development, no glia, no chemistry, and its "electrodes" are lists of neurons.
- Not that the paper is right or wrong. A software null would say that this rule in these networks does
  not produce the effect; a software pass would say that it can arise from spike-timing plasticity and
  this stimulation, not that it arose that way in the dish.
- Not a test of the paper's explanation (the free-energy principle). `swap` and `silent` bear on whether
  predictability matters in this model only.
- The fly and worm results depend on arbitrary assignments of senses to sites (section 4).
- The game's numbers come from one pilot replay and the timing in the deposited data, not from the paper's
  text.
- A real CL1 run would differ in every one of the departures in section 3.

## 9. Records

`findings/data/sessions.jsonl` holds one row a session with every rally. Per-tick traces (ball, paddle,
spike counts on the up and down channels, site stimulated, hit or miss) are written for every session,
outside git. Sessions with seed 1 also log every spike of every neuron and the changing connections at
the start, every five minutes and the end, for a replay viewer (Pat, 4 December: "Id love to see the game
and neurons in real time"). An adversarial read by another model family follows scoring.

## Amendment A1 (9 December 2026): a second pass, with the paddle put right

Written and pushed after the first pass was scored and read, and before any second-pass session with a
registered seed.

### A1.1 Why

In the first pass a paddle that never moved "improved" by +0.61 hits a rally within a session. Pat,
9 December: "The fact that our control dead paddle has that much noise isn't a good sign for our
experiment design", and, on the offer of a second pass with the game fixed: "That's fine, we want to get
it right. They might even have some code?" They publish no game code. Their own records were already in
this dive's archive, and set beside them (`dives.pong.fidelity`, `findings/data/fidelity.json`) the first
pass's game has 1.2 to 2.6 times the share of rallies of five hits or more that the paper's no-cells
control has, across its players, and 7 to 18 times the share of ten or more. The cause is the paddle. Section 3 moved it by `gain x (up spikes - down spikes)` each tick, a guess
where the paper gives no formula. The replay [4] records the real rule in its last three columns, and
read back it gives every recorded kick and 98% of the paddle's steps to within a hundredth of a unit
(the rest are at walls and serves; A1.6a has the check of the whole game against the replay).

### A1.2 What changes: the game

`Pong(rules=2)` and `Play(rules=2)`; the first pass's game is `rules=1` and is untouched.

- **The paddle has momentum.** Its speed each tick is 0.9 of its speed the tick before, plus that tick's
  kick. It stops dead at a wall, and at a miss, when it is put back to the centre.
- **A kick is sized by how busy the region has been.** Each of the two motor regions (the up channels,
  the down channels) keeps a running rate: 0.999 of itself plus 0.001 of this tick's spike count, starting
  at 0.2. The kick is `0.2 x (up spikes / up rate - down spikes / down rate)`. So a region firing steadily
  at any rate pushes 0.2 units a tick on average, and the two cancel when neither changes. **There is no
  gain to set, for any brain:** section 5's gains are not used.
- **Ours, where the replay is silent:** a running rate is not let below 0.02, so one spike from a region
  gone quiet kicks by ten at most. The replay's regions never went quiet. This will bind for the worm.
- **Ours: how much of a busy brain the paddle hears.** The rule divides by a region's rate, so a region
  firing hundreds of times a second gives kicks too small and too even to move the paddle: in the first
  pilots under these rules (A1.6) the model culture's paddle went 10 units in three seconds where the
  replay's goes 100. The replay's motor regions gave 0.09 spikes a tick each; the model culture's give
  4.4, because each of its "electrodes" is every model neuron nearby and a real electrode hears a few.
  So the paddle hears a share of a brain's motor spikes, each spike kept or dropped by a seeded coin:
  **the share that brings a motor region to 0.09 spikes a tick in learning-off pilot sessions, and never
  more than all of them. Culture: 0.02. Worm, fly and Cortical Labs' random source: all (they fire at or
  under that rate already).** The brain itself, its stimulation and its learning are untouched; the
  session row keeps the true spike counts. This is the one number set from pilots in this pass.
- **The paddle's face is ten units off its wall.** The ball turns there; a ball that has passed the face
  is still returned, from the face, if the paddle comes across it before the wall (the replay has two
  such catches, and after each the ball is next seen two units out from the face).
- **The pause after a miss is 821 ticks** after the tick of the serve, the replay's, where the first pass
  had 820. Kicks during a
  pause are thrown away, as in the replay; the running rates go on.
- **The noise player** draws two Poisson counts of mean 0.09 a tick (the replay's rate) where the first
  pass drew mean one. **The tracker is dropped:** its spikes were sized for the old paddle, and a ceiling
  is not needed for any test.

Not reproduced from the replay, and small: its paddle overshoots a wall for one tick; after some misses its paddle sits a few units off
centre through the pause.

### A1.3 What does not change

Everything else: the court, ball and serve; the sites and place code; the rate code; the predictable
and unpredictable stimulation; the seven conditions; the brains, their channels and their learning
rules and constants (what the paddle hears of them aside); the windows, the two measures, the statistic and its resampling seed; the tests,
the words "learns Pong under the paper's protocol" and "responds to the feedback stimulation", and what
is reported beside them (sections 4, 5 and 7). `dives.pong.analyse` scores this pass with the same code
from its own file, and refuses rows played under the other rules.

### A1.4 Sessions

Fresh seeds, 201 upward (first registered as 101 upward; A1.6a says why they moved). No session of
either pass, pilot or scored, and no test has used them.

| Brain | Configurations | Conditions | Seeds | Sessions |
|---|---|---|---|---:|
| Culture | straight | stim, silent, nofb, rest, frozen, swap, reward | 201 to 220 | 140 |
| Worm | straight, swapped | stim, silent, nofb, rest, frozen, swap, reward | 201 to 212 | 168 |
| Fly | straight, swapped | stim, silent, frozen | 201 to 206 | 36 |
| still, noise | | stim, silent, nofb | 201 to 220 | 120 |
| cl_random | | stim | 201 to 220 | 20 |

Rows go to `findings/data/sessions_pass2.jsonl`, the summary to `summary_pass2.json`, charts to
`findings/charts/pass2/`. Every session writes its per-tick trace. The fly runs as its own job and, as
before, the culture and worm are reported first if it has not finished. The viewer's recordings and the
five-minute connection snapshots are made by playing seed 201 again after scoring, as the first pass
ended up doing, and checked against the scored rows where the recording does not disturb the session.

### A1.5 A check on the game before any brain plays

The first pass skipped this. The no-brain sessions are played first. **The game is taken to match the
paper's if, in the 20 registered `noise` sessions under `stim`, the share of rallies with five hits or
more is between 0.8% and 2.5%** (the paper's no-cells control: 1.6%; the first pass's noise paddle:
2.6%) **and their gain is neither "higher" nor "lower" than zero.** If either fails, no brain session is
played under this amendment and the failure is reported. The runner enforces it: under these rules it
will not start a brain on a registered seed until those 20 sessions are in the file and pass
(`analyse.game_check`), and it will not add to a file holding sessions played under the other rules.

### A1.6 What had been seen when this was written

- All of the first pass (the read-out).
- The paper's deposited rallies and the pilot replay, in full; the rule in A1.2 was read from the replay
  and nothing in it was fitted to how any player scores.
- 200 unscored no-brain sessions under these rules on seeds 9000 to 9199, each of `still` and `noise`
  under `stim` and `nofb`. `noise` under `stim`: 13,903 rallies, 56.2% with no hits, 1.56% with five or
  more, 0.04% with ten or more, longest 13; rally length 0.78 in T1 and 0.78 in T2, gain +0.01 (-0.04 to
  +0.05). The paper's no-cells control: 56.0%, 1.57%, 0.07%, longest 12. `noise` under `nofb`: gain +0.00
  (-0.03 to +0.04). So F2 and F3 no longer pass for a noise paddle.
- **A paddle that never moves still rises** (+0.30, +0.17 to +0.45, over the same 200 seeds; +0.65 on
  the first pass's 20 seeds, where the first pass's game gave +0.61), because no paddle rule touches a
  paddle that gets no spikes and it is not swept off its spot. The new rule does not remove that drift;
  it removes it from players that move. No living dish is such a player, but the first pass's worm nearly was.
  So section 7's reading holds here too: L1 alone is not evidence, and a brain whose paddle hardly moves
  is reported as that.
- Unscored brain sessions under these rules on seeds 9000 and 9001, full length, `stim`, `frozen` and
  `silent`. No pulse was lost in any.
  - *Culture, hearing every spike:* the paddle stayed within about 150 units all session (step sd 0.9,
    10 to 13 units in three seconds) and two of six sessions had a rally of 20 or more. That is the
    first pass's parked paddle again, and is why the hearing share above was added.
  - *Culture, hearing 0.02:* step sd 4.0 to 4.4, 71 to 86 units in three seconds, 4% of ticks at a wall,
    the whole wall used, longest rally 8 (the replay: 4.15, 100, 3% to 7%). Rally length T1 to T2 in the
    six sessions: 1.50 to 0.56, 0.40 to 0.82, 0.82 to 0.54, 0.82 to 0.81, 0.67 to 0.64, 0.80 to 0.88.
    `stim` against `frozen` on two seeds says nothing and nothing was set from it.
  - *Cortical Labs' random source:* step sd 3.6 to 4.1, 67 to 76 units in three seconds, longest rally 6.
  - *Worm:* each motor side fired about 2,300 times a session under `stim` (0.02 a tick, at the floor),
    its paddle moved in rare kicks (0 units in a typical three seconds, range about 90 to 340 over a
    session), longest rally 6. With silence after a miss it fired 70 to 83 times a side, always both
    sides together, and the paddle did not move: a still paddle, as in the first pass. The expectation
    for the worm is unchanged: it barely plays.
  - *Fly:* a two-minute pilot (seed 9000, both configurations, `stim`) was playing when this was
    pushed. No setting depends on it; the fly's steering neurons fired under 0.09 a tick in the first
    pass's pilot, so it is heard in full.

### A1.6a Changed after three reads of this amendment, before any registered session

Another model family read this amendment and its code three times before anything was scored (the read-out
will list what it found). Because of those reads:

- **The game's tick was put in the replay's order,** and checked by playing the game through the whole
  replay (`fidelity.game_fit`): set to the record at the start of each rally and given the recorded
  kicks, over the 60,797 ticks of 70 rallies (all but the session's first, which has no pause before it) it has the ball's distance along the court where the
  record has it on every tick, its sideways position within a hundredth of a unit on 98.8% of them, the
  paddle within a twentieth of a unit on 99%, and all 70 rallies ending on the record's tick with the
  record's hits. Serves and pauses are not played through in that check; the pause is measured
  separately (822 ticks from the serve's tick to the ball's next move, in the record and in the game). A hit or a miss is
  judged after the ball moves and shows on the next tick; a late catch leaves from the face (the first
  draft mirrored it about the face); at a side wall the ball turns from where it stands, up to two units
  out, where the first pass mirrored it; after a miss the ball is served, moves once, and the pause begins;
  the paddle loses its speed when it lands exactly on a wall, not only when it would have passed it.
- **The runner enforces A1.5**, cannot be got round by shortening a session, and will not write a session
  into a file beside sessions played under the other rules.
- **The registered seeds were moved from 101 upward to 201 upward.** A test written for the A1.5 check
  played the `noise` sessions of seeds 101 to 120 and asserted that they pass, so those sessions had been
  seen, by the test and by the reviewer who ran it. No brain was played on them. Tests now use pilot
  seeds and made-up sessions, and assert only that the registered seeds are 201 to 220.

The 200 no-brain pilot sessions in A1.6 were played before these changes. Played again under the final
game they gave, for `noise` under `stim`: 13,851 rallies, 56.1% with no hits, 1.62% with five or more,
0.06% with ten or more, longest 13, gain +0.03 (-0.02 to +0.07); under `nofb`, gain -0.01 (-0.04 to
+0.02). `still` under `stim`: +0.30 (+0.17 to +0.45), as before. The brain pilots were not played again:
the changes move a hit or a miss by a tick and touch nothing the hearing share was set from.

### A1.7 How the two passes are read together

The second pass is the dive's answer, because its game is the one the paper's dish played as far as the
public records show. The first pass stays in the record as run. Asking twice gives chance two goes: a
"learns" in the second pass after a "no" in the first is a result in a different game, to be read with
the first beside it, and section 7's note on the number of tests applies across both.

### A1.8 The fly's sessions as run (11 December 2026)

Written after they were scored. The fly's 36 registered sessions finished on 11 December and were added
to `sessions_pass2.jsonl`; the culture's, the worm's and the no-brain players' figures did not change.
One departure from how the job was started: on 10 December at 07:41 it was restarted to play seven
sessions at a time, not two. Sessions on file were kept; those in progress were played again from the
start. Nothing registered changed. Added after scoring and exploratory: `dives.pong.fly_track`, which
reads from the traces whether the paddle follows the ball.

## Amendment A2 (9 December 2026): a confirming run for one finding of the exploration

Written and pushed before any of its sessions was played. It does not touch the two registered passes or
their answer.

### A2.1 Why

After the second pass Pat asked for "a few rounds of improvement hypothesis testing (mostly playing around
with the input/output/learning space)". Six rounds on pilot seeds ([findings/exploration.md](findings/exploration.md))
found a worm wiring that plays by reflex and gets better with experience, and that the improvement came as
well from stimulation on a clock unrelated to the game as from the paper's feedback. Those rounds chose
their variants after seeing earlier rounds. This run plays the finding once more on seeds nothing has
used, with the predictions and the code that judges them fixed first.

### A2.2 What is played

Through the exploration harness (`dives.pong.explore`), which steps the worm model directly against the
second pass's game, without Cortical Labs' simulator in the loop; a pulse lands one tick after the game
asks for it. So this confirms the finding **in that harness**, not through the registered runner.

- **Two wirings**, as rounds four to six played them (`explore_rounds.confirm`): `dv_fast`, the ball's
  position pulsed once into the dorsal and ventral head sensors on the side each drives (IL1D, OLQV, CEPD
  for "down"; IL1V, CEPV, OLQD for "up"; ASJ for the two middle sites), head motor neurons as registered,
  the timing rule at three times the registered rate (0.0003); and `dv_crossed_fast`, the same with the
  two sides' sensors exchanged.
- **Four conditions**, each with learning on and with a learning-off twin on the same seed under the same
  condition: `stim` (the paper's feedback); `yoked` (the game answers nothing; the same two kinds of
  stimulation come on a clock of the seed's own); `yoked_nofb` (the same, and the game has no reset after a
  miss, so the ball's own pulses do not pause either and nothing the worm receives marks a miss); `silent`.
- **Seeds 9700 to 9719**, twenty a cell, 320 sessions of twenty minutes. No session has been played on
  these seeds by anything.

### A2.3 Predictions

The measure is the share of balls returned over the whole session, hits over hits plus misses. Intervals
are the dive's 95% bootstrap intervals over seeds, paired by seed. For `dv_fast`:

1. `stim`: learning on is above its twin (interval above zero).
2. `yoked`: learning on is above its twin (interval above zero).
3. `yoked_nofb`: learning on is above its twin (interval above zero).
4. `silent`: learning on is within five points of its twin (interval inside -0.05 to +0.05).
5. Yoked is as good as the paper's feedback: with learning on, `yoked` minus `stim` has its interval above
   -0.05.

For `dv_crossed_fast` under `stim`:

6. Learning does not mend it: it returns under half the balls with learning on, and learning on is less
   than ten points above its twin (interval below +0.10).

**Confirmed** means all six hold; `explore.confirm` computes it and refuses any set of rows but exactly
these 320. If any fails, the read-out says which and the exploration's account is corrected.

### A2.4 What it can and cannot show

If confirmed: in this model, on this wiring, experience-dependent improvement needs added stimulation,
does not need that stimulation to depend on the game, and does not repair a reversed reflex in a
twenty-minute session. It does not show that no cue about outcome is used in any way (under `yoked` the
ball's own pulses still pause after a miss; `yoked_nofb` removes that), it does not establish which
connections carry the change, and it says nothing about living neurons, real worms or the paper's cultures.

### A2.5 What had been seen

Rounds one to six of the exploration, all on seeds 9400 to 9511, including these two wirings under `stim`,
`yoked` and `silent` (rounds four and five, twelve seeds) and `dv_fast` under `yoked_nofb` (round six,
twelve seeds); a cross-family read of the harness, whose four findings (the yoked control's remaining cue,
resume keys, the yoked pulse count, weak tests) were answered before this was written. Round three (the
culture) was still running and plays no part here.

### A2.6 Corrections after the run was scored (same day)

A second cross-family read, after the sessions were played and scored (all six predictions held;
[findings/exploration.md](findings/exploration.md)), found:

- **A2.2 overstates `yoked_nofb`.** "Nothing the worm receives marks a miss" is wrong. The pause is
  gone, but the game restarts the rhythm of the ball's pulses on every miss (`session.Play` clears its
  carry), which shifts the pulses that follow, and a missed ball's path differs from a returned one's.
  The condition removes the pause after a miss, not every cue;
  A2.4's scope stands and the write-up says this. The text of A2.2 is left as registered.
- **The scorer checked less than A2.3 says.** `explore.confirm` checked which sessions it was given by
  wiring name, condition and seed, not that each was played under the registered wiring definition, for
  twenty minutes, under the second pass's rules; and it compared the crossed worm's returned share with
  one half, and the intervals with their cutoffs, after rounding to four places. It now refuses rows that
  fail those checks or hear any share of motor spikes but the 1.0 these wirings were played at, and
  decides on unrounded numbers. The stored rows pass the new checks and the verdict is unchanged, number for number.

## Sources

Full entries, licences and quotes are in `sources.yaml`.

1. Kagan et al., "In vitro neurons learn and exhibit sentience when embodied in a simulated game-world",
   *Neuron* 110, 3952 (2022), with its supplement.
2. Cortical Labs, `cl-sdk` 1.0.0, the CL1 simulator and API.
3. Kagan et al., deposited data and analysis code, OSF.
4. Cortical Labs, SpikeStream: a browser visualiser with the replay of one pilot session.
5. Balci et al., "A response to claims of emergent intelligence and sentience in a dish", *Neuron* 111, 604
   (2023), and the authors' reply.
6. OpenWorm, c302: the cell-body position of each worm neuron and the table of its neuromuscular
   junctions. Added after registration, on 9 December, and used only to draw and bend the worm in the
   replay viewer; no session or score depends on it.
