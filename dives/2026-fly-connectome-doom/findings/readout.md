# Fly connectome behind the Cortical Labs API, playing Doom: read-out

**Newest first: a fourth run (the third learning pass, finished 10 December) is the first in which anything
passed the test for learning. It has its own section, straight after the short answer; its figures come
from `summary_pass3.json` and `pass3_beside.json` (36,160 games in `episodes_pass3.jsonl.gz`).**

Three earlier runs. The first two were on 4 December 2026: the first asked whether a model of the fly's wiring can
play; the second added brains whose connections change, to ask whether anything learns. The third, on
8 December, replayed the first run's arms after two rules of the model were corrected to the published ones
(README amendment 6); its figures come from `summary_published.json`, `probe_published.json` and
`rerun_vs_first_run.json` (450 episodes in `episodes_published.jsonl`). The third run was played twice
(amendment 7, item 8); its figures are the second playing's, and where the two differ both are given. Design, sources and decision rules are
in the dive's [README](../README.md); numbers in square brackets are its source list. First-run figures come
from `findings/data/summary.json`, `probe.json` and `exploratory.json` (450 episodes in `episodes.jsonl`);
second-run figures from `summary_learning.json` (3,880 episodes in `episodes_learning.jsonl`: 3,220 registered
or replayed, 660 exploratory after the review), written by
`dives.fly_doom.analyse_learning`.

**Everything here is a simulation. No living neurons, no CL1, no Cortical Labs account and no spend.**

## The short answer

**It plays a little. In the first three runs nothing was shown to learn. In the fourth, two of the three
brains passed the test for learning under one of the two ways of training, and what they learned is
modest.**

- **The fourth run (10 December): the worm model and the simulated culture learned to survive longer under
  the DishBrain way of training, by the rules written before the run.** The worm went from 194 tics with
  learning off to 229 trained; the culture from 256 to 284, a pass that holds for its two replicates
  pooled and for neither alone. The fly model rose over training too and
  missed the second half of the test by a hair. Reward training again switched brains off. The trained
  worm ends level with a stream of random spikes, and every brain is still far below the software reflex
  (367). It is one pass and has not been repeated. The next section has it.

**The bullets below are the first three runs'.**

- **Read this first: the model in the first two runs was not quite the published one.** A review on
  8 December found that it kept synaptic input arriving while a neuron was refractory, where the published
  model discards it, and (already known) put input events on the wrong variable. Both were corrected and the
  first run's arms played again. **On the published rules the fly model survives 245 tics against 195 for
  random steps** (+50, interval +22 to +81), the software reflex 367, and Cortical Labs' random source 210
  on one playing and 226 on another. The registered tests give the same verdicts as before, with smaller
  margins. The next section has it; the
  figures in the bullets below are the first two runs', on the earlier rules.
- **Nobody should expect this to play Doom as a person does.** The brain is handed a left or right warning,
  not the screen, and can only step sideways. The level tests whether that warning gets through a network
  with its side intact. The software reflex shows what the warning is worth with nothing in the way; a brain
  can at best match it here. Whether a brain *learns* needs a different test (the DishBrain Pong measure:
  improvement within a session), which is not in this read-out.

- With a software eye that has already worked out which side a fireball is growing on, a spiking model of
  the fly connectome carries that left or right label to the steering neuron DNa02 on the opposite side, and
  a hand-chosen decoder turns that into a step away. It survives **269 tics (7.7 seconds) on average against
  195 for random steps**, over the same 50 games.
- The same looming signal used directly, with no neurons, survives **378 tics**. Passing it through the fly
  model loses 109 tics.
- **Cortical Labs' own random source**, which ignores the game entirely, survived **257 tics** in the first
  run. The fly model is not shown to beat that draw (+13 tics, interval −24 to +52). The second run replayed
  the source five more times and it averaged 228 over six draws; against that the fly model is ahead by about
  40 tics (exploratory, below).
- In the first run nothing could learn: the model's connections never change.
- **The second run switched learning on, and by the rules written beforehand nothing learned.** Three
  simulated brains (the fly model, a worm's wiring run as spiking neurons, and a simulated dish culture)
  were each trained two ways. None survived longer as training went on. See the next section.
- No living neurons, no CL1, no account and no spend were involved.

![Survival by arm](charts/survival_by_arm.png)

## Fourth run: the third learning pass (finished 10 December)

Registered in README amendment 8 (with its restart, A8.7) before any of its games on a scored seed; what
happened while it ran is amendment 9. Three simulated brains (the fly model, a worm's wiring run as spiking
neurons, and a simulated dish culture) and a random 299-neuron network, each trained two ways: with reward
and punishment pulses, and by the DishBrain protocol (a predictable burst after a good stretch, four
seconds of random stimulation after a hit). Against the second run it has exact synaptic scaling,
punishment that spares the connections carrying the warning, sixteen times the training (480 games for
each fly arm, 960 for each replicate of the others), a learning-off twin playing the same training games,
and five draws of the random yardstick. Scored once, by `dives.fly_doom.analyse_pass3`, which was written
and tested before the run, on the finished file of 36,160 games.

**Everything here is a simulated network. The "culture" is not a culture. No living neurons, no CL1, no
Cortical Labs account and no spend.**

### What the registered tests say

"Learns to survive longer" needed two things together: survival rising over training against the same
brain with learning off playing the same games (L1), and the trained brain beating the learning-off brain
on the 50 scored games (L2). Differences are in tics, with 95% intervals; 35 tics is one second.

| Trained brain | L1: rise over training | L2: against learning off | L3: against sides scrambled | L4: against the random source |
|---|---|---|---|---|
| Fly, reward | −63.4 (−85.5 to −41.1), falls | −90.4 (−124.9 to −60.0), lower | +5.2 (−5.5 to +16.2), no difference shown | −59.0 (−71.2 to −47.3), lower |
| Fly, DishBrain | +52.0 (+28.3 to +75.5), rises | +25.6 (+0.0 to +53.4), no difference shown | +79.5 (+53.0 to +108.1), higher | +57.0 (+26.7 to +89.8), higher |
| Worm, reward | −4.6 (−11.9 to +2.9), no change shown | −46.1 (−64.4 to −29.7), lower | +0.0 (+0.0 to +0.0), no difference shown | −70.8 (−82.4 to −59.8), lower |
| Worm, DishBrain | +27.8 (+18.3 to +37.5), rises | +35.1 (+15.0 to +57.0), higher | +36.8 (+11.0 to +63.9), higher | +10.5 (−11.0 to +34.3), no difference shown |
| Culture, reward | −0.8 (−10.8 to +9.3), no change shown | +0.5 (−17.0 to +17.1), no difference shown | not run | +38.4 (+18.5 to +58.0), higher |
| Culture, DishBrain | +16.4 (+6.4 to +26.0), rises | +27.1 (+8.0 to +46.4), higher | not run | +65.0 (+44.1 to +86.6), higher |
| Random network, reward | −0.4 (−8.9 to +8.0), no change shown | +1.8 (−16.3 to +19.9), no difference shown | not run | −21.6 (−34.0 to −8.9), lower |
| Random network, DishBrain | −59.0 (−68.0 to −50.0), falls | −12.5 (−20.9 to −4.4), lower | not run | −36.0 (−51.4 to −21.1), lower |

- **Worm, DishBrain protocol: passes.** It rose over training and beat the untrained worm by 35 tics
  (one second). Each of its two trained replicates passes both halves on its own. It also beat its
  sides-scrambled twins trained the same way (L3), which is the registered condition for saying the real
  wiring is why. That rests on one of the two twins: see "One brain at a time" before repeating it.
- **Culture, DishBrain protocol: passes pooled, as registered. Neither culture passes both halves alone.**
  Pooled, it rose over training and beat the untrained culture by 27 tics. Taken singly, one replicate
  clears the first half only and the other the second half only, and the two untrained cultures already
  differ from each other by 22 tics. It has no scrambled twin, so nothing is said about its wiring.
- **Fly, DishBrain protocol: does not pass, narrowly.** It rose over training (+52 tics against its
  learning-off twin, the largest rise of any arm) and scored 26 tics above the untrained fly, but the
  interval for that second comparison runs from 0.0 to +53.4 and the rule needs it to clear zero. That
  low end is within the resampling's own noise of zero on either side, so this is a coin's edge and the
  verdict is the one the registered resampling gave. Resampling the five scoring sessions instead of the
  50 games, which is reported beside the test and is not the test, gives +0.9 to +54.6. On 19 of the 50
  games the trained and untrained fly survived exactly as long; the mean is carried by a few long games.
  By the rule written beforehand the fly did not learn.
- **Reward training did harm again.** The reward-trained worm never stepped once in its 100 scored games
  and scores exactly what standing still scores (147.6). The reward-trained fly stepped on 1.5% of tics and
  lost 90 tics against the untrained fly. Sparing the warning's pathway from punishment did not fix it.
- **The random network did not learn either way**, and got worse under the DishBrain protocol. So the
  protocol does not raise survival in any network it is given. The trained worm beat the trained random
  network under the DishBrain protocol (+46.4, interval +22.4 to +71.5) and lost to it under reward
  (−49.2, −62.7 to −36.0).
- **Against the random source (L4), training is not what puts the fly and the culture ahead.** The
  untrained fly (+31.4, interval +1.9 to +65.2) and the untrained culture (+37.9, +19.2 to +56.3) already
  beat it. The untrained worm is below it (−24.6, −39.0 to −8.0) and the trained worm level with it.
- **Nothing came near the software reflex (L5).** DishBrain-trained culture −83.4 (−125.0 to −44.4), fly
  −91.4 (−133.0 to −48.6), worm −138.0 (−179.2 to −97.6).
- **Silent read-outs.** Reward-trained worm: all 100 scored games. Reward-trained fly: 35 of 50.
  Reward-trained random network: 21 of 100.
  Reward-trained scrambled twins: fly 33 of 50, worm all 100. No DishBrain-trained brain had a silent game.
- **L2 with scoring sessions resampled** (beside the test): worm +19.4 to +51.0, culture +6.9 to +46.3.

Three brains by two ways of training by up to five rules is 28 intervals, each at 95%, with no
correction. One or two would be expected to clear zero by chance. The two passes each needed two
intervals to clear it on the same arm.

![Survival by arm, third learning pass](charts/pass3_survival.png)

### What each arm did

Reported beside the tests; not tests. "Tics stepped" is the share of tics survived on which the brain
stepped at all. The next two columns come from the per-tic record of the scored games: on the tics where
the eye gave a warning (where the software reflex would step), how often the brain stepped the same way
as the reflex, and how often the other way. "Aim" is the share of its warned steps that went the reflex's
way: 50% is no aim at all. (The reflex's own row is 95% and not 100% because the record keeps the eye's
signal to three decimal places.) Where the player stands changes which side warnings come from, so these
shares are descriptions of what happened in each arm's own games and are not a controlled comparison.

| Arm | Mean tics | Each replicate | Tics stepped | Warned tics: stepped away | stepped toward | Aim |
|---|---:|---|---:|---:|---:|---:|
| Fly, learning off | 249.8 | 249.8 | 14% | 33% | 4% | 89% |
| Fly, reward | 159.4 | 159.4 | 1% | 6% | 0% | 100% |
| Fly, DishBrain | 275.5 | 275.5 | 21% | 47% | 6% | 88% |
| Fly, sides scrambled, reward | 154.2 | 154.2 | 1% | 6% | 1% | 91% |
| Fly, sides scrambled, DishBrain | 196.0 | 196.0 | 11% | 36% | 10% | 79% |
| Worm, learning off | 193.8 | 193.8 | 10% | 29% | 9% | 76% |
| Worm, reward | 147.6 | 147.6, 147.6 | 0% | 0% | 0% | none |
| Worm, DishBrain | 228.9 | 224.2, 233.6 | 21% | 41% | 23% | 64% |
| Worm, sides scrambled, reward | 147.6 | 147.6, 147.6 | 0% | 0% | 0% | none |
| Worm, sides scrambled, DishBrain | 192.1 | 179.3, 204.9 | 18% | 33% | 29% | 53% |
| Culture, learning off | 256.3 | 245.4, 267.3 | 91% | 40% | 51% | 44% |
| Culture, reward | 256.8 | 247.7, 265.9 | 88% | 40% | 49% | 45% |
| Culture, DishBrain | 283.5 | 259.8, 307.1 | 86% | 42% | 44% | 49% |
| Random network, learning off | 195.0 | 222.2, 167.8 | 85% | 36% | 54% | 40% |
| Random network, reward | 196.8 | 218.6, 175.0 | 15% | 40% | 14% | 75% |
| Random network, DishBrain | 182.5 | 193.2, 171.7 | 90% | 37% | 57% | 40% |
| Cortical Labs random source | 218.4 | 222.9, 215.5, 231.7, 213.3, 208.7 | 23% | 13% | 12% | 51% |
| Software reflex, no neurons | 366.9 | 366.9 | 35% | 95% | 0% | 100% |

### One brain at a time (exploratory)

The registered tests pool an arm's two trained replicates. Here each trained brain is taken alone: L1 on
its own training games, L2 against the untrained brain of the same replicate (the worm has one untrained
brain), L3 against each of the two scrambled twins. An arm trained once (the fly) is in the tables above.

| Trained brain | Replicate | L1: rise over training | L2: against learning off | L3: against each scrambled twin | Steps left, right | Aim |
|---|---|---|---|---|---|---:|
| Worm, reward | 1 | +2.1 (−8.3 to +12.2), no change shown | −46.1 (−64.4 to −29.7), lower | +0.0 (+0.0 to +0.0), no difference shown; +0.0 (+0.0 to +0.0), no difference shown | 0, 0 | none |
| Worm, reward | 2 | −11.2 (−21.6 to −0.6), falls | −46.1 (−64.4 to −29.7), lower | +0.0 (+0.0 to +0.0), no difference shown; +0.0 (+0.0 to +0.0), no difference shown | 0, 0 | none |
| Worm, DishBrain | 1 | +17.3 (+4.3 to +30.4), rises | +30.4 (+9.0 to +53.5), higher | +44.9 (+18.2 to +73.7), higher; +19.2 (−7.1 to +47.3), no difference shown | 134, 2,286 | 66% |
| Worm, DishBrain | 2 | +38.4 (+24.1 to +52.9), rises | +39.8 (+17.0 to +64.0), higher | +54.3 (+24.0 to +85.8), higher; +28.6 (−1.7 to +58.7), no difference shown | 449, 1,893 | 62% |
| Worm, sides scrambled, reward | 1 | +1.1 (−6.1 to +8.3), no change shown | not run | not run | 0, 0 | none |
| Worm, sides scrambled, reward | 2 | −5.4 (−13.1 to +2.3), no change shown | not run | not run | 0, 0 | none |
| Worm, sides scrambled, DishBrain | 1 | +39.3 (+29.7 to +49.2), rises | not run | not run | 483, 1,358 | 44% |
| Worm, sides scrambled, DishBrain | 2 | −10.8 (−18.9 to −2.8), falls | not run | not run | 1,334, 241 | 63% |
| Culture, reward | 1 | +3.6 (−7.3 to +14.5), no change shown | +2.3 (−17.6 to +20.8), no difference shown | not run | 7,338, 3,801 | 44% |
| Culture, reward | 2 | −5.2 (−22.2 to +11.6), no change shown | −1.4 (−30.3 to +25.7), no difference shown | not run | 7,317, 4,250 | 46% |
| Culture, DishBrain | 1 | +18.5 (+9.1 to +28.2), rises | +14.4 (−7.1 to +35.3), no difference shown | not run | 7,636, 3,653 | 46% |
| Culture, DishBrain | 2 | +14.3 (−3.0 to +31.8), no change shown | +39.8 (+5.3 to +74.4), higher | not run | 7,885, 5,245 | 51% |
| Random network, reward | 1 | −6.5 (−20.7 to +7.9), no change shown | −3.6 (−30.4 to +24.0), no difference shown | not run | 2,432, 0 | 72% |
| Random network, reward | 2 | +5.7 (−3.4 to +15.3), no change shown | +7.2 (−9.5 to +24.8), no difference shown | not run | 0, 456 | 87% |
| Random network, DishBrain | 1 | −21.7 (−31.4 to −12.0), falls | −29.0 (−44.3 to −14.7), lower | not run | 7,444, 965 | 42% |
| Random network, DishBrain | 2 | −96.2 (−108.4 to −84.2), falls | +3.9 (−0.2 to +10.5), no difference shown | not run | 9, 7,985 | 36% |

### What the learning looks like (exploratory)

- **The trained worm steps twice as often, and its aim got worse.** Untrained, it stepped on 10% of tics;
  trained, 21%. Its aim fell from 76% to 64%. It hardly ever steps without a warning (176 of 15,641
  unwarned tics). Most of its steps are to the right, before training (965 right, 26 left) and after
  (4,179 right, 583 left). So what it gained is closer to "move when something is coming" than "move away
  from it". That is still a change produced by training that lengthens survival, which is what the test
  asked.
- **"Its real wiring is why" rests on one scrambled twin.** Against the first scrambled twin both trained
  worms are clearly ahead; against the second neither is shown to be (+19.2, interval −7.1 to +47.3, and
  +28.6, −1.7 to +58.7). The two scrambled twins went opposite ways: one rose over training and one fell,
  one steps mostly right and the other mostly left, and the second's aim (63%) matches the trained real
  worms'. Two scrambles is too few to say what real wiring adds.
- **The trained worm is level with random spikes.** 229 against 218 for Cortical Labs' random source
  (+10.5, interval −11.0 to +34.3). Training lifted it from below a random stream to level with one.
- **The trained fly steps more on warnings, with its aim unchanged** (89% untrained, 88% trained). It
  stepped away on 33% of warned tics untrained and 47% trained, and toward on 4% then 6%. It did not pass
  the test.
- **The culture steps on nearly every tic, with aim below a coin's.** 44% untrained, 49% after DishBrain
  training. Whatever lifts its survival, it is not stepping the right way more often than the wrong way.
- **The culture's input pathway was mostly worn away, and it still scored higher.** After DishBrain
  training the summed strength on the connections out of its stimulated neurons was a quarter or less of
  where it started. The worm's doubled.

| Trained brain | Summed strength out of the stimulated neurons, end / start | Plastic connections ended at zero | at the ceiling |
|---|---|---|---|
| Fly, reward | 1.00 | 0.1% | 0.0% |
| Fly, DishBrain | 1.00 | 0.0% | 0.0% |
| Worm, reward | 2.70, 2.70 | 6.3%, 6.7% | 3.2%, 3.5% |
| Worm, DishBrain | 2.11, 2.08 | 2.3%, 2.6% | 1.2%, 1.4% |
| Culture, reward | 2.94, 2.98 | 1.9%, 0.6% | 2.1%, 1.5% |
| Culture, DishBrain | 0.24, 0.15 | 7.4%, 8.6% | 0.2%, 0.5% |
| Random network, reward | 2.84, 2.73 | 3.1%, 3.0% | 1.9%, 2.8% |
| Random network, DishBrain | 1.03, 1.69 | 5.1%, 5.2% | 3.0%, 5.1% |

### What this run does not show

- **That the result repeats.** It is one pass, under one rule chosen with hindsight about the second run
  (A8.6). It needs repeating on fresh seeds before it means much.
- **That any brain learned where the fireball is.** The registered test is survival. No
  DishBrain-trained brain's aim improved by more than a few points, and the worm's fell. (Two
  reward-trained brains show a higher aim, the fly and the random network, because they nearly stopped
  stepping: each takes a few steps, one way.)
- **That the culture result is more than one brain's.** With two replicates, a pooled pass that neither
  replicate carries alone is thin.
- **That the worm's or fly's real wiring is what learns.** Only connections on short paths between the
  stimulated neurons and the read-out are plastic, the decoder is hand-chosen, and the eye has already
  worked out the side.
- **Anything about living neurons, a CL1, or the DishBrain experiment itself.** The protocol here is a
  software copy of its feedback rule, run on model neurons.
- **A cross-family review.** A8.5 promised an adversarial read by another model family after scoring.
  Codex is unavailable until 15 December; the read before merging was by a fresh Claude reviewer, and the
  cross-family read is still owed.

### How it was run, and what departed from the plan

- One job, 9 December 10:09 to 10 December 18:46 (AEDT), from the registered commit. It ends itself and
  the scoring refuses a file that is not exactly the registered games.
- **One departure.** On 10 December at 07:43 the job was stopped and restarted to run five simulator
  sessions at a time, where A8.5 says two, to finish sooner. 16,600 training games were on file and the
  culture's DishBrain training was in progress (about two thirds through); it resumed from the last
  saves, as designed. So most training ran two at a time, and the last third of the culture's DishBrain
  training (the last arm to train), every learning-off twin's games and every scored game ran five at a
  time. No rule, seed, arm, budget or line of code changed, and no scored game of any arm had been
  played. Amendment 4 showed a session gives identical rows whatever the machine's load, so the number
  of sessions at once should change nothing; that was not checked again for this run. For the culture
  the restart falls close to the line between the middle and last thirds of training; its gap over
  its twin was already open in the middle third.
- The per-tic records of the scored games (3 MB) are kept with the run's records, not in git; the
  figures drawn from them are in `pass3_beside.json`.

## Third run: the first run's arms on the published rules (8 December)

Registered in README amendment 6, which was committed and pushed before any of these games was played. Same
nine arms, same 50 seeds, same eye, channel map, decoder, statistic and decision rules as the first run. Two
rules of the spiking model changed, to what the published model does: input reaching a refractory neuron is
discarded, and an input event lands on the membrane voltage. The first run's rows and verdicts are kept as
they were, as results of the earlier rules.

**It was played twice.** A review of the corrected code found that a network skipped forward while idle
could stay refractory and drop its next input (amendment 7, item 8). That was fixed and all 450 games were
played again. Every game of every fly-model arm, and of the three arms with no simulator, came out
identical, row for row: the fault did not touch this run. Only Cortical Labs' random source differs, because
it is a new stream of random spikes each time it is opened: 226.4 the first time, 209.8 the second. The
table and tests below are the second playing's; the first playing's rows are kept in
`episodes_published_before_idle_fix.jsonl`.

| Arm | First run, mean tics | Third run, mean tics | Third minus first, seed by seed (exploratory) |
|---|---:|---:|---|
| Software reflex, no neurons | 378.4 | 366.9 | −11.6 (−29.2 to +0.8), identical on 46 of 50 |
| Fly model, four-type decoder | 298.6 | 289.8 | −8.8 (−41.6 to +27.2) |
| Fly model | 269.4 | 245.1 | −24.3 (−46.9 to −2.8): lower |
| Cortical Labs random source | 256.5 | 209.8 (first playing: 226.4) | −46.7 (−72.1 to −21.8): lower; a fresh random stream each time |
| Random steps | 194.7 | 194.7 | identical on 50 of 50 |
| Fly model, sides scrambled | 172.9 | 183.0 | +10.1 (+3.0 to +18.5): higher |
| Fly model, left and right swapped | 173.5 | 176.6 | +3.1 (−9.7 to +19.5) |
| Fly model, wiring shuffled | 147.6 | 147.6 | identical on 50 of 50 |
| Never moves | 147.6 | 147.6 | identical on 50 of 50 |

![Survival by arm, third run](charts/published/survival_by_arm.png)

**The registered tests, scored on the third run's rows.**

| Test | Mean difference, tics | 95% interval | Verdict | First run |
|---|---:|---:|---|---|
| H1: fly model − random steps | +50.4 | +22.1 to +80.8 | higher | +74.7, higher |
| H2: fly model − wiring shuffled | +97.5 | +70.4 to +126.3 | higher | +121.7, higher |
| H3: fly model − left and right swapped | +68.5 | +44.5 to +93.9 | higher | +95.9, higher |
| Secondary: four-type decoder − random steps | +95.1 | +51.3 to +144.6 | higher | +103.9, higher |
| Reference: fly model − software reflex | −121.8 | −159.2 to −83.9 | lower | −109.0, lower |
| Reference: fly model − Cortical Labs random source | +35.3 (first playing: +18.7) | +5.5 to +66.9 (−14.2 to +52.1) | higher (no difference shown) | +12.9, no difference shown |

![The registered tests, third run](charts/published/tests.png)

What this does and does not change.

- **The verdicts are the same and every margin for the fly model is smaller.** The fly model closes 29% of
  the distance from random steps to the software reflex (50 of 172 tics); with the four-type decoder, 55%.
- **H2 still holds only by the letter.** The shuffled wiring again never produced a read-out spike in any of
  its 50 games (0 spikes, 0 steps), so it is the same as standing still, as amendment 2 found.
- **Whether the fly model beats Cortical Labs' random source depends on which draw of that source it
  meets.** Both were played through the same continuous loop on the same machine. Against the first
  playing's draw (226.4) no difference is shown; against the second's (209.8) the fly model is higher by
  35 tics. The fly model's own 50 games were identical both times, so the whole change is the yardstick.
  The honest reading is the one the second run already reached: one draw of that source is too noisy to
  settle it. The source itself is not shown to beat random steps on the second draw (+15.1, −8.1 to +40.5).
- **Exploratory changes.** The four-type decoder now beats the DNa02 decoder (+44.7, interval +8.1 to +85.8;
  the first run showed no difference). The swapped and the sides-scrambled fly are no longer shown to be
  worse than random steps (−18.1, −39.0 to +3.7; −11.7, −31.6 to +8.7); both are still above standing still.
  The "identical on" counts in the table compare survival scores, not whole rows.
  The model steps on 13% of tics (17% in the first run) and ties with standing still on 14 seeds.
- **The 24-tic drop in the fly arm cannot be put down to the corrected rules alone.** Three things differ
  from the first run: the two rules, the continuous loop of amendment 4, and the machine. The software
  reflex, which has no neurons and does not use the simulator loop, changed on 4 seeds (13, 23, 35 and 49)
  and lost 11.6 tics, so the machine alone moves scores. Amendment 5 played the earlier rules through the
  continuous loop on the first machine and the fly's mean moved by 1.4 tics (269.4 to 268.0). This run did not play the earlier rules on the new machine, so the
  rules' own share is not known.
- **The probe looks the same in kind.** With the left eye stimulated for half a second DNa02 fires on the
  right only (3 spikes; 8 in the first run), and with the right eye on the left only (14; 29). The shuffled
  wiring's steering channels stay silent.

![Which steering neurons answer, third run](charts/published/probe_steering_neurons.png)

**What the third run does not show.** Everything the first run does not show (below). The learning arms were
not replayed: every figure in the next section is from the earlier rules, and the worm's, the culture's and
the random network's constants were set under them. They are redone, with their own registration, in the
Pong reproduction and the full Doom training run. Whether the network is back at rest after the quiet tics
between games was not measured.

## Watch it

`viewer/index.html` replays six of the third run's games next to the model's activity, tic by tic: the game
frame, the room from above, and a map of the fly's neurons flashing as they fire. The games are seeds 25 and
29 for the fly model, the fly with lateral steering and the software reflex. Each recording has the same
length and step counts as its scored row. `viewer/README.md` says how to open and rebuild it.

## Second run: can any of it learn?

**Every figure in this section is from the earlier rules of the model (see the third run, above).**

Pat, 4 December 2026: "Can we put in a spiking neural network source?", then "Fly and worm brains in learning
mode.", then, on a software stand-in for a dish of neurons, "Yeah now I kinda want to reproduce their result
in software. And with a fly brain." Registered as README amendments 3 and 4 before any of these arms played a
scored game; what changed or was added after scoring is amendment 5.

**The short answer: no. Nothing was shown to learn to survive longer, by the rules written beforehand.**
That is a failure to show learning with one rule and a small training budget. It is not a demonstration that
these networks cannot learn.

- **No brain passed the test for learning.** "Learns" needed two things together: survival rising over the
  training games against the same brain with learning off (L1), and the trained brain beating the
  learning-off brain on the 50 scored games (L2). Six brain-and-training pairs were tested. None passed L1.
- **Reward training did harm to two of the three brains.** The reward-trained fly model got worse as
  training went on and scored 28 tics below the untrained one. The reward-trained worm stopped moving
  inside its first seven training games and never moved again: it scores exactly what standing still
  scores.
- **The simulated culture came closest and still does not count.** Trained with reward it scored 24 tics
  above the untrained culture (interval +4 to +44), but it was already ahead in its first ten training
  games and did not improve after, so the rule does not call it learning. With 40 intervals in this run,
  one or two such results are expected by chance.
- **No trained brain was shown to beat Cortical Labs' random source as recorded in the first run, and none
  reached the software reflex.** The trained worm and the random network were clearly below that source.
- **The random source turned out to be a moving target.** It is a fresh stream of random spikes each time.
  It scored 257 in the first run and 202 when replayed; four more replays gave 232, 241, 210 and 226. The
  first run's figure is the highest of the six, but it was also played through a different loop, so the gap
  is not explained (below).

Every brain here is a simulated network of simple model neurons. The "culture" is not a culture.

![Survival by arm, second run](charts/learning_survival_by_arm.png)

### What was run

Three brains, each registered behind the Cortical Labs simulator API exactly as the fly model was, and each
played by the first run's game program (same software eye, same pulses, same four-tic decoder):

| Brain | What it is | Connections allowed to change |
|---|---|---:|
| Fly model | the first run's FlyWire model, 138,639 neurons | 1,654, on the short paths from the looming detectors to DNa02 |
| Worm model | the *C. elegans* wiring diagram, 299 neurons, run with spiking neurons (real worm neurons mostly do not spike; README A3.1) | 2,190 |
| Simulated culture | 4,000 model neurons scattered on a sheet the size of the electrode array, 80% excitatory, tuned until it bursts on its own | about 153,000 |
| Random network (comparison) | 299 neurons wired at random, the worm's size | about 3,080 |

Two ways of training, both hearing the same two events (a second survived unhurt; a hit):

- **Reward-modulated plasticity.** A reward pulse after a good second strengthens connections that recently
  helped a neuron fire; four punishment pulses after a hit weaken them. **The reward and punishment channels
  exist only in this simulator. A real CL1 has no such input.**
- **The DishBrain protocol** (Kagan et al. [15]): no reward signal. A predictable burst of stimulation after a
  good second, four seconds of unpredictable stimulation after a hit, and ordinary spike-timing plasticity.
  Departures from the paper are listed in README A3.2.

Training was 60 games in each of two separate runs for the worm, culture and random network, and 30 games in
one run for the fly (it is far slower). Training games were never seeds 1 to 50. Each trained brain was then
scored on the 50 registered games **with learning off and no feedback**. Controls: each brain never trained;
the fly and worm with their left and right wiring scrambled, then trained; and each brain with learning off
playing the training games with the same feedback stimulation, as the baseline for the learning curve.

### The registered tests

Difference in tics survived, with its 95% bootstrap interval, and the verdict word the README defines.

| Brain, training | Scored mean | L1: rises with training | L2: against learning off | L3: against sides scrambled | L4: against CL random (256.5) | L5: against the reflex (378.4) |
|---|---:|---|---|---|---|---|
| Fly, reward | 240.0 | −149.8 (−273.4 to −47.9): **falls** | −28.0 (−51.8 to −6.9): **lower** | +84.3 (+59.3 to +111.8): **higher** | −16.5 (−49.6 to +18.1): no difference shown | −138.4 (−181.5 to −98.8): **lower** |
| Fly, DishBrain | 293.9 | +25.0 (−103.5 to +153.4): no change shown | +25.9 (−3.7 to +59.7): no difference shown | +119.4 (+83.0 to +159.7): **higher** | +37.4 (−4.9 to +83.0): no difference shown | −84.5 (−131.5 to −35.9): **lower** |
| Worm, reward | 147.6 | −14.2 (−40.6 to +9.7): no change shown | −38.0 (−48.9 to −27.2): **lower** | 0.0 (0.0 to 0.0): no difference shown | −108.9 (−132.6 to −85.9): **lower** | −230.8 (−273.3 to −191.5): **lower** |
| Worm, DishBrain | 176.4 | −27.4 (−75.1 to +21.9): no change shown | −9.2 (−25.6 to +8.7): no difference shown | −5.8 (−16.6 to +5.0): no difference shown | −80.1 (−103.0 to −57.5): **lower** | −202.0 (−245.1 to −162.7): **lower** |
| Culture, reward | 268.4 | −2.7 (−41.7 to +37.0): no change shown | +23.8 (+4.1 to +44.1): **higher** | no such control | +11.9 (−14.9 to +38.2): no difference shown | −110.0 (−155.6 to −66.7): **lower** |
| Culture, DishBrain | 254.6 | +10.1 (−20.9 to +41.6): no change shown | +10.0 (−7.9 to +27.7): no difference shown | no such control | −1.9 (−27.6 to +22.8): no difference shown | −123.8 (−168.7 to −83.7): **lower** |
| Random network, reward | 158.4 | no baseline run | −13.1 (−21.1 to −5.7): **lower** | none | −98.1 (−122.6 to −73.8): **lower** | −220.0 (−262.4 to −180.9): **lower** |
| Random network, DishBrain | 187.1 | no baseline run | +15.6 (−3.3 to +34.7): no difference shown | none | −69.4 (−95.8 to −42.3): **lower** | −191.3 (−234.1 to −151.1): **lower** |

![The learning tests](charts/learning_tests.png)

What the README said would be said, applied:

- **"X learns to survive longer"** needs L1 and L2 for the same brain and training. **Said of nothing.**
  L2 alone holds for the culture trained with reward; L1 holds for nothing.
- **"Training did harm"** (trained lower than learning-off): the fly with reward, the worm with reward, the
  random network with reward.
- **"Its real wiring is why"** needs L1, L2 and L3. Not said. L3 on its own holds for the fly in both
  training modes, but the untrained fly already beat its scrambled twin by 96 tics in the first run. L3 here
  shows the trained fly kept that lead. It does not show the real wiring learns better.
- **"It beats Cortical Labs' random source"** needs L4. **Said of nothing.**
- **"Reaches the reflex"**: nothing does. The nearest is the DishBrain-trained fly, 85 tics short.

![Learning curves](charts/learning_curves.png)

### What each brain did

**Fly.** Untrained, through the new code, it scores 268.0 against the first run's 269.4. Reward training
made it worse: over 30 training games it fell from ahead of the learning-off fly to well behind it, and its
steering neurons fired about half as often on the scored games (15 spikes a game against 27). By the end
12% of its changeable connections had been driven to zero. The DishBrain-trained fly scored highest of any
brain (293.9) and stepped more often (26% of tics against 16%), but its lead over the untrained fly is not
shown (+26, interval −4 to +60), and its connections barely moved (2% average change). One training run,
30 games.

**Worm.** Untrained, it holds "step right" on 72% of tics: its motor neurons fire on both sides whichever
side is stimulated, slightly more on the right, so it walks to one wall and stays there (186 tics). That is
below the random source. Reward training silenced it. In both training runs the head motor neurons fired
their last spike in game 6 or 7 of 60, and the sides-scrambled worm went the same way by game 4. On the scored
games all four reward-trained worms fired no read-out spike and never stepped, so real against scrambled is
0.0 on every seed. The DishBrain-trained worm mostly stands still (92% of tics) and scores 176.

**Simulated culture.** It bursts on its own and its read-out electrodes are busy all the time, so it steps
on 91% of tics whatever it is shown, 60% of them to the left. Untrained it scores 244.6, which is not
distinguishable from the random source: like that source it wanders, and in this level wandering pays. The
two training runs scored 254.8 and 282.0 with reward, 238.5 and 270.8 with the DishBrain protocol, against
241.8 and 247.5 untrained. Each run is also a differently drawn network.

**Random network.** Untrained it steps on 92% of tics, left and right equally (171.5). One of its two
reward-trained runs fired its last read-out spike in training game 20 and stands still.

| Arm | Runs averaged | Mean tics | Median | Left / stay / right, share of tics | Read-out spikes per game, left / right |
|---|---:|---:|---:|---:|---:|
| Software reflex (first run; replayed identically) | 1 | 378.4 | 350.5 | 21% / 64% / 15% | none |
| Fly: trained, DishBrain | 1 | 293.9 | 265.5 | 15% / 74% / 11% | 24 / 15 |
| Fly model (first run) | 1 | 269.4 | 257 | 7% / 83% / 9% | 17 / 10 |
| Culture: trained, reward | 2 | 268.4 | 261.5 | 60% / 9% / 32% | 1,806 / 1,670 |
| Fly: learning off | 1 | 268.0 | 258 | 8% / 84% / 8% | 18 / 9 |
| Cortical Labs random source (first run) | 1 | 256.5 | 226.5 | 11% / 77% / 12% | 9 / 9 |
| Culture: trained, DishBrain | 2 | 254.6 | 249 | 60% / 9% / 31% | 1,777 / 1,674 |
| Culture: learning off | 2 | 244.6 | 249.5 | 62% / 9% / 29% | 1,753 / 1,662 |
| Fly: trained, reward | 1 | 240.0 | 244.5 | 5% / 87% / 8% | 8 / 7 |
| Cortical Labs random source (replayed, new random stream) | 1 | 202.3 | 170 | 11% / 77% / 12% | 7 / 7 |
| Random steps (first run) | 1 | 194.7 | 178.5 | 33% / 34% / 34% | none |
| Random network: trained, DishBrain | 2 | 187.1 | 164 | 4% / 93% / 3% | 25 / 21 |
| Worm: learning off | 1 | 185.6 | 183 | 1% / 27% / 72% | 334 / 388 |
| Worm, sides scrambled: trained, DishBrain | 2 | 182.2 | 160 | 10% / 88% / 2% | 158 / 113 |
| Worm: trained, DishBrain | 2 | 176.4 | 153.5 | 2% / 92% / 6% | 136 / 140 |
| Fly, sides scrambled: trained, DishBrain | 1 | 174.5 | 155.5 | 6% / 93% / 0% | 5 / 0 |
| Random network: learning off | 2 | 171.5 | 165.8 | 46% / 8% / 46% | 3,840 / 4,122 |
| Random network: trained, reward | 2 | 158.4 | 145.8 | 1% / 55% / 45% | 508 / 562 |
| Fly, sides scrambled: trained, reward | 1 | 155.7 | 128 | 1% / 96% / 3% | 1 / 3 |
| Never moves (first run) | 1 | 147.6 | 128 | 0% / 100% / 0% | none |
| Worm: trained, reward | 2 | 147.6 | 128 | 0% / 100% / 0% | 0 / 0 |
| Worm, sides scrambled: trained, reward | 2 | 147.6 | 128 | 0% / 100% / 0% | 0 / 0 |

Reported beside the tests, as registered:

| Comparison | Mean difference, tics | 95% interval | Verdict |
|---|---:|---:|---|
| Fly, learning off − CL random (first run's draw) | +11.5 | −21.8 to +45.9 | no difference shown |
| Culture, learning off − CL random | −11.9 | −39.4 to +15.0 | no difference shown |
| Worm, learning off − CL random | −70.9 | −96.4 to −46.0 | lower |
| Random network, learning off − CL random | −85.0 | −111.5 to −59.0 | lower |
| Trained worm − trained random network, reward | −10.8 | −15.7 to −6.3 | lower |
| Trained worm − trained random network, DishBrain | −10.7 | −26.9 to +5.5 | no difference shown |

The worm's real wiring did no better than random wiring of the same size.

### Training, in numbers

| Arm | Training games | Hits | Good seconds | Mean tics while training | Learning-off brain, same games | Gap over all training games (not a registered test) |
|---|---:|---:|---:|---:|---:|---|
| Fly, reward | 30 | 52 | 233 | 301.3 | 328.0 | −26.7 (−76.9 to +20.5) |
| Fly, DishBrain | 30 | 52 | 278 | 349.3 | 313.2 | +36.1 (−20.7 to +100.0) |
| Worm, reward | 120 | 201 | 465 | 165.3 | 191.2 | −25.9 (−35.0 to −16.3) |
| Worm, DishBrain | 120 | 201 | 761 | 250.9 | 192.4 | +58.5 (+39.3 to +79.0) |
| Culture, reward | 120 | 200 | 839 | 273.8 | 245.2 | +28.6 (+12.5 to +45.1) |
| Culture, DishBrain | 120 | 200 | 753 | 249.7 | 261.7 | −12.0 (−25.7 to +1.5) |

No pulse was lost between the game and any brain in training (the source counts what arrives).

Two things in this table are not learning, and the registered rule is what stops them being called it.

1. **The DishBrain worm played 58 tics better than the learning-off worm during training, from the first
   ten games on, and the brain it ended with did not** (176 against 186 on the scored games). L1 asks for a
   rise and there was none: the gap was there at the start and stayed flat. What changed is how it moves:
   with plasticity on it stopped pinning itself to the right wall within a few games. A check run after
   the review splits that lead in two (below): about 31 tics travel with the changed connections while the
   feedback stimulation is on, and about 22 more need plasticity to be running.
2. **The reward-trained culture was ahead by about the same amount in its first ten training games as in
   its last ten.** Same reading. Against a baseline played in the same sessions as training, about half of that
   lead goes (check 1 below).

### Why reward training switched brains off (exploratory)

Not registered; worked out from the saved connection strengths after scoring.

The rule strengthens whatever was active before a reward and weakens whatever was active before a
punishment. In this game the thing most active just before a hit is the warning itself: the looming signal
is strongest when the fireball is about to land. Rewards arrive once a second when little is happening. So
punishment falls on the connections that carry the warning.

| Trained with reward | Strength left on the connections leaving the stimulated neurons | Read-out on the scored games |
|---|---:|---|
| Worm, run 1 / run 2 | 36% / 36% | silent |
| Worm, sides scrambled, run 1 / run 2 | 30% / 29% | silent |
| Random network, run 1 / run 2 | 117% / 18% | active / silent |
| Culture, run 1 / run 2 | 73% / 77% | active |
| Fly | unchanged in total (99.5%), with 12% of its changeable connections at zero | half as active |

Every network that lost most of its input strength went silent. The pre-registration's pilots (20 games, on
other seeds) had not gone silent, and A3.2 says the scaling step was added so that "feedback ... cannot
switch a whole network off". **That sentence in the pre-registration was wrong, and so was this read-out's
earlier account of why.** The scaling step does not hold a neuron's total input constant: `engine.normalise`
rescales and then clips each connection at its ceiling, and the clipped part is dropped, not handed to the
neuron's other inputs, so a neuron's total can fall (amendment 5, item 5; a review found a worm neuron at
130 mV against its starting 138, and four 10 mV inputs driven to `[30, 0, 0, 0]` total 30, not 40). Two things
therefore happened together and this run did not separate them: strength moved off the sensory connections,
and total strength was lost. Either could silence a network. This is a property of the rule we chose, of its
scaling step as coded, and of a punishment tied to being hit. It is not evidence about worms, flies or
cultures.

A later exploration saw reward training take the dodging out of a fly model playing through its own eyes,
and a control given another game's pulses lost most of it too ([eye_play.md](eye_play.md), "Letting it
learn"). Punishment timed to the model's own hits was not needed for the harm.

### Cortical Labs' random source is a noisy yardstick (exploratory)

The registered comparison (L4) uses the first run's 50 games of the random source, mean 256.5. Replaying it
through the second run's loop gives a different stream of random spikes and 202.3 on the same 50 games; no
seed matches. Four more draws, run after that was seen, gave 231.9, 241.4, 209.6 and 226.1. **Six draws
average 228.0 and range from 202 to 257.** The software reflex, which has no randomness, replayed
identically on 50 of 50 games.

Against the mean of the six draws, seed by seed (not registered; chosen after seeing the results):

| Arm | Mean difference, tics | 95% interval | Reading |
|---|---:|---:|---|
| Fly model, first run | +41.4 | +11.7 to +73.9 | higher |
| Fly, learning off | +40.0 | +12.3 to +69.1 | higher |
| Fly, DishBrain | +66.0 | +27.0 to +108.5 | higher |
| Fly, reward | +12.1 | −12.9 to +39.4 | no difference shown |
| Culture, learning off | +16.7 | −3.4 to +36.2 | no difference shown |
| Culture, reward | +40.4 | +20.7 to +60.0 | higher |
| Culture, DishBrain | +26.7 | +7.5 to +45.1 | higher |
| Worm, random-network and sides-scrambled fly arms, all | −41 to −80 | all below zero | lower |

Two consequences.

- **Why the first run's random source scored 257 and the later draws 202 to 241 is not explained.** The
  first run opened a new simulator loop for every game; the five later draws used the one continuous loop of
  amendment 4, and one of them reuses the first run's seeds. So the six are not six draws under one condition,
  and their mean of 228.0 mixes two harnesses. An earlier version of this read-out called the first figure
  "one lucky draw"; that was not shown. The third run (above) played the source twice more through the
  continuous loop on another machine and got 226.4 and 209.8; the fly model on the published rules is not
  shown to beat the first (+18.7, interval −14.2 to +52.1) and is higher than the second (+35.3, +5.5 to
  +66.9). The registered verdict of the first run stands as
  registered. Against the mixed mean the untrained fly of the earlier rules is ahead by about 40 tics; that
  is exploratory and carries the limitation above.
- **It does not rescue learning.** The untrained fly is as far ahead of the six-draw mean as the trained
  ones. Being above the random source is something the fly's wiring does without training.

### After the review: four more checks (exploratory)

After the registered arms were scored, a reviewer from another model family (OpenAI's Codex command-line
agent, read-only, told to break the inference) read the pre-registration, the code and the results. It found
no error in the scoring arithmetic, no wrong connections loaded at scoring, no duplicate or missing game and
no lost pulse. Its eleven findings, and what was done about each, are in README amendment 5; several are
corrections to what amendments 3 and 4 said. Four led to new numbers. **None is a registered test and none
changes a registered verdict.**

**1. A like-for-like baseline for the learning curve.** The registered learning-off baseline played the
training games in sessions of 20 where training played them in sessions of 10, and under the DishBrain
protocol its unpredictable stimulation came from a different random stream. So it differed from training in
more than learning. The baseline was played again in training's own sessions with training's own stream
(`matched`).

| Brain, training | L1 as registered | L1 against the matched baseline | Gap over all training games, registered baseline | Same, matched baseline | Baseline games that came out the same both ways |
|---|---|---|---|---|---:|
| Fly, reward | −149.8 (−273.4 to −47.9): falls | −149.8 (−273.4 to −47.9): falls | −26.7 (−76.9 to +20.5) | −24.8 (−77.3 to +24.0) | 21 of 30 |
| Fly, DishBrain | +25.0 (−103.5 to +153.4): no change shown | +25.0 (−103.5 to +153.4): no change shown | +36.1 (−20.7 to +100.0) | +36.1 (−20.7 to +100.0) | 30 of 30 |
| Worm, reward | −14.2 (−40.6 to +9.7): no change shown | −14.8 (−40.8 to +8.9): no change shown | −25.9 (−35.0 to −16.3) | −27.6 (−37.0 to −17.5) | 104 of 120 |
| Worm, DishBrain | −27.4 (−75.1 to +21.9): no change shown | −35.0 (−84.4 to +15.6): no change shown | +58.5 (+39.3 to +79.0) | +53.5 (+33.8 to +74.1) | 91 of 120 |
| Culture, reward | −2.7 (−41.7 to +37.0): no change shown | +2.9 (−34.2 to +39.6): no change shown | +28.6 (+12.5 to +45.1) | +15.8 (−0.3 to +31.4) | 64 of 120 |
| Culture, DishBrain | +10.1 (−20.9 to +41.6): no change shown | +0.1 (−36.1 to +36.2): no change shown | −12.0 (−25.7 to +1.5) | −10.4 (−25.0 to +4.3) | 42 of 120 |

No L1 verdict changes. The like-for-like baseline moves one reading. **The reward-trained culture's lead
during training shrinks from +28.6 to +15.8 tics and its interval now reaches zero (−0.3 to +31.4)**, so
roughly half of that lead was the baseline's different sessions and not the training. Its lead on the scored games (L2, +23.8)
does not depend on this baseline. The DishBrain worm's lead during training holds (+53.5). The DishBrain
fly's baseline came out identical on all 30 games. Why was not traced; the likely reason is that the fly
model's neurons hold almost no state from one game to the next and the DishBrain stimulation arrives while
the game is held still, so neither the session length nor the random stream reached the play.

**2. What the DishBrain worm's training left behind.** The worm played 58 tics better than the learning-off
worm while it was being trained and no better when scored. To separate the causes, the brain as training
left it was put back on its 120 training games with learning off and the feedback stimulation on (`carry`),
beside the never-trained worm under the same stimulation (the matched baseline).

| On the worm's 120 training games, feedback stimulation on | Mean tics | Difference | 95% interval |
|---|---:|---:|---:|
| Never trained, learning off | 197.4 | | |
| As training left it, learning off | 228.6 | +31.3 against never trained | +15.3 to +48.7 |
| During training, learning on | 250.9 | +22.3 against as training left it | +4.4 to +41.2 |

So the changed connections do carry something: with the feedback stimulation running, the trained worm
outlasts the untrained one by about 31 tics. Three cautions. These are the games it was trained on, not
held-out games. On the 50 scored games, where there is no feedback stimulation, the same connections score
176 against the untrained worm's 186. And the lead did not grow over training, which is what the registered
rule asks of learning. The plainest reading is that training changed how the worm responds to the feedback
stimulation itself (it no longer pins itself to the right wall while that stimulation is arriving), not how
it responds to fireballs. This was run for the DishBrain worm only.

**3. The L2 intervals, resampling sessions.** Scored games were played ten to a simulator session, and the
neurons' running state carries from one game to the next (the pre-registration said each game starts from
the same brain; it starts from the same connections). Resampling the five sessions instead of the 50 games:

| Brain, training | Trained − learning off | As registered (resampling games) | Resampling the five sessions |
|---|---:|---|---|
| Fly, reward | −28.0 | −51.8 to −6.9: lower | −63.2 to +7.3: no difference shown |
| Fly, DishBrain | +25.9 | −3.7 to +59.7: no difference shown | −4.3 to +50.3: no difference shown |
| Worm, reward | −38.0 | −48.9 to −27.2: lower | −47.1 to −27.7: lower |
| Worm, DishBrain | −9.2 | −25.6 to +8.7: no difference shown | −24.6 to +6.1: no difference shown |
| Culture, reward | +23.8 | +4.1 to +44.1: higher | +9.8 to +38.1: higher |
| Culture, DishBrain | +10.0 | −7.9 to +27.7: no difference shown | +2.1 to +22.8: higher |
| Random network, reward | −13.1 | −21.1 to −5.7: lower | −20.7 to −5.1: lower |
| Random network, DishBrain | +15.6 | −3.3 to +34.7: no difference shown | +3.1 to +29.6: higher |

Three verdict words flip: the reward-trained fly's "lower" goes, and two "higher" verdicts appear. An interval built from five blocks is itself
rough, so this table is not a better set of verdicts. It shows that the verdicts near zero (the fly with
reward, and the DishBrain culture and random network) are not settled either way by this run.

**4. A step commanded is not a step taken.** The first table of arms counts the steps a brain asked for. From
the traces of every scored game, the share of those steps after which the player's recorded position was
unchanged. The trace records position rounded to a whole map unit, so this also counts a move of under one
unit, the first tic of a step and a reversal. **It is not a measure of being against a wall**, which an
earlier version of this read-out called it; a review showed 27 such steps in three games of the random source
with the player between 118 and 457 map units, nowhere near either end. Wall contact was not measured.

| Arm | Tics with a step commanded | Of those, rounded position unchanged |
|---|---:|---:|
| Software reflex | 36% | 6% |
| Cortical Labs random source (replayed) | 23% | 13% |
| Fly: learning off / reward / DishBrain | 16% / 13% / 26% | 6% / 4% / 6% |
| Culture: learning off / reward / DishBrain | 91% / 91% / 91% | 23% / 20% / 21% |
| Worm: learning off | 73% | 60% |
| Worm: DishBrain | 8% | 9% |
| Random network: learning off / reward | 92% / 45% | 66% / 64% |
| Random network: DishBrain | 7% | 4% |

On most of the untrained worm's and the untrained random network's commanded steps the rounded position did
not change (60% and 66%); why was not measured. The
DishBrain-trained fly steps on 26% of tics against the untrained fly's 16%, and in this level moving more
pays whether or not the moves answer a fireball, so its higher score (not a shown difference) is not evidence
of better dodging. The reward-trained culture's edge is not explained by moving more: it commands steps as
often as the untrained culture.

### Checks

- **Repeatability.** The first run's harness could differ by a tic or two between repeats; this was found
  and fixed before any learning arm was scored (README amendment 4), and the same session now gives
  identical rows and identical saved connection strengths five times out of five.
- **The untrained fly through the new code against the first run's fly arm:** means 268.0 and 269.4; 28 of
  50 games identical, 35 within two tics, and 15 further apart, by up to 252 tics. A tic's difference in
  when a step lands can decide whether a fireball hits, so the first run's timing noise is larger on single
  games than "a tic or two" suggests, while the means agree.
- **The run was stopped and resumed once** (the session that started it ended part-way through training).
  Training resumed from the connection strengths saved after each ten games, which amendment 4 shows gives
  the same result as an uninterrupted run. The stopped session had begun scoring the untrained fly; nothing
  from that was recorded or looked at, and those games were played again.

### What the second run does not show

- **Nothing about living neurons, a CL1 or an organoid.** If the simulated culture had improved, that would
  show the protocol can move a model. It did not clearly improve, and that says nothing about Kagan et
  al.'s result with living cells [15].
- **Nothing about what a fly or a worm can learn.** One generic rule, the same for every brain, taken from
  neither animal. The worm's neurons do not spike and its left and right are not the game's.
- **Not that learning is impossible here.** One rule with constants chosen without search, 60 training
  games (30 for the fly), one level, one training run for the fly and two for the rest. The reward rule as
  built punishes the warning pathway; a different rule might not.
- **Not the DishBrain protocol exactly.** Four sensory channels, a one-second rest, the game held still
  during feedback, our own events in place of a paddle hit and miss (README A3.2).
- **Scoring with learning off measures what training left behind**, not play while feedback is running.
  The learning curves show the second, and for the worm the two disagree.
- **Games in a scoring session are not independent.** The neurons' running state carries from one scored
  game to the next within a ten-game session, and the registered intervals resample single games, so they
  are somewhat too confident (check 3 above).
- **L3 is not a test of learning.** It compares trained end-points. The untrained fly already beat its
  sides-scrambled twin, the two have slightly different sets of changeable connections (1,654 and 1,623),
  and the sides-scrambled arms have no learning-off baseline. The worm against the random network differs
  in more than wiring (connection strength, and which neurons are stimulated and read).
- **Forty intervals, uncorrected.** One favourable "higher" among the learning tests (the culture with
  reward, L2) is what chance alone would be expected to produce.

### Replay traces

Per-tic traces (action, looming energy on each side, pulses sent, read-out spikes on each side, player
position and health, every fireball's position) were logged for every scored game of the second run and for
the first run's reflex and random source replayed. Seeds 1 to 3 of each arm are in
`findings/data/traces/` (18 files, 20 to 70 KB each); the full set stays in the local archive. For seeds 25
and 29 of every scored arm the archive also holds the replay viewer's full record (the screen at every tic
and every spike of every neuron), in the format of the viewer on draft pull request #123.

## First run: the pre-registered tests

One outcome, tics survived per episode (35 tics is one second; no episode reached the 2,100 cap). 50 episodes
per arm on game seeds 1 to 50, compared seed by seed. The interval is the 95% bootstrap interval of the mean
paired difference.

| Test | Comparison | Mean difference, tics | 95% interval | Seeds higher / equal / lower | Verdict by the registered rule |
|---|---|---:|---:|---:|---|
| H1, it plays | fly model − random steps | +74.7 | +42.3 to +109.9 | 33 / 4 / 13 of 50 | higher |
| H2, the wiring matters | fly model − fly model with shuffled wiring | +121.7 | +91.1 to +155.7 | 35 / 15 / 0 of 50 | higher |
| H3, the direction matters | fly model − fly model with left and right swapped | +95.9 | +64.2 to +131.1 | 29 / 16 / 5 of 50 | higher |

![The three tests](charts/tests.png)

The README said: "the fly model steers better than random" only if H1 holds, and "the connectome is the
reason" only if all three hold. All three hold by the letter.

**The first sentence stands. The second is not claimed**, because a review after the run showed that H2 and
H3 are weaker tests than the pre-registration took them for (README, amendment 2):

- **H2 is the fly model against standing still.** With every connection's target shuffled, the signal dies
  at the first step: the shuffled model's steering neurons fired 0 spikes in 50 episodes, and its survival
  equals the never-moves arm on 50 of 50 seeds. H2 shows a pathway exists from the looming detectors to
  DNa02. It does not show the arrangement of the wiring matters.
- **H3 shows the sign is right, not that DNa02 is special.** In the probe, 49 of the 82 descending-neuron
  types that fired at all fired more on the side opposite the stimulated eye (30 more on the same side, 3
  equal); for the other eye, 51 of 84. A read-out picked from most of those types would also pass H3.

## First run: what each arm did

| Arm | What sits behind the decoder | Mean tics | Median | Steps left / stays / steps right, share of tics | Steering spikes, left / right |
|---|---|---:|---:|---:|---:|
| Software reflex | nothing; steps away from the looming side | 378.4 | 350.5 | 21% / 64% / 15% | none |
| Fly model, four-type read-out (secondary) | fly model | 298.6 | 265 | 20% / 64% / 16% | 4,405 / 4,135 |
| **Fly model** | fly model, DNa02 | **269.4** | 257 | 7% / 83% / 9% | 828 / 525 |
| Cortical Labs random source | cl-sdk's random spikes, DNa02 channels | 256.5 | 226.5 | 11% / 77% / 12% | 448 / 473 |
| Random steps | nothing | 194.7 | 178.5 | 33% / 34% / 34% | none |
| Fly model, left and right swapped | fly model, DNa02 swapped | 173.5 | 138 | 8% / 84% / 8% | 342 / 648 |
| Fly model, sides scrambled (exploratory) | fly model, each connection's side random | 172.9 | 145 | 6% / 93% / 1% | 219 / 27 |
| Fly model, wiring shuffled | fly model, targets shuffled | 147.6 | 128 | 0% / 100% / 0% | 0 / 0 |
| Never moves | nothing | 147.6 | 128 | 0% / 100% / 0% | none |

Reported beside the tests, as registered:

| Comparison | Mean difference, tics | 95% interval | Verdict |
|---|---:|---:|---|
| Fly model, four-type read-out − random steps (secondary) | +103.9 | +65.6 to +147.1 | higher |
| Software reflex − random steps | +183.7 | +140.5 to +230.4 | higher |
| Cortical Labs random source − random steps | +61.8 | +33.9 to +88.5 | higher |
| Fly model − software reflex | −109.0 | −149.5 to −67.4 | lower |
| Fly model − Cortical Labs random source | +12.9 | −24.1 to +51.9 | no difference shown |

Three things to read from these.

1. **"Random steps" was a weak baseline.** A fresh random choice every tic jitters on the spot. Cortical
   Labs' random source, read through the same four-tic decoder, moves in runs and so wanders further, and
   that alone is worth 62 tics. The fly model's 75-tic lead over random steps is about the same size.
2. **The direction is still real.** The same fly model with its read-out swapped survives 173 tics, 83 fewer
   than the random source (interval −106 to −61, exploratory). So the model is not just wandering: it steps
   the right way when it steps. It steps on only 17% of tics.
3. **It is late.** On the 15 seeds where the fly model ties with standing still, DNa02 did fire; the review
   found the first detectable looming came 6 to 9 tics before the fatal hit and the steps came too late. The
   software reflex acts in the same tic. The fly model waits for spikes to cross the network. The decoder
   does not add a wait of its own: it acts on the first tic its four-tic window holds more spikes on one
   side, without waiting for the window to fill (an earlier version of this read-out said it waited).

## First run: exploratory, after its review (not pre-registered)

Labelled exploratory because each was chosen after the primary results were seen.

**A fairer wiring control.** `fly_lateral` keeps every connection's pathway and strength but lands it on the
left or right member of its target cell type at random, so signals still travel and no longer know their
side. Same 50 seeds.

| Comparison | Mean difference, tics | 95% interval | Seeds higher / equal / lower | Reading |
|---|---:|---:|---:|---|
| Fly model − sides scrambled | +96.5 | +67.3 to +127.7 | 32 / 14 / 4 of 50 | higher |
| Sides scrambled − random steps | −21.8 | −41.1 to −2.6 | 18 / 4 / 28 of 50 | lower |
| Sides scrambled − never moves | +25.2 | +15.1 to +36.6 | 21 / 28 / 1 of 50 | higher |
| Left and right swapped − never moves | +25.8 | +15.1 to +38.0 | 20 / 28 / 2 of 50 | higher |
| Four-type read-out − DNa02 read-out | +29.2 | −4.6 to +64.9 | 21 / 16 / 13 of 50 | no difference shown |

With the sides scrambled the model steps left whichever side the fireball is on (left 6% of tics, right 1%)
and does no better than the swapped read-out. This is the evidence H2 was meant to give: **the left-right
arrangement of the real wiring, not just the existence of a pathway, is what makes the step go the right
way.** One scramble seed, not registered, so it is support and not a verdict.

**What the model does with a looming signal on one side** (the registered descriptive probe; 500 ms of
pulses at 143 Hz, spikes counted for 600 ms):

![Probe](charts/probe_steering_neurons.png)

Pulses to the left eye's looming detectors make the right DNa02 fire (8 spikes, left 0); pulses to the right
eye make the left DNa02 fire (29, right 0). In walking flies DNa02 activity goes with steering to its own
side [23], so the model predicts a turn away from a looming object on one side, which is the direction of the
avoidance seen in flight [27]. This is a model's prediction, not a recording, and we did not find it tested
in walking flies. DNa01 behaves the same way; DNb05 fires on both sides; the giant fibre, the escape
neuron, fires on both sides with every stimulus. With shuffled wiring none of these fires.

A later exploration read five escape-related descending types the looming detectors reach directly, in place
of DNa02, and then drove the detectors from the model's own eyes ([eye_play.md](eye_play.md)). Not registered.

**The input event differed from the published model** (README, amendment 2, item 3). Repeating the probe
with the published form:

| How the input event is delivered | Left eye pulsed: DNa02 left / right | Right eye pulsed: DNa02 left / right |
|---|---:|---:|
| As the game run did it (on the synaptic variable, all neurons at once) | 0 / 8 | 29 / 0 |
| Published form, all neurons at once | 0 / 3 | 13 / 0 |
| Published form, independent Poisson events (3 seeds) | 0 / 5, 8, 7 | 33, 33, 34 / 0 |

The opposite-side sign holds in all three. The spike counts change by up to about half, so the fly arm's
survival figure would probably move if the game were rerun with the published form. It was not rerun.

## What the first run does not show

- **Nothing about a CL1 or living neurons.** The Cortical Labs part of this run is the programming interface
  and the simulator. The game program uses only `cl.open`, `neurons.loop`, `neurons.stim` and
  `tick.analysis.spikes` and would start unchanged against a CL1, but what a culture would do with these
  pulses is unknown.
- **Not learning.** No first-run arm changes with experience. The second run's arms do; see above.
- **Not that the fly sees Doom.** Motion and looming are computed in software before the model, and that
  software alone plays better than the model does.
- **Not that the connectome "is the reason".** A pathway exists and its sides are arranged so that the step
  goes the right way (exploratory). The model was not shown to beat a player that wanders at random in runs.
- **Not a validated steering circuit.** The read-out was chosen from the literature, most descending types
  share its sign, and one of its secondary pools (DNa01) holds two neurons a side through a naming overlap.
- **Not the published model exactly.** Same equations and parameters, but a 0.2 ms step, pulses on a schedule
  and the input event on the wrong variable.
- **Not a real fly.** One animal's wiring, identical neurons, no gap junctions, no internal state [5] [6].
- **One scenario, one encoder, one decoder, one shuffle seed, one scramble seed.** `take_cover` rewards any
  movement: even the swapped read-out beats standing still.
- **A plumbing caveat.** The harness wraps a private wait function inside cl-sdk 1.0.0 because the whole-brain
  model runs slower than the simulator's 0.1-second limit (README, amendment 1). It changes no data, but it is
  tied to that version.

## What a real CL1 run would need and cost

What is known from public sources, read 4 December 2026:

| Item | What is known | Source |
|---|---|---|
| Buying a CL1 | US$35,000 a unit, US$20,000 each in racks of 30 (June 2025) | [12] |
| Remote access (Cortical Cloud) | US$300 a unit a week was the press figure in June 2025; the company's pages show no price today | [12] [13] |
| Lead time | about a week for Cortical Labs to prepare cultures for a job | [14] |
| Payment and access | by card; browser and Jupyter, or code deployed through the Python SDK | [13] [14] |
| Culture lifetime | up to 6 months | [13] |
| Not known without signing up | today's price, minimum term, queue, academic or trial rates, terms of use, whether ViZDoom can be installed where the loop runs | not verified |

**Our estimate, not a quote.** The game itself is short: 50 episodes of an arm are about 6 minutes of real
time (the fly arm's 13,469 tics at 28 ms). A DishBrain-style learning test needs sessions of about 20 minutes
[15], repeated, with rest, on more than one culture, plus controls. Two units for two weeks would cover a
first test with a spare culture: **about US$1,200 at the 2025 press rate, if that rate still applies and there
is no minimum term.** Add a week's lead time and our own time to adapt the program.

**What would have to change in the program.**

- The channel map. On a culture a channel is an electrode among whatever grew near it, not a named pool of
  fly neurons. Sensory and motor regions would be assigned by position, as DishBrain did [15], after
  recording each culture's resting activity.
- Feedback. A culture can only improve if the game answers back: DishBrain's predictable burst after a good
  outcome and unpredictable stimulation after a bad one [15]. The stand-in run has none.
- The fly model in the loop. The whole-brain model takes about 1 ms of computing for 0.2 ms of model time,
  five times slower than real time on this machine, and a culture cannot be paused. The fly's input stage
  (software eye to looming-detector pulse trains) needs no simulation and can run live; the rest of the fly
  model could only join as a small sub-circuit or after a faster implementation.
- The controls, which this run shows matter more than the headline: a random-wandering player (Cortical
  Labs' random source through the same decoder), the swapped read-out, a culture stimulated without
  reference to the game, and no trained network anywhere, so that whatever plays can be attributed [16] [17].
- The outcome. Learning would be tested within a culture: survival in later minutes against the first five,
  as DishBrain measured rallies [15].
- Licence. cl-sdk is CC BY-NC 4.0 [11]. This private spike is within it. Using the simulator or its outputs
  in paid work or a product would need Cortical Labs' permission.

## Questions for Pat

1. **A real CL1 run?** It needs an account with Cortical Labs (none was created) and money: our estimate is
   about US$1,200 for two units for two weeks at the 2025 press rate, with today's price and terms unknown
   until someone signs up. Options: stop here; sign up to read the price and terms and then decide; approve a
   run up to a stated amount. Recommendation: stop here unless the question is whether a culture learns,
   which is a different experiment from this one. If you do want it, signing up to read the terms costs
   nothing but gives Cortical Labs your details, so it is yours to do.
2. **Publishing or commercial use.** The simulator's licence is non-commercial. Publishing this read-out as a
   Deeper Than Data page is probably fine as research, but "probably" is our reading, not Cortical Labs'.
   If it is to be published or used with a client, the plain step is to ask Cortical Labs. Nothing has been
   sent.
3. **Descent.** Ruled out for this spike: the engine has no way for a program to drive it and would need
   patching over days (README, section 1) [18]. Worth doing only if a flying game matters more than a result.

4. **After the second run: tune the learning rule on Doom, or move on?** Nothing was shown to learn, and the
   reward rule as built punishes the pathway that carries the warning. Options: (a) stop the Doom learning
   work here and take what was learned into the Pong reproduction, which is the game the
   DishBrain protocol was designed for; (b) one more pre-registered Doom pass with a changed reward rule
   (for example punishment that does not fall on the sensory connections) and a larger training budget,
   about a day of computing; (c) both. Recommendation: (a). Changing the rule until something learns on the
   same 50 games is how a false positive gets made; Pong is a fresh, pre-registrable test. Three fixes
   should go with it whatever is chosen: exact synaptic scaling, a learning-off baseline run in the same
   sessions as training, and more than one draw of any random yardstick.

## Reproduce

```bash
uv sync --extra fly --extra dev
uv run --extra fly python -m dives.fly_doom.play --arms random,still,reflex,cl_random,fly,fly_mirror,fly_shuffled,fly_steer4,fly_lateral \
    --seeds 1-50 --out dives/2026-fly-connectome-doom/findings/data/episodes.jsonl
uv run --extra fly python -m dives.fly_doom.probe dives/2026-fly-connectome-doom/findings/data/probe.json
uv run --extra fly python -m dives.fly_doom.explore dives/2026-fly-connectome-doom/findings/data
uv run --extra fly python -m dives.fly_doom.analyse dives/2026-fly-connectome-doom
```

Third run (amendment 6: the published rules; they are the default, and `FLY_MODEL=run1` gives the earlier ones):

```bash
uv run --extra fly python -m dives.fly_doom.play --arms random,still,reflex,cl_random,fly,fly_steer4,fly_mirror,fly_shuffled,fly_lateral \
    --seeds 1-50 --workers 8 --out dives/2026-fly-connectome-doom/findings/data/episodes_published.jsonl
uv run --extra fly python -m dives.fly_doom.probe dives/2026-fly-connectome-doom/findings/data/probe_published.json
uv run --extra fly python -m dives.fly_doom.analyse dives/2026-fly-connectome-doom --tag published --ran "8 December 2026"
```

It took about 17 minutes on a 20-thread Linux machine. To reproduce the first two runs as they were, set
`FLY_MODEL=run1` on the commands above and below.

Second run (learning arms). `$ROOT` is a directory outside git for saved connection strengths and full
traces; training must finish before an arm is scored.

```bash
L="uv run --extra fly python -m dives.fly_doom.learn --root $ROOT"
ARMS=fly_rstdp,fly_dish,fly_lateral_rstdp,fly_lateral_dish,worm_rstdp,worm_dish,worm_lateral_rstdp,worm_lateral_dish,generic_rstdp,generic_dish,culture_rstdp,culture_dish
$L --phase train   --arms $ARMS --out $ROOT/episodes_train.jsonl
$L --phase control --arms fly_rstdp,fly_dish,worm_rstdp,worm_dish,culture_rstdp,culture_dish --out $ROOT/episodes_control.jsonl
FLY_VIEW_LOG=$ROOT/view FLY_VIEW_SEEDS=25,29 $L --phase test --arms fly_frozen,worm_frozen,generic_frozen,culture_frozen,$ARMS --out $ROOT/episodes_test.jsonl
FLY_VIEW_LOG=$ROOT/view FLY_VIEW_SEEDS=25,29 $L --phase relog --arms reflex,cl_random --relog-draws 5 --out $ROOT/episodes_relog.jsonl
# exploratory, after the review
$L --phase matched --arms fly_rstdp,fly_dish,worm_rstdp,worm_dish,culture_rstdp,culture_dish --out $ROOT/episodes_matched.jsonl
$L --phase carry   --arms worm_dish --out $ROOT/episodes_carry.jsonl
uv run --extra fly python -m dives.fly_doom.analyse_learning dives/2026-fly-connectome-doom $ROOT
```

The worm wiring file must also be in the local archive (`sources.yaml`). On a busy machine the registered
arms took about four hours and the exploratory runs about two more; the fly arms are most of it. A session that is repeated gives the same rows.

The connectome and annotation files are not in git: they must be in the dive's local archive first (where
from, and their hashes, are in `sources.yaml`). A fly-model episode took one to three minutes on a busy
machine. An episode already in the file is not played again.
