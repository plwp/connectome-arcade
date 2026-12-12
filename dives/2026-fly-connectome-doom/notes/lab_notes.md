# Lab notes: fly connectome dive

A running log for writing this up later. Newest entry last. Each entry says what was asked, what was done,
what came out, what went wrong, and what is still open. **"Reviewed" means the write-up it points to went
through a review and a pull request. "Scratch" means a quick look, not stored, not tested, not reviewed:
treat those numbers as leads.** Everything is a simulation; no living neurons.

Written by Claude, the AI assistant that did the work with Pat. "I" below is the assistant, and the mistakes
recorded are the assistant's.

## 10 December 2026

### 1. An escape read-out, and the game through the model's own eyes (reviewed, PR 141)

- **Asked:** stop firing the looming detectors by hand. Get them to fire from what the eyes see. The eye
  is a dome; perhaps put the eye in 3D space.
- **Done:** the room's fireballs are cast onto both eyes as dark balls (not Doom's flat screen). Software
  fires motion cells and "dimming" cells at each eye column. Five escape-related descending types are read
  in place of DNa02.
- **Result:** 274.4 tics against 152.8 standing still (50 games). Below hand-fired detectors (322.0) and
  the software reflex (392.9). Shuffled wiring: 151.2. Steps reversed: 189.9.
- **What it turned out to be:** darkening on one side, through LC4, to that side's escape neurons. Fires as
  hard for a passing dark bar as for a growing disc. Not looming detection.
- **Dead ends:** motion input alone reaches LPLC2 (once driven hard) but all but none of it reaches the
  escape neurons (14 spikes in one showing at the hardest drive). Light put
  in at the photoreceptors goes nowhere in this model (eye.md).
- **Tuning, to own up to:** three input strengths, settled on ten pilot games (seeds 101 to 110) after two tries.
- **Where:** `findings/eye_play.md`, data `findings/data/eye_play.json`, `eye_play_rows.jsonl`, `eye_looming.json`.

### 2. Letting it learn (reviewed, PR 141)

- **Asked:** whether the model has plasticity. Set learning up for the through-the-eyes game, with a control of
  stimulation unconnected to the game.
- **Done:** 92,679 connections between the fired eye cells and the escape neurons left free to change.
  Three ways, 30 training games each, then 50 test games with the connections fixed: reward and
  punishment; the same pulses taken from a different game (control); timing alone.
- **Result:** reward and punishment 165.4 (untrained 274.4). Control 191.1. Timing alone 275.8.
- **How it failed:** it stopped stepping (from about 30 left and 23 right a game to about 1 and 4).
- **A mistake caught on the way:** the first control replayed the *same* game's pulses. The model has no
  dice of its own, so that reproduced the reward run exactly. Fixed by using the next game's pulses.
- **Caught in review:** the control got about a third less punishment (pulses due after its own game ended
  were never given), so "tying reward to the game made it slightly worse" is not a fair reading. Also my
  first explanation of why training hurts overreached; the write-up now says it is not settled.
- **Open:** why training hurts. A dose-matched control. Gentler rules. Fewer changeable connections.

### 3. A page that replays one game (reviewed, PR 142)

- `eye/play.html`: seed 207, the longest of the fifty (584 tics against 243 standing still). Cherry-picked
  and labelled so. Shows the screen, what each column saw, the cells the software fires, the whole brain,
  the escape neurons and the steps.
- **Worth knowing for the post:** it is a quiet watch. Nothing reaches the escape neurons for the first
  five seconds, and darkening often fires LC4 with no step following.
- About 3% of the "software-fired" cells' spikes are the wiring's own (125,779 spikes, 121,657 pulses).

### 4. Can it dream? Of electric sheep? (reviewed, PR 143)

- **Asked:** do the visual neurons go the other way; can the fly be made to dream; make it dream of
  electric sheep.
- **Done:** fired the 524 "visual centrifugal" neurons (brain to optic lobe) with the eyes shown nothing.
  Read each eye column's Mi1 cell as a lit column.
- **Result:** gently (100 spikes a second, 0.3 s): 4 of 1,580 columns. Whole central brain, gently: 1.
  Hard (400 a second, 0.5 s): 303 and 285 columns, nearly the same ones on a second draw.
- **The twist:** four neurons do all of it (type OA-AL2b2, two a side). Without them: no column. Alone:
  394 and 388. Shuffled wiring: 51 and 44.
- **The sheep:** 15 sets of the four, a sheep outline at 216 placements. Best likeness 0.184 (1 is the
  sheep). A plain oval: 0.196. Random scatter within each eye reaches 0.199. No sheep.
- **Caught in review, twice:** (a) I first said the 0.184 was "one eye brighter than the other". Wrong: the
  lit columns are a little denser in the middle of the eye; the chance test now deals columns out within
  each eye. (b) I called the four "octopamine neurons". That rests on the type name only. The FlyWire
  table predicts acetylcholine for all four, which is why the model treats them as fast and exciting. Not
  checked against a source. **Check this before the post.**
- **Where:** `findings/dream.md`, `findings/data/dream.json`, `findings/charts/dream.png`.

### 5. Is the information loss too much, or did we just not crack it? (scratch)

The question after the sheep. A quick look, not stored or reviewed:

- Each of the 524 feedback neurons was fired alone (200 a second, 0.2 s). 406 fired nothing else at all.
  118 fired something; 96 of those fired cells in the optic lobes.
- Those 96 reach 1,987 optic-lobe cells between them (mostly wide-field types: Lawf2, Mi13, Dm12, Am, and
  unnamed cells; 109 Mi1).
- A typical neuron's reach is spread over about three quarters of its whole optic lobe (median 0.76 of the
  lobe's spread; the tightest 0.33). Median 8.5 cells reached, up to 425.
- Counting independent patterns among the 96 footprints: about 10 that matter (participation ratio 10.3),
  30 to cover 90% of the variation.
- **Reading:** probably both. This suggests the feedback in this model is coarse: tens of broad patterns,
  against 1,580 columns. If that holds, more effort on the same neurons would not draw a sheep. But only the feedback class was tried, one at a time and all together, with one cell type read as the
  picture. Not tried: searching over sets of neurons anywhere in the brain; reading a deeper layer as the
  picture; shaping a picture that is already on the eyes (which is what feedback more plausibly does).

### 6. A 3D page for the dream (this PR)

- `eye/dream.html`: the whole brain turning, the feedback neurons firing, the columns lighting, in slow
  motion (20 times slower). Three showings: gently, hard, the four alone. A button lays the sheep over the eyes.
- Built by `dives.fly_doom.dream --film` and `eye/build_dream_view.py`.

### 7. Leads, not yet acted on (web research by an assistant; sources at the end; verify before quoting)

**Running this on other hardware.**

- The whole FlyWire model has reportedly been run on Intel Loihi 2 (a Sandia preprint, 2025): 12 chips,
  about 18 times faster than real time at a 0.1 ms step, falling below real time when activity is dense.
  Not hardware one can buy.
- On a consumer GPU (RTX 4070), an open benchmark reports about 2 times real time with GeNN.
- Nobody was found to have published the whole fly model on an FPGA. The nearest is a 2,200-neuron fly
  olfactory circuit on a small Artix-7 board.
- The assistant's estimates (not sourced): the 15 million connections need about 60 MB, far more than a
  cheap FPGA holds on chip, so they would sit in external memory; a Kria KV260 (about US$250) is the
  best-value board; expect months of part-time work and a result slower than a GPU.
- The worm (302 neurons) fits on a US$30 to 80 board or a microcontroller. It has driven Lego and Arduino
  robots before, with simplified models.
- **Suggested order:** fly on a GPU first; worm on a small FPGA as the first hardware project.

**Other animals' wiring maps.**

- Whole fly, brain plus nerve cord: the male CNS (Janelia, v1.0 June 2026, 166,691 neurons, CC-BY, flat
  files) and BANC (female, 2026, CC-BY). Two preprints already run spiking models of these in a simulated body.
- Fruit fly larva brain (Winding 2023): 3,016 neurons, laptop-sized, a ready table, and no whole-brain
  spiking simulation found. No transmitter signs in the table.
- More worms: C. elegans male; eight animals from birth to adult (Witvliet 2021, nerve ring only); a
  second nematode species (Pristionchus, 2025).
- Small sea creatures: Platynereis larva (2025) and Ciona larva (2016); signs mostly unknown.
- Not usable yet: larval zebrafish (access restricted until late 2027), mouse and human (fragments, mostly
  unproofread).

Sources as given by the assistant (not checked further): arxiv.org/abs/2508.16792 (Loihi 2);
github.com/eonsystemspbc/fly-brain (GPU benchmark); frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2024.1384336
(fly olfactory FPGA); arxiv.org/abs/2405.02019 (microcircuit on one FPGA); github.com/nategri/nematoduino;
male-cns.janelia.org; doi.org/10.7910/DVN/7WTH1N (BANC); arxiv.org/abs/2610.33881 and arxiv.org/abs/2611.31644
(whole-CNS spiking preprints); networks.skewed.de/net/fly_larva (larva table); doi.org/10.1126/science.add9330
(Winding 2023); zenodo.org/records/5637219 (Witvliet); wormwiring.org; elifesciences.org/reviewed-preprints/97769
(Platynereis); elifesciences.org/articles/16962 (Ciona).

### Housekeeping

- Reviews for PRs 141 to 143 and this one were by a fresh Claude reviewer given the diff, not the usual
  cross-family review, as agreed for this blog material on 10 December.
- Still running at the time of writing: the registered Doom third learning pass and the fly's 36 Pong
  sessions. Not scored, not looked at.

## 8. Moreau: splicing the models (10 December, evening)

Write-up: `findings/moreau.md`. Code: `moreau.py`, `cyborg.py`, `speak.py`, `worm_says.py`, `worm_voice.py`,
`moreau_score.py`, `worm_chat.py`.

**How it went, in order.**

- Pat's idea: splice the animal models into one, maybe bolt on an artificial net, and see whether the fly
  could be made to speak through a language model. The dream page was judged not worth having had; it
  stays in the repo.
- First try, fly eyes onto worm muscles in Doom. Six pilot games (seeds 101 to 106) showed it stepping
  right only. Run on the 50 test games anyway with two controls. It lost to the fly alone and the
  scrambled worm did as well as the real one.
- Pat asked to slow down and talk it through. Points made in that talk: every join is ours, so a chimera
  that plays well mostly shows a well-chosen join; a trained net on top needs a control for whether the
  brain adds anything; a language model voicing the fly would be a ventriloquist.
- Pat then proposed wiring worm neurons into a small language model, first to see what comes out, then
  into chosen concepts. Agreed framing: a toy, but with one test that can fail. Touch only sensors, read
  only outputs, and compare with shuffled wiring.
- Five-minute check first: does poking the worm's sensors reach its movement neurons? At 100 spikes a
  second touch does, smell does not, and harsh touch (ASH) only weakly. At 200 almost anything that fires
  enough trips the same burst. 100 was the first rate tried and is the one reported; 200 is given beside it.
- Control changed on the way: the dive's usual worm control only swaps left and right, which leaves this
  read-out untouched, so the control here deals every connection a new target (20 shuffles).
- Language model, first attempt: GPT-2 small with a direction from 12 pairs of sentences. With made-up
  inputs it wrote "from from from" one way and "to to to" the other: the direction had picked up the
  joining words. No worm was put through it.
- Second attempt: Qwen2.5 1.5B Instruct, direction taken at the last word of matched sentences ending
  "retreat" or "advance". With made-up inputs it wrote "the tiny mouse scurries away in terror" one way and
  "sets off to explore" the other. Joining words were taken out of the scoring lists at this point, before
  any worm. Strength 0.4 chosen by reading.
- Then the worm, once, with three draws a question. The reviewer pointed out that the leans were means
  of three all-or-nothing draws, that the text comparison with shuffled worms used mixed dice, and that
  shuffled worms lean backwards too when they fire. Rerun with 20 draws a question, five text draws for
  the real worm and one of its own for each shuffled worm. The first run's table is in the git history
  of this branch only. The rerun weakened two rows (back touch, carbon dioxide) and kept four.
- Pat asked about the pain sensor. Agreed wording: it is the worm's pain sensor (ASH, its nociceptor),
  and the write-up says plainly that nothing is hurt and that the text is not a report of feeling. A
  grander closing thought on the theme was offered and turned down as too hammy.
- Pat asked to talk to the worm live. First page had a text box; since the worm cannot read, it was
  rebuilt with no typing: a drawing of the worm to touch, buttons for the other senses, and the language
  model speaking one line each time (`worm_chat.py`). Served on the home network for an evening.

**Worth knowing for the blog.**

- The honest size of the effect: for the touches that get through, the score (retreat words less go-on
  words in every hundred) moves from about 0.1 to about 2.5. Roughly, retreat words go up by a bit over
  one in a hundred and go-on words down by a bit under one. You see it in the count and in some
  sentences, not all.
- In the live page the worm rings: left running, a gentle smell straight after a touch set off the full
  burst. Seen a few times, not measured.
- The worm model has one word. It says it for touch at either end.
- The fly model's answers are distinct for each sense and the same for every smell, and we can translate
  one of them.
- Cyborg arms were still running when this was written.

**Not done / open.**

- Why the worm model's burst always favours the backward motor neurons (is it just that the backward
  command neuron is the biggest hub?).
- The same trick with the fly: looming to "jump" is the obvious first wire.
- A dictionary of ready-made concept directions (the published kind) instead of one we made from 64
  pairs of sentences.
- The scattered-wiring arm is one random draw.

### The worm page, second pass (10 December, late)

- Asked for: the moving worm in a little enclosure, the look of the other pages, and a view of how the
  worm is rigged to the language model.
- `eye/worm_chat.html` (served by `worm_chat.py`): a dish with the worm crawling in it and his 299 neurons
  drawn inside him at their places along the body (cell-body positions from OpenWorm c302, already in the
  Pong dive). Tap nose, front or back to touch. A second panel walks the five steps from poke to sentence
  with the live numbers, and prints the two lines the language model is shown every time.
- Drawn, not simulated: the idle crawl. When poked, the half second of firing is replayed over about four
  seconds and he moves by the difference of the two motor rates.
- A bug on the way: his starting pose was longer than the dish is wide, so he began half outside it.

### The worm page, third pass: dropped frames (10 December, late)

- Pat said the page looked jaggy. I took that as jagged edges and sharpened the drawing (full screen
  resolution, one outline, shorter steps). He meant it was losing frames. Wrong problem solved first.
- The real cause: the worm only changed position when he had slid a whole spine step, which at idle was
  two or three times a second in the first version. The browser was drawing sixty frames a second of a
  worm standing still between hops.
- Fix: he slides between spine points every frame, and eases into a change of speed. Drawing made
  cheaper too: no blur, every dot of one colour drawn in one go, screen resolution capped at 2x.
- Checked in a phone-sized headless browser: his head moves on every one of 150 frames, idle and poked;
  200,000 steps without touching the wall.

## 9. The long Doom training run comes in (10 December, night)

- The third learning pass finished at 18:46 after about a day and a half: 36,160 games. Scored once, with
  the scoring code that was written and tested before the run.
- First time anything has passed the test for learning. Worm and culture pass under the DishBrain
  protocol. The fly rose over training more than either and then missed the second half of the test
  because its interval's low end landed on 0.0. Painful, and it stays a miss: the rule was written first.
- Reward training switched brains off again. The reward-trained worm did not step once in 100 games.
- I did not trust "the worm learned" on the survival number alone, so I went to the per-tic records the
  job kept. The trained worm steps twice as often when a warning arrives and is worse at choosing the
  side. Nearly all its steps are to the right, trained or not. So: it learned to move when something is
  coming. That is real, and smaller than the headline.
- The test that says "its real wiring is why" also passed for the worm. It rests on one of the two
  scrambled twins; against the other, neither trained worm is shown to be ahead.
- The trained worm ends level with a stream of random spikes. The untrained worm was below it.
- My first draft got the explaining wrong and the reviewer caught it. I had said the scrambled worm steps
  both ways (it is two brains stepping opposite ways, pooled), that only the fly got better aimed (its aim
  is unchanged, it just steps more), and I had not looked at the two cultures apart: neither passes both
  halves of the test alone. The registered verdicts stand. The story around them got smaller and truer.
  Lesson: with two replicates, look at each before explaining the pair.
- One thing I did during the run that the plan did not say: on the morning of the 10th I restarted the
  job with five sessions at a time, not two, to get it finished. Recorded as a departure in amendment 9.
- Owed: the cross-family review the plan promised (Codex is out until the 15th), and a repeat on fresh
  seeds before any of this is leaned on.

## 10. The cyborg's games come in (11 December, after midnight)

- All three arms finished: a small trained net reading the fly model's output neurons (303 tics), the same
  on shuffled wiring (278), and a net reading only the cells the eye fires (292). No difference shown
  between any pair.
- The reviewer's best point: every one of these nets is reading the eye at most one connection on. The
  test never reached the brain's deeper wiring, so it cannot praise or dismiss it.
- The one worth a line in the blog: the shuffled fly model stands still when read by the fly's own
  steering neurons, and survives 278 when read by a trained net. Shuffled is not the same as empty. A
  learner bolted on the end will find the signal wherever it lands. That is the caution for every
  "brain plays game" demo with a trained decoder on the back, ours included.
- An oddity I have not run down: the two brain-reading nets report the same fit to the training data to
  four places (0.8509) though their cells and games differ. The scored games do not depend on that
  figure, and it is left out of the write-up.

## 11. The fly finishes its Pong sessions (11 December, before dawn)

- 36 twenty-minute sessions, a day and a half of machine time. Scored by the rules set beforehand: the
  fly did not learn Pong in either motor arrangement.
- The surprise is in the arrangement we called "swapped". There the fly returns 99.6% of balls with its
  connections frozen. One unbroken rally of 203 hits, session after session. The other way round it
  returns 14%, a third of what random twitching manages.
- I first guessed a paddle stuck at a wall with the ball on a loop. The traces say otherwise: the paddle
  ranges over the whole court and follows the ball (correlation +0.8 to +0.9; straight, −0.5 to −0.6).
- It is the same wiring that dodged fireballs in Doom: something on one side, turn away. Wire "away" to
  the paddle one way and it flees the ball; wire it the other and it chases. Whoever picks which neuron
  means "up" picks whether the fly is hopeless or a champion. Good Mythbusters material: a perfect Pong
  score with no learning anywhere.
- The scoring handled it honestly by refusing: rally-length tests need rallies that end, and these did
  not. The share-of-balls-returned tests could be scored and showed nothing.
- Same departure as the Doom run: restarted on the 10th with more sessions at a time to finish sooner.

## 12. Giving the worm more to say (11 December, afternoon)

- Pat asked whether backing off was the only thing hooked in. It was. I proposed turning as the second.
- Turning missed, and the miss was on the language-model side. The worm does drive its head motor neurons
  for smells and not touches. The "turning" direction I found in the model does nothing to the text.
- Pat's suggestion was the good one: do not only wire outputs. Reading one connection inside, a smell or
  salt lights eight interneurons and never reaches a muscle. The muscles-only worm was throwing that away.
- Then three failed directions in a row for "noticing", each stopped by a no-worm gate. The funniest
  failure: push the model toward "noticing" as the opposite of "unaware" and it says "I'm sorry, but I need
  more context". It noticed something missing from the question. Worth a line in the post.
- What worked was not guessing the opposite: sort the model's own answers by whether they mention
  smelling or searching, and take the difference. With the worm, that hook passed cleanly.
- Pat asked whether I had a concept map of the model. No: two hand-found arrows. Offered a model with a
  published dictionary; Pat preferred staying on this one and finding things. So: a rough map (16
  directions; the biggest is "assistant or storyteller"), then Pat's idea of talking to the model about
  each topic and seeing what lights up. That gave seven steerable topics out of nine. Danger does not
  steer: what lights up when the model writes about danger is mostly its own hedging.
- Pat ruled pain out before the run finished: the worm is headed for a public page and is not to be given
  a way to say it hurts. Removed from the wiring and written into the code so it stays out.
- The honest shape of the result: the worm keeps two families apart, touch and everything chemical. It
  does not keep smell, salt and warmth apart, because they share cells one connection in. I could have
  wired each sensory neuron straight to its concept and got a perfectly sorted worm; a shuffled worm
  would have done as well, so it would have been me talking.
- Side effect of where the directions came from: sentences about small animals. Push "warmth" and you get
  kittens by the fireplace.
- Found while trying the page: left running, the worm model never settles after one touch. It backs away
  for good. The old page had this too and I had described it as "easier to set off". Every poke now
  starts from rest.
- Pat asked for the hard/soft choice to go. Each sense now gets the rate it needs to register at all.
- On the page: back, food, touch (at half size; at full size the worm was being petted). A touched worm
  now says things like "I curl up into a tiny ball when disturbed"; a smelled one goes looking for food.

## 12 December 2026: one panel off the fly's-eyes game page

- Pat asked for the "cells the software fires" panel to go from `eye/play.html`. Gone. Those cells still
  show as dots in the whole-brain panel and are counted in the totals table. The code that worked out
  their glow is still in the page and draws nothing; a test holds the page's playback functions to the
  Doom page's line for line, so it was left.
