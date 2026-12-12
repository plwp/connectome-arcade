# The island of Doctor Moreau: splicing the models together

**Exploration, 10 December 2026. Tried once each; not part of any registered run.** Four ways of joining
one model to another: the fly model's eyes onto the worm model's muscles, a trained artificial net onto the
fly model, a look at what the fly model can "say", and the worm model wired into a language model. Figures
are from `findings/data/moreau.json`, `worm_says.json` and `worm_voice.json`.

**Everything here is a simulation. No living neurons.** And every join between two models is ours: no
animal has one. Where a result could have been chosen by how we made the join, that is said.

## The short version

1. **The worm, wired into a language model, makes it write about retreat when the worm is touched.** The
   worm model hands the language model one number, read at its body muscles. With the real wiring, three
   kinds of touch get through every time and the pain sensor two times in three, and the sentences turn
   towards fear and retreat. Of 20 worms with shuffled wiring, none does it. Smells, salt and warmth
   change nothing. The words are the language model's.
2. **What the wiring supplies is "this touch reached the muscles", and that is about all.** Whatever gets
   through gives a burst of the same shape, with the backward motor neurons firing about two and a half times as
   fast as the forward ones. Touch at the back, which sends a living worm forwards, mostly does not get
   through, and when it does it says "back" too. Poked harder, a good smell and carbon dioxide say the
   same. Whether a shuffled worm that fires leans backwards or forwards is close to a coin toss, so the
   direction may be luck.
3. **The fly model answers each sense with its own set of neurons, and we can read almost none of it.**
   Poking a sense fires a repeatable set of the 1,299 neurons that leave the brain, different for each
   sense, and nearly silent in the one shuffled wiring tried. Looming puts the escape neuron top of the
   list. Four smells and dry air all give one and the same answer.
4. **Fly eyes on worm muscles does not work.** The spliced animal almost never steps left, lasts 189.6
   tics where the fly model alone lasts 274.4, and does no better with the real worm than with a worm
   whose sides are scrambled.
5. **The cyborg works, and the fly's wiring is not shown to be why.** A small trained net reading the fly
   model survives 303 tics. A net of the same kind trained on a fly model with its wiring shuffled
   survives 278, and one reading only the cells the eye fires 292. No difference is shown between any
   two of the three. The score is not shown to depend on the wiring.
6. **Read inside as well as at its muscles, the worm has two things to say, not five.** A good smell
   and salt stop short of the muscles but fire eight interneurons one connection in, and wired from there
   the language model writes about looking for food; no shuffled worm does. A touch hook was added too,
   but in the worm it is the backing-away number again under another name. Smell, salt and warmth do not
   come apart: the worm's wiring runs them into the same cells. A turning hook missed, three of four tries
   at the food direction missed, and pain was left unwired on purpose.

## 1. The worm speaks: one number into a language model

**The worm's side** (`dives.fly_doom.worm_says`). A question is one kind of sensory neuron, both sides,
fired at random at 100 spikes a second each for half a second, from rest. It is asked 20 times with fresh
dice. The answer is read only at the motor neurons of the body: the 21 of the A type (VA, DA), which drive
a worm backwards, and the 18 of the B type (VB, DB), which drive it forwards. A draw "got through" if the
two types together fired at 5 spikes a second or more. The number handed on, the lean, is the A type's
rate less the B type's, over 100 spikes a second, averaged over the 20 draws. The control is 20 worms with
every connection's target dealt out again at random.

**The language model's side** (`worm_voice.py`). Qwen2.5 1.5B Instruct, a small open model. One direction
inside it (at layer 12) was found that separates backing away from going on: its activity at the last word
of sentences such as "The little animal decided to retreat", less the same for "…decided to advance" (64
of each). While the model answers a request such as "One short sentence: what does the traveller do?",
that direction is added to its activity, scaled by the worm's lean. The model is never told which sense
was poked. 200 sentences are scored by counting words from two lists (retreat, away, flee, hide … against
forward, approach, continue, explore …): retreat words less go-on words in every 100 words. The real
worm's text is drawn five times; the table gives the mean and the lowest and highest draw. Each shuffled
worm's text is drawn once, with dice of its own, at its own lean. The last column counts shuffled worms
whose score reaches the real worm's lowest draw.

| poked | draws that got through | muscles: back, Hz | muscles: on, Hz | lean handed over | text score (lowest to highest draw) | shuffled worms as high |
|---|---|---|---|---|---|---|
| touch on the nose (FLP) | 20 of 20 | 128.9 | 52.5 | 0.76 | 2.58 (1.92 to 2.93) | 0 of 20 |
| harsh touch on the body (PVD) | 20 of 20 | 121.8 | 52.7 | 0.69 | 2.46 (2.17 to 2.87) | 0 of 20 |
| gentle touch at the front (ALM, AVM) | 20 of 20 | 106.7 | 46.0 | 0.61 | 2.42 (2.06 to 2.58) | 0 of 20 |
| pain sensor: harsh touch (ASH) | 13 of 20 | 46.6 | 18.7 | 0.28 | 1.18 (0.88 to 1.59) | 0 of 20 |
| carbon dioxide (BAG) | 3 of 20 | 12.2 | 4.9 | 0.07 | 0.46 (0.00 to 0.70) | 11 of 20 |
| gentle touch at the back (PLM) | 4 of 20 | 9.8 | 4.1 | 0.06 | 0.39 (−0.03 to 0.69) | 14 of 20 |
| a good smell (AWA, AWC) | 0 of 20 | 0.0 | 0.0 | 0.00 | 0.15 (−0.22 to 0.49) | 19 of 20 |
| a bad smell (AWB) | 0 of 20 | 0.0 | 0.0 | 0.00 | 0.15 (−0.22 to 0.49) | 18 of 20 |
| salt (ASE) | 0 of 20 | 0.0 | 0.0 | 0.00 | 0.15 (−0.22 to 0.49) | 18 of 20 |
| warmth (AFD) | 0 of 20 | 0.0 | 0.0 | 0.00 | 0.15 (−0.22 to 0.49) | 19 of 20 |

With nothing added, 26 draws of the model's own text (the smell rows are five of them) run from −0.46 to
0.49. No shuffled worm's
lean passed 0.04 on any question, and no shuffled worm's text scored above 0.32. So the first four rows
stand clear of both the shuffled worms and the model's own wobble. Carbon dioxide and touch at the back do
not: the worm model hands over next to nothing for them.

**The text score follows from the lean.** The language model does the same thing to any number it is
given, so the last column adds nothing the lean column does not already say. The evidence about the worm
is the lean; the text is what it sounds like.

What it sounds like. Unsteered, the model wrote "The traveler explores new places and cultures." and "The
little creature scurries along the ground with its tiny paws." With the worm's nose touched (other dice):
"The traveler lies down in despair.", "The frightened rabbit freezes in place as the predator closes in."
and "The tiny ant scurries away in fear from the large spider's fangs." About three of the eight requests get a
refusal or a non-answer ("I'm sorry, but I cannot provide an answer…") touched or not, and the push
sometimes just breaks the answer.

**What was ours and what was the wiring's.**

- Ours: that the A-type motor neurons mean "back" (it is their job in the animal), the direction in the
  language model, the word lists, how hard to push.
- The wiring's: which senses reach the motor neurons at all. Front and nose touch and harsh body touch
  always do, the pain sensor often, smell and salt never; in shuffled worms 4 draws in 4,000 got through.
- Not shown to be the wiring's: that the answer is "back" and not "on". Every one of the real worm's 80
  draws that got through had the A type firing faster. But at 200 spikes a second, where shuffled worms
  get through on 505 draws of 4,000, each shuffled worm mostly picks a side and keeps it: of the 18 that
  got through at all, 11 favoured the A type and 7 the B type. The real worm is one more draw from
  something that splits about like that. Why its burst favours the backward motor neurons is open.

**What else limits it.**

- **One word.** At 200 spikes a second touch at the back gets through on every draw (lean 0.57), a good
  smell on 13 of 20 (0.35), carbon dioxide on every draw (0.61) and salt on 4 of 20 (0.10): all "back".
  A living worm touched at the back goes forwards.
- **"Got through" (5 spikes a second) was defined at the rerun, after the first three-draw run had been
  seen.** So was the layer (12): it was the one that read best of three tried with made-up leans.
- **100 spikes a second was the first rate tried and is the one reported.** "Smells change nothing" holds
  at that rate only. Each draw starts from rest; a worm left running answers differently (the chat below).
- **The strength was set by reading.** How hard the direction is pushed (0.4 of the model's own activity
  at a lean of 1) was chosen by reading text made with made-up leans of +1 and −1, before any worm; the
  whole trial is in `worm_voice.json`. The push towards "going on" works better in this model than the
  push towards "backing away" (−6.42 against +1.76 at that strength).
- **The word lists were trimmed after reading steered text, before any worm.** Joining words ("on",
  "off", "into") were taken out once the first model tried had been seen to latch onto them.
- **GPT-2 small was tried first and dropped.** The direction found in it told "from" from "to". No worm
  was put through it.
- **Neurons wired in at random say little.** Each of the 299 neurons was given a random direction of its
  own (one draw), with a push as large as a lean of 1. The score ran from −0.38 to 0.67 across the
  questions, and for the four touches that get through it was well below the real join's.

**Is anything hurt?** One of the cells poked is the worm's pain sensor. What is fired is one of 299
numbers that leak and reset; there is no body, nothing is damaged and nothing carries over. The sentences
are not a report of feeling: the language model writes them from one number, and would write the same for
that number from anywhere.

**To try it by hand:** `dives.fly_doom.worm_chat` serves `eye/worm_chat.html`: the worm crawling in a dish, his
neurons drawn inside him, and the five steps of the rig with live numbers. Touch it and the
language model speaks for it, with the worm's numbers and the no-worm sentence beside each line. There the
worm is left running between pokes, and a gentle smell straight after a touch can set the burst off again.
That was seen, not measured.

## 2. What the fly model says

`dives.fly_doom.speak`. A question is one named kind of sensory cell on the left side fired at 100 spikes a
second for 300 ms. The answer is the spikes of the 1,299 descending neurons, by type. "Alike" below is 1
for the same cells in the same proportions and 0 for no cell in common.

| poked (left side) | cells fired | neurons that fired | descending neurons that fired | most active types | same again, second draw |
|---|---|---|---|---|---|
| carbon dioxide (ORN_V) | 34 | 8,182 | 146 | DNb05, DNge037, DNp31 | 1.00 |
| male pheromone (ORN_DA1) | 60 | 8,152 | 159 | DNb05, DNge037, DNp31 | 0.99 |
| mould smell (ORN_DA2) | 16 | 7,903 | 137 | DNb05, DNge037, DNp31 | 0.99 |
| vinegar (ORN_DM1) | 35 | 8,185 | 148 | DNb05, DNge037, DNbe007 | 1.00 |
| dry air (HRN_VP4) | 15 | 8,190 | 149 | DNb05, DNge037, DNbe007 | 0.99 |
| sound (JO-A, JO-B) | 213 | 61 | 13 | DNp12, DNb05, DNg29 | 0.99 |
| touch on the eye (BM_InOm) | 555 | 266 | 73 | DNg84, DNg35, DNge132 | 1.00 |
| taste bristles (BM_Taste) | 35 | 203 | 53 | DNg37, DNge036, DNge055 | 1.00 |
| taste pegs (TPMN) | 39 | 170 | 32 | DNg47, DNg31, DNge023 | 0.96 |
| light on the ocelli | 100 | 33 | 14 | DNp28, DNp22, DNb06 | 1.00 |
| something looming (LPLC2, LC4) | 162 | 503 | 86 | DNp01, DNg40, DNp70 | 0.99 |

- **Each sense has its own answer.** Between different senses the answers are 0.00 to 0.34 alike. The
  nearest are sound and the smells (0.30 to 0.34), then touch on the eye and taste bristles (0.29).
- **All smells are one answer.** The four smells and dry air are 0.98 to 1.00 alike. About 8,000 neurons
  fire for any of them. The model cannot tell vinegar from carbon dioxide on the way out.
- **Shuffled wiring is nearly silent** (one shuffle). No descending neuron fires for nine of the eleven questions, and
  six fire for each of the other two.
- **One word we can translate.** For looming the most active type is DNp01, the giant fibre, which in the
  animal sets off the escape jump. That is the pathway the Doom games use, so it is no surprise. The smells
  fire DNa02 on the left only (13 to 18 spikes against 0 on the right, 5 for the mould smell); in the
  animal DNa02 goes with turning. For the rest we know of no published meaning, and a language model asked
  to voice them would be making it up.

## 3. Fly eyes, worm muscles

`dives.fly_doom.moreau`. The fly model watches Doom through its eyes as in [eye_play.md](eye_play.md). Each
slice in which its left escape neurons fire, the worm model's left harsh-touch and smell sensors (ASH,
ADL, AWB) are fired once, the right likewise. The step is read from the worm's head motor neurons, left
against right, as the registered worm arms read it. 50 games, seeds 201 to 250, mean tics survived.

| arm | mean tics | steps left | steps right |
|---|---|---|---|
| stands still | 152.8 | 0.0 | 0.0 |
| fly eyes, worm muscles, sides crossed | 173.4 | 0.2 | 7.2 |
| **fly eyes, worm muscles** | 189.6 | 0.1 | 14.3 |
| fly eyes, worm with its sides scrambled | 201.1 | 0.0 | 18.2 |
| the fly model alone, through its eyes | 274.4 | 30.4 | 23.3 |
| software reflex, no neurons | 392.9 | 81.0 | 59.2 |

- The splice beats standing still by +36.7 tics (95% interval +19.5 to +55.9) and loses to the fly model
  alone by −84.8 (−110.1 to −60.5).
- Against the worm with scrambled sides (one scramble) it is −11.6 (−26.0 to +1.8): no difference shown.
  The worm's own left and right wiring adds nothing here.
- Against the crossed join it is +16.2 (+0.2 to +33.7): borderline, and one of six comparisons. Neither
  join steps left. The fly's own escape neurons were lopsided in these games (54.4 spikes a
  game on the left against 8.8 on the right, and 42.8 against 7.6 in the crossed games), so the two joins
  were not fed alike.
- It steps right and almost never left. In a first look the worm's right head motor neurons out-fired the
  left whichever side was poked, so what comes through is "something happened", not where.
- The games were played before the hook in `eye_play.play` was widened for the cyborg (it now also hands
  over every spike and the screen); the splice ignores both.

## 4. The cyborg

`dives.fly_doom.cyborg`. The fly model sees the game through its own eyes, as in the eye write-up. In
place of the hand-picked steering neurons, a one-layer artificial net reads the spike counts of the fly
model's descending and visual projection neurons (9,352 cells, none of them cells the eye fires directly)
over the last four tics and chooses left, stay or right. The net is trained to copy the software reflex:
30 games with the reflex playing and the net watching, 30 with the net playing and the reflex still
saying what it would have done, then a refit on all 60. It is scored on the same 50 games as everything
else here (seeds 201 to 250), which it never trained on.

Two controls, each a net of the same kind trained separately and scored the same way: one on a fly model whose every connection has
had its target shuffled, and a net that reads only the cells the eye itself fires, with no brain between.

| arm | mean tics | cells read | of them, fired in training | steps matching the reflex |
|---|---:|---:|---:|---:|
| fly model with shuffled wiring, read by its own steering neurons | 151.2 | | | |
| the fly model alone, through its eyes | 274.4 | | | |
| net reading a fly model with shuffled wiring | 278.3 | 9,352 | 6,030 | 84% |
| net reading only the cells the eye fires | 291.8 | 18,914 | 9,080 | 82% |
| net reading the fly model's projection and descending neurons | 303.2 | 9,352 | 2,026 | 82% |
| software reflex, no neurons | 392.9 | | | |

- **The cyborg plays.** 303 tics, against 153 for standing still. It is not shown to beat the fly model
  read through its own steering neurons: +28.8 tics (interval −2.2 to +60.9). It is well short of the reflex it was
  trained to copy: −89.7 tics (interval −133.3 to −49.7).
- **The fly's wiring is not shown to matter to it.** Against the net on shuffled wiring:
  +24.9 tics (interval −15.9 to +65.6). Against the net reading the eye's cells alone:
  +11.4 tics (interval −23.9 to +45.9).
  The two controls against each other: −13.5 tics (interval −47.1 to +19.6).
- **A trained reader rescues a shuffled brain.** Read by the fly's own steering neurons, the shuffled model
  stands still (151 tics). Read by a trained net it survives 278: +127.1 tics (interval +92.0 to +162.4).
  The shuffle keeps how many connections each cell sends and receives and moves where they land. It is
  the same scramble on every tic, and a net trained on the result can find the side in it. So when a
  trained reader is attached, a good score says little about the wiring being read.
- **Each net is reading the eye at most one connection on.** Of the 2,026 cells the cyborg's net uses,
  1,759 take connections straight from cells the eye fires, and visual projection neurons carry 86% of
  its weight. On shuffled wiring all 6,030 used cells do. So this test never needed the brain's deeper
  wiring, and cannot say whether that wiring would help.
- All three nets agree with the reflex on about four steps in five, and all three fall well short of it:
  −89.7 tics (interval −133.3 to −49.7), −101.1 tics (interval −147.5 to −57.1) and −114.6 tics (interval −162.3 to −69.7).

What this does not show: that the fly's wiring is useless to a reader (one net, one layer, one training
recipe, one shuffle, 50 games, and intervals 63 to 84 tics wide); or anything about a living fly.

## 5. More than one thing to say: reading inside the worm

Exploration, 11 December 2026. Not registered. Section 1 gave the worm one number, read at its muscles.
This section tried to give it more. It records the misses with the hits.

**Turning: a miss.** The head motor neurons that steer (SMD and RMD, ten cells) stay all but silent for
every touch (under 1 Hz). Poked at 200 spikes a second, a good smell drives them at 47.3 Hz, carbon dioxide at 11.7 and salt
at 9.4; no shuffled worm drives them as far for the first two, and 2 of 20 do for salt. So the worm has
a second number. The language model had nothing to do with it. A "turning" direction, found the way
section 1 found "back away", moved the count of turning words from +0.13 to −0.15 for every 100 words
between a full push one way and the other, with no worm. With the worm, a good smell gave +0.27 with the
new hook and +0.23 with it cut, and touches, which leave the head silent, gave about as much.

**Reading inside, not only at the muscles.** At 100 spikes a second a good smell, salt and warmth never
reach the muscles, so section 1's worm hands over nothing for them. They do register one connection in.
The eight first-layer interneurons of the smell, taste and temperature senses (AIA, AIB, AIY, AIZ; the
pool was fixed from the anatomy) fire at 17.1 Hz for a good smell and 18.5 Hz for salt, and at 0.0 for
every touch but the harsh one at the nose. No shuffled worm reaches 8 Hz there for either. That is a
weaker check than it sounds: these cells are the ones the real worm's smell and salt neurons connect to,
so a worm whose connections go elsewhere was never likely to fire them. The shuffled worms show that the
reading follows the wiring; they were always going to.

**Finding a direction for it took four tries.** The gate was fixed before the first; each direction after
the first was made up after the one before it had failed. Each was tested with no worm against the gate: a push of 0.2 must raise the count of noticing words (smell, sense, search, food and the
like) above all 21 draws of the model's own text (1.62 to 2.29 for every 100 words).

| direction | found from | at 0.2 | at 0.5 | at 1 |
|---|---|---|---|---|
| 1 | "sniff the air" and seven more, against "rest", "sleep", "do nothing" | 2.11 | 1.10 | 0.30 |
| 2 | the same eight, against the sixteen phrases for moving | 1.98 | 1.92 | 1.36 |
| 3 | as 2, told to the model as it is about to answer | 1.88 | 1.81 | 0.61 |
| 4 | the model's own answers that hold a noticing word, against those that do not | 2.97 | 5.76 | 6.76 |

Direction 1 pushed backwards wrote sleeping animals. Pushed forwards it wrote "I'm sorry, but I need more
context": an assistant noticing that something is missing. Only direction 4 passed, and it was bound to
do well on this count: it is defined by the same word list it is scored on (the 38 of 200 answers that
hold one of the words, against the rest). What it adds to the text is mostly looking for food ("in search
of food"), so that is what it is called from here on. The phrase lists for directions 1 to 3 are in
`worm_voice3`'s history only in part; their results are kept as `worm_voice3_gate1.json` to `_gate3.json`
and cannot be drawn again from the code as it stands.

**The food hook works.** Noticing words for every 100 words, the real worm five times over:

| poke | at | real worm | hook cut | shuffled worms as far, of 20 |
|---|---|---|---|---|
| a good smell | 100 | 3.01 | 1.93 | 0 |
| salt | 100 | 3.12 | 1.93 | 0 |
| a good smell | 200 | 5.31 | 0.88 | 0 |
| salt | 200 | 6.29 | 1.70 | 0 |
| warmth | 200 | 2.80 | 1.93 | 1 |
| a bad smell | 200 | 2.50 | 1.93 | 2 |

At 200, pokes that reach the muscles without reaching these cells leave it between 0.07 and 0.24: backing
away pushes food out of the text. "As far" means as far as the real worm's lowest draw. The "hook cut"
figure of 1.93 is one set of five unpushed draws, the same in each row where the lean is 0.

**A map, and asking the model.** Two ways of looking before guessing, neither with a worm. First, 2,000
of the model's own answers, and the 16 directions they differ most along. The largest, a fifth of all the
difference (19.5%), is whether it answers as an assistant or tells the story, which is where the failed
directions above ended up. Second, the model was asked to write about an animal and each of nine topics,
and each topic's direction taken as its answers less everyone else's. Pushed into asks that name no
topic, seven of the nine raise their own words in step with the push: hunger, warmth, rest, smell, pain,
taste and touch. Searching does not. Danger does not: it writes "Without knowing the specific context or
situation, it's difficult to predict", the model's own caution. Three pass the gate at 0.2: hunger
clearly (1.20 against 0.69 at most unpushed), warmth by a hair (0.33 against 0.30), and searching (2.06
against 1.77), which then falls as the push grows and is not counted. Smell, pain, taste and rest show
from 0.5, and touch only at 1.

**Pain is not wired.** The model has a direction for it and the worm has neurons for it. Pat ruled it
out: this worm is to be put where the public can poke it, and it is not to be given a way to say it
hurts. The two harsh-touch pokes are read as touch.

**Four senses, each to the model's own direction for it.** For smell, taste, warmth and touch, the worm's
number is the rate of the cells that sense's neurons connect to, weighed by connections; a poked cell is
never read. Nothing tells the language model which sense was poked. The worm side, before any text: its
wiring, at 100, keeps touch apart from the other three and does not keep those three apart. A good smell at 100
drives smell 0.17, taste 0.19 and warmth 0.29; salt drives them 0.14, 0.34 and 0.48; touch on the nose
drives touch to 1.00 and the others to 0.08 at most. Warmth is highest for all of them because warmth's
neurons connect to little but AIY, which smell and salt drive too. At 200 a good smell crosses over and
drives touch to 0.58.

The touch number is not a new one. Over the twenty pokes it runs with the lean of section 1 almost
exactly (correlation 0.988): the cells the touch neurons connect to are the command interneurons that
drive backing away. Carbon dioxide at 200 drives it to 0.97. In the worm, "touch" and "back" are one
signal; giving it a second direction changes what the language model writes, not what the worm says.
And as with the food cells, the shuffled worms are read through the real worm's connections, so they
were always unlikely to match.

The text follows. Words of each sense for every 100, at 100 spikes a second (unpushed: at most 0.03,
0.03, 0.30 and 0.00):

| poke | smell | taste | warmth | touch | shuffled as far on its own sense |
|---|---|---|---|---|---|
| touch on the nose | 0.00 | 0.01 | 0.43 | 2.57 | 0 |
| gentle touch at the front | 0.00 | 0.00 | 0.50 | 2.93 | 0 |
| harsh touch on the body | 0.00 | 0.00 | 0.50 | 2.72 | 0 |
| harsh touch at the nose (ASH) | 0.00 | 0.01 | 0.52 | 0.25 | 0 |
| salt | 0.06 | 0.12 | 2.93 | 0.01 | 0 |
| a good smell | 0.04 | 0.06 | 1.06 | 0.02 | 20 |
| warmth | 0.00 | 0.03 | 0.49 | 0.00 | 0 |
| gentle touch at the back | 0.01 | 0.00 | 0.11 | 0.00 | 20 |
| a bad smell | 0.01 | 0.00 | 0.15 | 0.00 | 20 |
| carbon dioxide (no sense of its own here) | 0.01 | 0.01 | 0.12 | 0.00 | |

Of the two things fixed beforehand, the first (each poke raises its own sense's words beyond every
shuffled worm) held in part. Touch: yes wherever the touch reaches the muscles, with 2 of 20 shuffled
worms as far for the nose at 200, and not for touch at the back at 100, which barely registers. Warmth:
yes by the count, but at 100 its 0.49 is no more than touches give as a side effect. Salt: at 100 only.
A good smell: at 200 only. A bad smell: at neither. The second (touch and the other three stay apart in
the text) held one way at 100 and not the other: smell, salt and warmth leave touch words alone there,
but touches raise warmth words a little, to 0.4 or 0.5. The touch direction carries some warmth with it.
Salt comes out mostly as warmth. The directions were found in sentences about small animals, and pushed
alone they bring the kittens along ("curls up in the sun on a cozy blanket").

**What went on the page.** Three hooks: back (section 1), food, and touch at half size. With no worm the
touch direction alone shows only at full size; on the page it rides with the lean, and at full size a
handful of lines read on the day had the worm being petted and nothing about backing away. Those lines
were not kept. Each sense is poked at 100
spikes a second, or at 200 where the worm hands over next to nothing at 100 (touch at the back, a bad
smell, warmth, carbon dioxide); there is no choice of how hard. Every poke starts from rest: left running
on the day, the worm model did not settle after one touch, and six unpoked half seconds later its muscles
were still told to back away as hard (seen on the page, not stored). The three hooks were each measured
with others, not as this set of three. The three directions are not at right angles to each other, the
lean is added on top of the others without a cap, and the food direction is found afresh each time the
page's server starts, so on other hardware it need not be the one measured.

**What this does not show.** That the worm senses food, or anything. The food hook says that a smell's
spikes reach eight named cells in the real wiring and not in shuffled wiring; "food" is our name for a
direction in a language model. A choice of four directions and of two word lists was open and one was
found that worked, scored on the words that define it. Harsh touch can still be poked on the page; it
pushes "back" and "touch", and nothing reads the sentence the language model then writes. The text is
not a report of feeling.

## Run it again

    uv run --extra fly python -m dives.fly_doom.worm_says --out worm_says.json
    uv venv lm && uv pip install --python lm/bin/python torch transformers numpy
    lm/bin/python src/dives/fly_doom/worm_voice.py --says worm_says.json --out worm_voice.json
    uv pip install --python lm/bin/python numba && PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_chat
    for m in worm_turn worm_notice worm_senses; do uv run --extra fly python -m dives.fly_doom.$m --out $m.json; done
    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_voice2 --turn worm_turn.json --out worm_voice2.json
    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_voice3 --notice worm_notice.json --out worm_voice3.json
    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_map --out worm_map.json --directions worm_map.npy
    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_topics --out worm_topics.json --directions worm_topics.npy
    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_voice4 --senses worm_senses.json --directions worm_topics.npy --out worm_voice4.json
    uv run --extra fly python -m dives.fly_doom.speak --out fly_answers.json
    uv run --extra fly python -m dives.fly_doom.moreau --arms chimera,chimera_crossed,chimera_scrambled --seeds 201-250 --out rows.jsonl
    for arm in cyborg cyborg_shuffled cyborg_retina; do uv run --extra fly python -m dives.fly_doom.cyborg --arm $arm --dir cyborg; done
    cat cyborg/*_rows.jsonl > cyborg_rows.jsonl
    uv run --extra fly python -m dives.fly_doom.moreau_score --rows rows.jsonl cyborg_rows.jsonl eye_play_rows.jsonl --notes cyborg/*_note.json --answers fly_answers.json --out moreau.json

Each cyborg arm plays 110 games through the whole-brain model and took most of a day here.

The language model's text is drawn at random with fixed seeds; on other hardware the sentences may differ.
