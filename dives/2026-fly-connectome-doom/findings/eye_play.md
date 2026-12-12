# Doom played through the fly model's own eyes

**Exploration, 10 December 2026. Not part of any registered run, and nothing here was written down before
it was tried.** The registered runs fired the fly model's looming detectors by hand, from a software eye
that had already decided which side a fireball was on, and read one steering neuron. [eye.md](eye.md) built a
map of the model's eyes and found that a recorded game shown through it left the looming detectors silent.
This note is about closing that gap: getting the looming pathway to fire from what the eyes are shown, and
playing the game that way. Code: `dives.fly_doom.eye_loom` (one-eye showings), `dives.fly_doom.eye_play`
(the game), `dives.fly_doom.eye_learn` (the same with connections free to change), `dives.fly_doom.eye_score`.
What came next, the models spliced onto each other and onto a language model, is in [moreau.md](moreau.md).
Figures are from `findings/data/eye_looming.json`, `findings/data/eye_play.json` and the game rows in
`findings/data/eye_play_rows.jsonl`.

**To watch one game:** `eye/play.html` replays the longest of the fifty (seed 207, 584 tics) frame by frame: the
game's screen, what each eye column saw, every neuron that fired at its place in the brain (the cells the
software fires among them), the escape neurons and the steps. Built by `dives.fly_doom.eye_film` and
`eye/build_play_view.py`; its figures are in `findings/data/eye_film_207.json`.

**Everything here is a simulation. No living neurons, no CL1, no Cortical Labs account and no spend.**

## The short version

1. **A better place to read the model's answer.** Five kinds of descending neuron that the looming
   detectors reach directly fire hard on the side that is hit. Read instead of the registered steering
   neuron, with the detectors still fired by hand, the model survives 322.0 tics against 245.0.
2. **The looming detector LPLC2 is wired the way the animal's is.** Each cell takes outward motion from
   four sides of its own patch of the eye. Nothing in the software knows that; it is in the wiring data.
3. **With enough motion put in, LPLC2 answers a growing disc more than a shrinking one**
   (130 spikes against 17). eye.md's "the looming detectors did nothing" was, for LPLC2, a matter of how hard the motion cells were driven. It
   answers a passing bar more still, so in this model it is not a clean looming detector.
4. **The other detector, LC4, hears almost nothing from the motion cells.** It listens to cells that
   answer a patch of the eye getting darker. Fire those where the picture darkens and LC4 fires, and so
   do the five descending types, on the same side only.
5. **Played that way, with nothing past the eye fired by hand, the model survives 274.4 tics**
   against 152.8 standing still, 151.2 with its wiring shuffled and 189.9 with its steps reversed. That is
   less than with the detectors fired by hand (322.0) and well short of the software reflex (392.9).
6. **What it is doing is mostly stepping away from the side that got darker.** In the one-eye showings the
   part that reaches the escape neurons runs through LC4, which fires as much for a dark bar going past as
   for a disc growing. No game was played with the darkening cells alone or the motion cells alone.
7. **Letting its connections change did not make it better.** Thirty games of reward for staying unhurt and
   punishment for being hit left it surviving 165.4 tics, down from 274.4. Pulses taken from a
   different game, and fewer of them, did most of the same harm (191.1). A rule with no reward in it changed nothing (275.8).
   It plays with the wiring it came with; this training only wore that down.

## A read-out the looming detectors drive

The registered runs read DNa02, a steering neuron, on the side opposite the stimulus. Looking, with the
detectors fired by hand, for something they drive harder, five descending types stood out: DNp02, DNp03, DNp04, DNp05 and DNp11 (`channels.ESCAPE_TYPES`). They fire
on the same side as the looming detectors that were fired, and not on the other. The rule for the game is then: more spikes in the left group
than the right over the last four tics is a step to the right.

Fifty games, seeds 201 to 250, every arm on the same games. The software eye and the hand-fired detectors
are the registered ones; only what is read differs. Differences are paired by game, with a 95% bootstrap
interval.

- Escape read-out against the registered DNa02 read-out: +77.0 (+37.1 to +120.6) tics.
- Against the same read-out with the steps reversed: +134.0 (+90.9 to +182.8). Against standing still: +169.2 (+125.4 to +218.0).
- Against the registered secondary read-out of four steering types: −19.6 (−53.1 to +11.3). Not shown to differ.
- Against the software reflex, which uses the same looming signal with no neurons: −70.9 (−119.4 to −20.5).
- With the wiring shuffled the five types never fired and the model never stepped (152.8, the same as standing still).

This read-out is close to a relay: the detectors are fired by hand and the five types sit a connection or
two behind them. It shows the signal gets that far with its side intact, and no more. The seeds 101 to 110 were
used to try it before these fifty.

## Where LPLC2's inputs sit

In the animal, an LPLC2 cell answers a dark object growing in its patch of the eye and not one that
merely moves across it. The account in the literature is that its four dendrite branches each take one
direction of motion, and each from the side of the patch where that direction points outward [README
source 21]. On the eye map of eye.md, for the right eye's 102 LPLC2 cells:

- A cell takes about 309.5 of its 995.5 input synapses (medians) from the placed motion cells, T4 and T5.
- The middle of what it takes from each kind of motion cell, measured from the middle of all four, in
  micrometres on the map (towards the back of the eye, up):

| motion cells that prefer | offset towards the back | offset up | LPLC2 cells with enough of them |
|---|---|---|---|
| front to back (T4a, T5a) | 20.52 | -7.67 | 100 |
| back to front (T4b, T5b) | -14.81 | -3.48 | 101 |
| upward (T4c, T5c) | 3.8 | 18.24 | 102 |
| downward (T4d, T5d) | -0.59 | -22.04 | 98 |

Backward motion is taken from the back of the patch, forward motion from the front, upward from the top
and downward from the bottom: each direction from the side where it points away from the middle. That is
the arrangement that answers something growing. LC4 takes far less from the motion cells (39 of 1381.5
synapses) and what it takes shows no such arrangement (offsets under 2 micrometres for the three kinds with
enough cells). No interval is given for these averages, and no shuffled comparison was run.

## One eye, discs and bars

The right eye was shown eye.md's one-second pictures: a dark disc growing, the same disc shrinking, and a
dark bar crossing towards the back, towards the front and upward. Two kinds of cell were fired by software:
the motion cells where the picture moves their way (as in eye.md), and, new here, 3415 "dimming" cells
wherever their column gets darker. Those are the five types LC4 takes most synapses from (Tm2, Tm3, Tm4,
T2, TmY3), each put in the column it hears most from. Everything else is the wiring. Spikes over one
showing, right side:

| fired by software | counted | growing disc | shrinking disc | bar to back | bar to front | bar up |
|---|---|---|---|---|---|---|
| motion cells at 150 a second (the probe's setting) | LPLC2 | 1 | 0 | 1 | 5 | 30 |
| motion cells at 150 a second (the probe's setting) | LC4 | 0 | 0 | 0 | 0 | 0 |
| motion cells at 150 a second (the probe's setting) | the five escape types | 0 | 0 | 0 | 0 | 0 |
| motion cells at 400 | LPLC2 | 130 | 17 | 26 | 91 | 345 |
| motion cells at 400 | LC4 | 0 | 0 | 0 | 0 | 1 |
| motion cells at 400 | the five escape types | 0 | 0 | 0 | 0 | 0 |
| motion cells at 1000 | LPLC2 | 380 | 66 | 150 | 446 | 816 |
| motion cells at 1000 | LC4 | 0 | 0 | 1 | 0 | 30 |
| motion cells at 1000 | the five escape types | 0 | 0 | 0 | 0 | 14 |
| dimming cells only, at 200 | LPLC2 | 0 | 0 | 0 | 0 | 0 |
| dimming cells only, at 200 | LC4 | 588 | 0 | 771 | 781 | 837 |
| dimming cells only, at 200 | the five escape types | 45 | 0 | 67 | 70 | 86 |
| both, as in the game (400 and 400) | LPLC2 | 151 | 17 | 49 | 108 | 392 |
| both, as in the game (400 and 400) | LC4 | 1661 | 0 | 1524 | 1401 | 1571 |
| both, as in the game (400 and 400) | the five escape types | 157 | 0 | 152 | 129 | 173 |

- **Motion alone reaches LPLC2 once the drive is high enough.** At the probe's 150 spikes a second it was
  all but silent; at 400 it gave 130 spikes to the growing disc against 17 to the shrinking one, and at 1000,
  380 against 66. The giant fibre DNp01 fired to the growing disc and not the shrinking one (11 spikes and 0
  at 400, both sides together).
- **It is not specific to looming.** The upward bar drove LPLC2 harder than the growing disc at every rate
  (345 against 130 at 400). The bars are wide and fire more motion cells in all.
- **Motion alone does not reach LC4 or the five escape types.** They need the dimming cells.
- **Dimming alone fires LC4 and, behind it, the escape types on the same side**: 588 LC4 spikes and 45 escape
  spikes for the growing disc, none at all for the shrinking one (a shrinking dark disc darkens nothing),
  and none on the left for any picture. The bars fire them as hard or harder (837 and 86 for the upward bar).

One eye, one network, one draw of the input spikes for each showing. In the dimming-only rows a column
that darkens by a quarter in a step drives its cells fully; in the game rows, by a twelfth. The showings
step every 10 ms and the game every 28.

## The room cast onto the eyes

Doom's screen is a flat picture straight ahead, where this map of the eyes has few columns, and the eyes
are domes that look mostly sideways. So the game was not shown as a screen. Each tic the game reports
where every fireball is in the room; each fireball was drawn as a dark ball of its real size on a bright
ground, and each eye column saw the brightness along the direction it looks. A fireball closing in from
the left covers more and more of the left eye. Only fireballs are drawn: no walls, floor or monsters.

Software then fires the motion cells and the dimming cells as in the showings above (400 spikes a second
each for a fully driven cell; a column that darkens by a twelfth in a tic drives its dimming cells
fully). Nothing past those cells is touched. The five escape types are read as before. The three
strengths were settled on ten other games (seeds 101 to 110) after two tries; that is the only tuning.

## Fifty games through the eyes

Seeds 201 to 250 again, so every arm above is on the same games.

| arm | what sees | mean tics | median | steps left / none / right, per game |
|---|---|---|---|---|
| through the eyes, wiring shuffled | the model's eyes | 151.2 | 133 | 0.2 / 150.9 / 0.2 |
| stands still | none | 152.8 | 133 | 0.0 / 152.8 / 0.0 |
| hand-fired detectors, wiring shuffled, escape read-out | software eye | 152.8 | 133 | 0.0 / 152.8 / 0.0 |
| hand-fired detectors, escape read-out, steps reversed | software eye | 188.0 | 147 | 24.8 / 143.1 / 20.1 |
| through the eyes, steps reversed | the model's eyes | 189.9 | 166.5 | 19.0 / 151.1 / 19.9 |
| random steps | none | 204.6 | 176 | 68.0 / 67.2 / 69.4 |
| hand-fired detectors, DNa02 read-out (the registered fly arm) | software eye | 245.0 | 237 | 13.6 / 212.8 / 18.6 |
| **through the eyes** | the model's eyes | 274.4 | 284.5 | 30.4 / 220.7 / 23.3 |
| hand-fired detectors, escape read-out | software eye | 322.0 | 293 | 54.6 / 216.8 / 50.7 |
| hand-fired detectors, four steering types read (registered, secondary) | software eye | 341.6 | 337.5 | 59.3 / 228.1 / 54.3 |
| software reflex, no neurons | software eye | 392.9 | 354 | 81.0 / 252.6 / 59.2 |

- **Through the eyes against standing still: +121.6 (+98.9 to +143.9) tics.** In 40 of the 50 games it outlived
  standing still, and in the other 10 it did exactly the same.
- **Against the same eyes on shuffled wiring: +123.2 (+100.5 to +145.4).** Shuffled, the escape types all but
  never fired. The result needs the fly's wiring between the eye and the read-out.
- **Against the same model with its steps reversed: +84.5 (+63.4 to +106.0).** The side matters. Reversed against
  random steps: −14.7 (−43.5 to +10.1).
- Against random steps: +69.8 (+36.0 to +102.9). Against the registered fly arm (hand-fired detectors, DNa02): +29.4 (+5.4 to +52.8).
- **It is worse than firing the detectors by hand**: −47.6 (−87.1 to −11.5) against the same read-out, and
  −118.5 (−161.8 to −76.4) against the software reflex. The software eye of the registered runs looks at the
  whole screen and is a better looming detector than this pathway.

Read with the showings above, what plays the game here is mostly **darkening on one side, through LC4, to
that side's escape neurons**. That chain fired as hard for dark bars as for a growing disc, so it is not
shown to tell an approaching fireball from one crossing. LPLC2's looming arrangement is in the wiring, and
LPLC2 does fire in these games' settings, but the escape types did not follow motion input alone.

## Letting it learn

Everything above is the wiring as it comes, with no connection changing. Here the connections on the way
from the fired eye cells to the escape neurons were left free to change: 92679 connections,
1946 of them into the escape neurons and the rest before them. The rules and their settings are the
ones the registered training runs use, with nothing tuned. One difference: a hit's four punishment pulses
are given here in the same instant, where the registered runs space them out.

Three ways of teaching, each for thirty games (seeds 6001 to 6030), starting from the same wiring:

- **Reward and punishment.** A reward pulse after every 35 tics unhurt, four punishment pulses at each
  hit. Reward strengthens the connections that had just been used and punishment weakens them.
- **Another game's reward and punishment.** The same rule, but the pulses come at the moments they came
  in a different game of the arm above (the next one played), so they have nothing to do with what the
  model is doing. This is the control: it says what the pulses do on their own. It got fewer of them,
  because pulses due after its own game had ended were never given: 144 rewards and 35 hits' worth of
  punishment, against 167 and 52 for the arm above.
- **Timing alone.** Connections change with the order in which the two cells fire. No reward, no punishment.

After training the connections were fixed and the fifty games of seeds 201 to 250 played again. The
training columns are tics survived in training minus what the untrained model survives on the same game.

| what teaches | first ten games | middle ten | last ten | all thirty (training minus frozen) | frozen test, mean tics | test against untrained |
|---|---|---|---|---|---|---|
| reward and punishment | −38.2 | −73.6 | −140.1 | −84.0 (−116.8 to −52.6) | 165.4 | −109.0 (−131.3 to −85.8) |
| another game's reward and punishment | +5.2 | −44.2 | −78.6 | −39.2 (−73.2 to −7.0) | 191.1 | −83.3 (−106.8 to −59.6) |
| timing alone | +0.0 | −3.1 | −24.8 | −9.3 (−29.5 to +4.6) | 275.8 | +1.4 (−3.7 to +6.5) |

- **Reward and punishment made it worse, steadily.** By the last ten training games it was surviving
  140.1 tics fewer than the untrained model on the same games. Tested, it averaged 165.4 tics
  against 274.4 untrained, and standing still gets 152.8.
- **It stopped stepping.** Untrained it steps 30.4 times left and 23.3 right in a game. After
  this training, 0.7 and 3.6. It did not learn a wrong move; it lost the one it had.
- **Pulses that had nothing to do with its play did most of the same harm**: 191.1 tics, and 5.3 and
  5.8 steps. Pulses tied to its own play against pulses from another game: −25.7 (−48.5 to −6.1). That
  gap is not a fair measure of what tying the reward to the game does, because the control got about a
  third less punishment. What it does show: with fewer pulses, at moments that meant nothing, most of
  the harm was still done. Nothing here shows reward tied to the game helping.
- **Timing alone changed nothing that shows**: +1.4 (−3.7 to +6.5) tested, and 25 of the thirty training
  games ended on exactly the tic the untrained model's did.

What moved in the wiring: under reward and punishment the connections into the escape neurons ended
between 0.206 and 1.159 of their starting strength (0.436 to 1.118 with another game's pulses, 0.971 to 1.03
with timing alone), and the connections before them between 0.0 and 3.0 (0.18 to 1.775, and 0.685 to 1.344). Averaged
over all of them the strength did not fall (the mean ratio stayed at 0.9999 or above); single neurons
may still have lost some.

**Why it hurts is not settled.** The second registered run also saw reward training quieten networks
([readout.md](readout.md), "Why reward training switched brains off") and put it down to punishment landing
on the connections that carry the warning. Here the control's punishments did not come at its own hits,
and it lost most of its dodging too. So punishment timed to the model's own hits is not needed for the
harm. Whether the pulses still fell mostly on the warning connections was not looked at. Change by itself
is not the harm: timing alone moved more connections than either and did none.

So the answer to "can it learn the game" is, for these rules: no. The model dodges because of how the fly
is wired, and thirty games of this teaching took that away instead of adding to it. One training run for
each way, one set of settings, thirty games. A gentler rule, or one that changed fewer connections, might
do differently; that was not tried.

## What this does not show

- **Not that the model sees Doom.** It is shown dark balls on a blank ground, placed by the game's own
  report of where the fireballs are. The software still does the eye's first steps: it decides where the
  picture moves and where it darkens.
- **Not looming detection.** In the one-eye showings the pathway that reaches the escape neurons answers
  darkening, whatever its shape.
- **Not a registered result.** The read-out, the cells to fire and the strengths were chosen today, by
  looking. One network, one shuffled wiring, fifty games.
- **Not a better player than before.** The registered secondary read-out with hand-fired detectors
  (341.6) and the software reflex (392.9) both do better.
- **Not that a fly model cannot learn.** Three rules as they stood, one run each, thirty games, no tuning.
- **Not why the training hurt.** The control was not matched for the number of pulses.
- **Nothing about a living fly.**

## Reproduce

The wiring files must be in the dive's local archive (`sources.yaml`), and the fly network built as for the
registered runs. `D` is any folder for the rows.

```sh
P="uv run --extra fly python -m"
$P dives.fly_doom.eye_loom --side right --out findings/data/eye_looming.json
$P dives.fly_doom.play --arms still,random,reflex,fly,fly_steer4,fly_escape,fly_escape_swapped,fly_shuffled_escape --seeds 201-250 --out $D/hand.jsonl
$P dives.fly_doom.eye_play --arms eyes,eyes_swapped,eyes_shuffled --seeds 201-250 --out $D/eyes.jsonl
$P dives.fly_doom.eye_play --arms eyes --seeds 6001-6030 --out $D/eyes_train.jsonl    # the untrained yardstick
$P dives.fly_doom.eye_learn --arm eyes_rstdp --phase train --out $D/rstdp.jsonl --weights $D/rstdp.npy
$P dives.fly_doom.eye_learn --arm eyes_rstdp --phase test  --out $D/rstdp.jsonl --weights $D/rstdp.npy
$P dives.fly_doom.eye_learn --arm eyes_rstdp_sham --phase train --outcomes-from $D/rstdp.jsonl --out $D/sham.jsonl --weights $D/sham.npy
$P dives.fly_doom.eye_learn --arm eyes_rstdp_sham --phase test  --out $D/sham.jsonl --weights $D/sham.npy
$P dives.fly_doom.eye_learn --arm eyes_stdp --phase train --out $D/stdp.jsonl --weights $D/stdp.npy
$P dives.fly_doom.eye_learn --arm eyes_stdp --phase test  --out $D/stdp.jsonl --weights $D/stdp.npy
$P dives.fly_doom.eye_score --rows $D/*.jsonl --weights $D/*.json --out findings/data/eye_play.json
```

The trained connection strengths are not in git; only what changed in them is (the `weights` part of
`eye_play.json`). A game takes one to three minutes on a busy machine. Played again, a game gives the same row.
