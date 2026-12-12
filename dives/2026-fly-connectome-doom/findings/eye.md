# A map from a picture to the fly's eye, and what the model does with a picture

**Exploration, 9 and 10 December 2026. Not part of any registered run.** The registered Doom runs fed the
fly model through a software eye that fires four small groups of looming detectors (README section 2).
Section 6 of the README lists "drive T4 and T5 cells directly using the column maps" as a way to take it
further. This is a first attempt at that, with the column map recovered from the open wiring data instead
of the maps behind FlyWire's sign-in. Code: `dives.fly_doom.eye` (the map) and `dives.fly_doom.eye_probe`
(pictures shown through it), `dives.fly_doom.eye_doom` (game footage shown through it). Numbers below are
from `findings/data/eye_probe_right.json` and `findings/data/eye_doom_fly_29.json`. Replays are at
`eye/index.html` (bars and discs), `eye/doom.html` (Doom footage) and `eye/play.html` (a game the model
played through its eyes; see eye_play.md). An aside on firing the brain's feedback neurons with the eyes shown nothing is in
[dream.md](dream.md).

## The short version

1. **A usable map of the right eye can be read off the wiring.** 793 columns, each with a direction it
   looks in. The check that it hangs together: the four kinds of motion cell give two opposite pairs of
   directions on it, and the two eyes come out as mirror images.
2. **Light shown to the model's photoreceptors goes nowhere.** About 600,000 input spikes a showing, and
   not one spike in a motion cell.
3. **Driving the first relay cells makes motion cells fire, but they do not tell directions apart.** This
   model does not compute motion from its wiring.
4. **Feeding motion in at the motion cells, the wiring behind them does something recognisable.** The
   three wide-field horizontal cells (HS) fire to a bar moving front to back and hardly at all to the
   same bar moving back to front, which is what those cells are known for in real flies. Nothing in the
   software tells them which way to prefer.
5. **The looming detectors did nothing with it.** LPLC2 gave one spike to a growing disc and LC4 none.
   (Later the same day: that was the strength of the drive and the choice of cells to fire. See
   [eye_play.md](eye_play.md), where the game is played through these eyes.)
6. **Shown a recorded game of Doom, the same holds.** The horizontal cells fire when the picture sweeps
   past; the looming detectors and the steering neuron stay all but silent.

## The map

An eye is built of columns, one for each point it looks at. The wiring data gives every neuron a type and
one marker point, and no column number. The columns were recovered like this:

- Each column has one Mi1 cell: 793 on the right. Those are the columns.
- A lamina cell L1 belongs to the column of the Mi1 it gives most synapses to; a photoreceptor (R1-6) to
  the column of the L1 it favours; an L2 to the column most of its photoreceptors belong to; a Tm1 to the
  column of the L2 it hears most. A Tm1 whose L2 has no place goes instead to the column of the Mi1 it
  shares most synapses with (25 of the right eye's Tm1 cells; a Tm1 placed through its L2 keeps a column
  against one placed this way). Where two cells claim one column, the one with more synapses behind its
  claim holds it, and only a cell that holds a place passes its column on.
- A motion cell belongs to the column of the Mi1 (T4) or Tm1 (T5) it hears most.

| right eye | placed |
|---|---|
| columns (Mi1) | 793 |
| with an L1 | 778 |
| with an L2 | 759 |
| with a Tm1 | 756 |
| with at least one photoreceptor | 768 |
| photoreceptors placed | 3420 |
| T4a, T4b, T4c, T4d | 734, 751, 842, 776 |
| T5a, T5b, T5c, T5d | 724, 748, 753, 713 |

**Where each column looks.** The Mi1 marker points lie on a dome. A sphere was fitted to it (radius 112.7
micrometres; the points sit 12.1 micrometres off it, one standard deviation), and a column's place on the
dome was taken as its direction.

**Which way round.** On a T4 cell's dendrite, input from Mi9 sits at the tips and input from Mi4 at the
base, and the cell's preferred direction runs from shaft to base (Takemura et al. 2017, eLife 6:e24394).
So the offset from a T4 cell's Mi9 inputs to its Mi4 inputs points the way it prefers. T4a prefers front
to back, T4b back to front, T4c upward, T4d downward (same paper). Averaged over about 700 cells of each
kind, in micrometres along the map's (back, up):

| kind | cells | offset (back, up) |
|---|---|---|
| T4a | 703 | 7.13, -0.79 |
| T4b | 720 | -8.79, 0.41 |
| T4c | 777 | -1.74, 8.13 |
| T4d | 722 | -1.74, -9.12 |

T4a and T4b point opposite ways (cosine -1.00), T4c and T4d nearly so (-0.92). Nothing forced that: "back"
was defined from a and b, "up" from c and d, and each pair could have come out at any angle. The up-down
kinds share a small offset towards the front (-1.74), which the map removes by using differences. The
left eye, built the same way, has the opposite handedness, as a mirror image should.

**What is assumed, not measured.** The angle between two columns on the dome is taken as the angle
between their lines of sight, and the middle of each eye is taken to look 70 degrees to its side on the
horizon. A real eye is not a sphere and the true optical axes were not used. Single cells are noisy: a
single T4's offset agrees with its kind's average direction only loosely (0.50 to 0.64 on a scale where
1 is perfect), so the map's orientation rests on the averages.

**The left eye is poorer in this data.** It has 787 columns but only 453 could be given an L2 and 325
have no photoreceptor placed. Through the L2 alone only 443 columns got a Tm1, and so only about 430 T5
cells of each kind had a place. The Mi1 route above is what mends that: 289 more Tm1 cells placed, 732 in
all, and 710 to 729 T5 cells of each kind. The bar-and-disc probe used the right eye only; the Doom
footage further down uses both.

## Pictures shown through the map

Six one-second pictures were shown to the right eye: a dark bar 15 degrees wide crossing a bright field
front to back, back to front, upward and downward; a dark disc growing from 5 to 60 degrees; the same
disc shrinking. Each was put into the model at three depths, with learning off:

- **photoreceptors**: each column's R1-6 fire in proportion to the brightness it sees;
- **relays**: a column's Mi1 fires when it brightens and its Tm1 when it darkens;
- **motion cells**: software works out which way the picture is moving at each column and fires the T4
  (brightening) and T5 (darkening) cells of that column that prefer that direction.

Each showing was repeated five times. The model has no chance in it here, so repeats differ only in which
input spikes the dice gave; intervals are 95% over those five repeats and say nothing about other eyes or
other flies. A **direction index** is (spikes to the cell's own direction less spikes to the opposite one)
over their sum: 1 is perfect preference, 0 none, negative the wrong way.

| depth | direction index: T4a | T4b | T4c | T4d | T5 |
|---|---|---|---|---|---|
| photoreceptors | no spikes | no spikes | no spikes | no spikes | no spikes |
| relays | 0.045 (-0.003 to 0.092) | -0.056 (-0.134 to 0.021) | 0.052 (0.024 to 0.079) | -0.056 (-0.083 to -0.029) | next to no spikes |
| motion cells | 0.870 (0.861 to 0.880) | 0.832 (0.820 to 0.844) | 0.921 (0.916 to 0.927) | 0.940 (0.933 to 0.946) | 0.836 to 0.921 |

- **Photoreceptors.** About three million input spikes a bar, summed over the five repeats, and no motion
  cell fired. In this model a photoreceptor's output does not carry through the lamina.
- **Relays.** T4 cells fire (T4a: 1814 spikes to the bar moving back, 1659 to the bar moving front, over
  five repeats). The indexes are a few hundredths, two of the four are negative and two of the four
  intervals take in zero: every kind fired a little more to the backward and upward bars, whichever it
  should prefer. That is a small unevenness in the showing, not direction selectivity. T5 cells stayed
  all but silent (22 spikes over every showing): Tm1 alone does not drive them here.
- **Motion cells.** The index is high because the software put it there. It is below 1 because the
  columns do not sit on a tidy grid: the slope of brightness at a column is fitted through its six
  nearest neighbours, and on a real, uneven patch of dome that fit is a little off, so a bar moving
  upward also fires some front-to-back cells (T4a: 22618 spikes to the bar moving back, 4524 to the bar
  moving up, 1569 to the bar moving front). Every motion-cell spike at this depth is one the software
  asked for. This row is a check on the map and the implant, not a finding about the fly.

## What the wiring does downstream of the motion cells

With motion fed in at T4 and T5, these cells further into the brain were counted (spikes over the five
repeats). None of them is driven by the software.

| cells | bar to back | bar to front | bar up | bar down | growing | shrinking | back-over-front index |
|---|---|---|---|---|---|---|---|
| HSN (1 cell) | 463 | 35 | 97 | 90 | 52 | 181 | 0.860 (0.831 to 0.888) |
| HSE (1 cell) | 519 | 10 | 106 | 84 | 71 | 85 | 0.962 (0.938 to 0.986) |
| HSS (1 cell) | 154 | 0 | 0 | 0 | 0 | 0 | 1.000 |
| LPLC2 (102 cells) | 3 | 18 | 126 | 3 | 1 | 0 | -0.787 (-1.031 to -0.543) |
| DNa02, steering (1 cell) | 11 | 42 | 2 | 0 | 0 | 0 | -0.599 (-0.896 to -0.301) |

- **The horizontal cells prefer front to back**, as HS cells do in real flies. In the model this follows
  from which motion cells reach them: the software knows nothing about HS. They also fire, less, to
  bars moving up and down; some of that is the uneven-grid leak described above.
- **The looming detectors did not respond to looming.** LPLC2's 102 cells gave 1 spike to the growing
  disc and 0 to the shrinking one, and 126 to an upward bar. LC4, the other looming detector the
  registered runs used, did not fire at all. (A first version of the motion implant, which drove cells
  hard for motion at right angles to their own, showed a few dozen LPLC2 spikes to the growing disc.
  That went away when the implant was fixed, so it was the implant.)
- **The steering neuron DNa02** fired more to the bar moving front than back (42 against 11), on
  few spikes.
- With the relays driven instead, almost nothing downstream fired: the giant fibre DNp01 gave 12 to
  32 spikes to each bar and none of the cells above gave more than two.

## Doom footage through both eyes

One recorded game was shown to both eyes: game 29 of the registered fly arm's replay viewer, 402 frames,
which the registered model played through its software eye. The frame was placed straight ahead and
stretched to 180 degrees wide; each column saw the brightness where it looks and black off the screen
(470 of the left eye's 787 columns and 484 of the right's 793 look at the screen). Motion was put in at
the motion cells, as in the last row above, one frame to a game tic of 28 ms. Learning was off and nothing
the model did reached the game. One showing, one seed.

| cells | left | right |
|---|---|---|
| motion cells (T4 and T5), fired by the software | 15695 | 29346 |
| HS (3 cells a side) | 26 | 202 |
| LPLC2 (108 left, 102 right) | 0 | 5 |
| LC4 (54 left, 50 right) | 0 | 0 |
| DNa02, steering (1 a side) | 0 | 2 |
| DNp01, giant fibre (1 a side) | 0 | 0 |

- **The horizontal cells fire when the picture sweeps past.** Nearly all of what came out of the wiring
  is HS spikes, in bursts on the frames where the motion cells were busiest. On the right, 152 of the 202
  spikes fell in the 40 frames with most motion.
- **The looming detectors and the steering neuron stayed all but silent**, through a game with fireballs
  in it. The registered runs fired LPLC2 and LC4 by hand and read DNa02 as the turn; fed through the map,
  the wiring passed next to nothing to any of them.
- **The right side got twice the motion, and that is the footage, not the eyes.** The right half of the
  screen changes more from frame to frame in this game. Shown flipped left to right
  (`findings/data/eye_doom_fly_29_mirror.json`), the motion goes with it: 28466 motion spikes on the left
  and 16096 on the right, and HS 156 on the left against 62 on the right. The HS counts do not swap
  exactly (202 and 26 one way round, 156 and 62 the other). One showing each way cannot say why: the
  two eyes' maps differ, and each showing draws its own input spikes.
- **Every HS spike fell in a frame where the registered run's software eye was signalling on that side**
  (26 of 26 on the left, 202 of 202 on the right). That is weaker than it sounds: the software eye was
  signalling in 235 and 270 of the 402 frames. Both follow how much the picture is changing on their side.
  It does not show that HS sees what the software eye was built to see.

- **Across the whole brain, almost all of the firing is what the software put in.** The recording keeps
  every spike of all 138639 neurons of the model, and the replay lights each at its place in the FlyWire map
  (it draws every neuron that fired and a sample of those that did not). 4724 of them fired at least once, for 48804 spikes. 45041 of the spikes are the motion cells the
  software fired (4298 of the 12046 motion cells). The wiring carried 3763 spikes into 426 other
  neurons: the 6 HS cells, 3 looming detectors, one steering neuron and 416 neurons not followed here.

The gap between the two eyes in the replay, straight ahead, is the assumed 70 degree eye centre: few
columns of this map look forward.

## What this does not show

- **Not that the model sees.** The only depth at which direction survives is the one where software
  computes the direction. What the wiring adds is the pooling after that.
- **Not a game played.** The Doom footage above is a recording shown to the model. Nothing the model did
  reached the game, and the looming detectors the registered runs steered by stayed silent. A game played
  through the eyes, with more put in at the eye, is in [eye_play.md](eye_play.md).
- **One network, one draw of everything but the input spikes.** No shuffled-wiring control was run, so
  "the HS preference comes from the wiring" rests on the software's ignorance of HS, not on a control.
- **Nothing about a living fly.**
