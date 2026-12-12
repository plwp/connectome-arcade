# Can the fly model be made to dream?

**Exploration, 10 December 2026. An aside, tried once; not part of any registered run.** The question was
whether the model's visual wiring runs the other way: fire neurons deep in the brain, show the eyes nothing,
and see whether a picture turns up on the eyes. And then whether it could be made to dream of a sheep.
Code: `dives.fly_doom.dream`. Figures are from `findings/data/dream.json`.

**To watch it:** `eye/dream.html` replays three of the showings in slow motion, with the whole brain turning
and the eye columns lighting (built by `dives.fly_doom.dream --film` and `eye/build_dream_view.py`). What was
tried afterwards, and what is still open, is in [the lab notes](../notes/lab_notes.md).

**Everything here is a simulation. No living neurons.**

## The short version

1. **The wiring does run backwards.** The FlyWire table marks 524 neurons as carrying signals from the
   central brain into the optic lobes.
2. **Fired gently, they put nothing on the eyes.** Nor does firing the whole central brain.
3. **Fired hard, they light about three eye columns in eight, nearly the same ones on a second try.** All
   of it comes from four neurons of one type. Without those four, no column lights.
4. **It is not a picture, and with these four it cannot be steered into one.** The lit columns are spread
   over both eyes, a little thicker towards the middle of each. Four neurons give fifteen things the model
   can "dream", and the one nearest a sheep is no more like a sheep than like a plain oval.
5. **What the four are is not settled.** Their type's name marks them as octopamine cells, a slow signal
   that changes how cells respond. The wiring table's own guess at their transmitter is a fast one, and
   that is how the model treats them. If the name is right, the lit columns are where that signal lands,
   not something seen.

## What was fired and what was read

Fired: the table's "visual centrifugal" neurons, each given random spikes with the eyes shown nothing.
Two strengths: 100 spikes a second for 0.3 seconds, and 400 a second for half a second. Read: the Mi1 cell
of each of the 1,580 eye columns of [eye.md](eye.md). A spike in a column's Mi1 is a lit column.

## Nothing, then a scatter

- **Gently, the 524 neurons lit 4 of the 1,580 columns.** The central brain's 32,384 neurons, all fired at
  that strength, lit 1 column.
- **Hard, they lit 303 of the left eye's 787 columns and 285 of the right eye's 793.**
- **Nearly the same columns on a second try.** With a second draw of the input spikes, 295 of the 303 lit again on the
  left and 276 of the 285 on the right.
- **Four neurons do all of it.** They are the four cells of type OA-AL2b2, two a side. With every feedback
  neuron but those four fired, no column lit. The four by themselves lit more: 394 and 388. The other
  feedback neurons hold some of it back.
- **Which columns light goes with how many synapses a column takes straight from the four**: a lit column's
  Mi1 takes a median of 18 against 10 for an unlit one on the left, and 19 against 11 on the right.
- **With the wiring shuffled** the same firing lit 51 and 44 columns. The scatter is the fly's wiring.

![What lit](charts/dream.png)

## The sheep

Each of the four, fired alone, lights between 27 and 85 columns of an eye, more in the eye of its own side.
The other 520 feedback neurons, fired together, light none. So what was tried is every set of the four:
fifteen sets. Single neurons among the 520, other rates, and the central brain fired hard were not tried.

A sheep's outline (body, head, four legs, tail) was laid over the eyes at 216 places, sizes and facings, and
each of the fifteen pictures compared with it. Likeness here is the correlation between two yes-or-no
pictures over the columns: 1 is the sheep, 0 is no relation.

- The best was **0.184**, for the two left-side neurons with a large sheep in the middle of the left eye.
  62 of the sheep's 143 columns were lit, where 213 of that eye's 787 were lit in all.
- A plain oval of about the sheep's size did as well: 0.196. What matched is a patch, not a sheep.
- One whole eye lit and the other dark scores 0.176 with the same pictures.
- By chance: the same fifteen pictures with each eye's lit columns dealt out at random within that eye,
  searched the same way 200 times, gave a median of 0.118 and at most 0.199; 1 of the 200 was at least as
  like a sheep as the real one. So the real pictures are at the edge of what scatter gives. The lit columns
  are a little thicker in the middle of the eye, and a big shape put there catches more of them.

**No sheep.** Not electric ones either.

## What this does not show

- **Not that flies do not dream.** The model has no activity of its own, no sleep, and no chemistry. It
  sits silent until something is fired.
- **Not what octopamine does to a fly's eye.** The four are of type OA-AL2b2, a name given to octopamine
  cells, and we have not checked that against a source. The FlyWire table's predicted transmitter for all
  four is acetylcholine, so the model counts their synapses as fast and exciting. The whole result hangs
  on these four cells and on that choice.
- **Not that feedback cannot shape what a fly sees.** Fired hard, the feedback neurons set 8,595 other neurons
  firing; in a first look, not stored, most were in the optic lobes and few were column cells. What they do to a picture
  that is already there was not tried.
- **Not that no set of neurons could draw on the eyes.** Only the feedback neurons were tried, and only sets
  of the four that light columns.
- **One network, one way of firing, two draws, one cell type read as the picture, and one drawing of a sheep.**

## Reproduce

```sh
uv run --extra fly python -m dives.fly_doom.dream --out findings/data/dream.json --chart findings/charts/dream.png
```

About a minute. The wiring files must be in the dive's local archive (`sources.yaml`).
