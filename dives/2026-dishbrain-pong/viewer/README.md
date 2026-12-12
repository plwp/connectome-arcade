# Replay viewer: the game and the neurons, tic by tic

`index.html` replays scored Pong sessions beside the neurons that played them: the court, the site the
game is pulsing, the stimulation after a hit or a miss, and every drawn neuron flashing as it fires. Open it
from a local web server (`python -m http.server` in this directory); it needs only the files in `data/` and
two web fonts.

Pat, on the task: "Id love to see the game and neurons in real time".

**The page shows the second pass** (seed 201, the game as Cortical Labs ran it; README amendment A1). The
first pass's recordings (seed 1) were shown until the second pass was scored; its archive is described
below and the second pass's is laid out the same way under `run2/`, `view2/` and `snapshots2/`.

**Two recordings are not registered sessions.** "Worm, wired by its head sensors" is the worm found by the
tinkering after the second pass ([findings/exploration.md](../findings/exploration.md)) and confirmed on
fresh seeds (README amendment A2): seed 9700 under the paper's feedback, with learning off and with it on.
`build/make_explore.py` plays the two again through the exploration harness with every spike kept, and
stops unless each is its stored session (`findings/data/confirm_a2.jsonl`) hit for hit.

## What is recorded, and where

Every session the runner plays leaves a per-tic trace. Three sessions were also played again with every
spike logged; those are the ones the page shows.

| What | Where | Format |
|---|---|---|
| The game, every tic, every session | `<root>/traces/<session>.npz`, array `tics` | int16, one row a tic: ball x, ball y, paddle's top edge (court units, 0 to 600), spikes on the up channels this tic and on the down channels (each counted up to 255), sensory site pulsed this tic (0 to 7, or -1), event (0 none, 1 hit, 2 miss) |
| The rallies, every session | `findings/data/sessions_pass2.jsonl` (first pass: `sessions.jsonl`) | one row a session: `rallies` as [tic the rally ended, hits], `hit_tics`, totals |
| Connections at the end, every session | `<root>/weights/<session>.npy` | float32, one value for each connection that can change, in the network's own order. A brain's `frozen` session holds its starting values |
| Every spike of every neuron (`--spikes` or `--replay` seeds) | `<root>/replay/spikes_<session>.bin` | int64 pairs: sample number (25,000 a second, so 250 a tic), neuron index |
| Connections every five minutes (`--replay` seeds only) | `<root>/replay/weights_<session>.<k>.npy` | as above; k is 0 at the start, then 1, 2, 3 and `end` |

**What the archive of this run holds.** `run/`: the registered sessions' rows, a trace for each of the 328
sessions with a brain or the random source, and end-of-session connections. `baseline-traces/`: traces
of the 140 sessions of the players without a brain, made afterwards by playing them again (they have no
simulator and no chance in them beyond their seed; all 140 rows came out identical to the registered
ones). `view/`: the three `--spikes` recordings the page shows. `snapshots/`: the culture's and the worm's
first full-feedback session played once more with `--replay`, for connections every five minutes; those
two are not tic for tic the scored sessions. The registration said seed-1 sessions would log all this as
they were scored; they did not, and it was recorded separately as described.

**Random pulses.** A trace's site column holds the ball's place only. The random pulses after a miss are
not in it; they come from a stream of their own, seeded by the session and drawn only while they play, so
`build/make_data.py` makes them again from the events (`random_sites`, one bit a site a tic), checks that
every pulse then adds up to the session's count, and the page lights the sites that were pulsed.

`<session>` is `brain.configuration.condition.sSEED`. `<root>` is outside git: a twenty-minute spike log is
32 MB for the worm and 125 MB for the culture.

**`--spikes` and `--replay` differ.** `--spikes` only writes the log, and the session plays exactly as it
did when scored: the worm session shown here was compared with its scored row and matches hit for hit.
`--replay` also saves the connections every five minutes, which takes the simulator a tick or two each
time, so a `--replay` session is not tic-for-tic the scored one. The page uses `--spikes` recordings.

**Lining the log up with the game.** The spike log starts when the simulator does, 201 tics before the
game. `build/make_data.py` finds the start by matching the logged spikes of the motor neurons against the
counts the game saw, and stops unless both motor pools match on every one of the 120,000 tics.

## Rebuild

`$RUN2` is the folder a second-pass run wrote its rows to (`sessions_main.jsonl`), and `$VIEW` a scratch
folder for the recorded sessions.

```bash
uv run --extra fly python -m dives.pong.run --rules 2 --game-check $RUN2/sessions_main.jsonl --brains culture --conditions stim,frozen --seeds 201 --spikes 201 \
    --out $VIEW/rows.jsonl --root $VIEW --workers 2
uv run --extra fly python -m dives.pong.run --rules 2 --game-check $RUN2/sessions_main.jsonl --brains worm --conditions stim --seeds 201 --spikes 201 \
    --out $VIEW/rows.jsonl --root $VIEW --workers 1
uv run --extra fly python dives/2026-dishbrain-pong/viewer/build/make_data.py $VIEW \
    culture.straight.stim.s201 culture.straight.frozen.s201 worm.straight.stim.s201
python dives/2026-dishbrain-pong/viewer/build/check_page.py /tmp/shots   # needs Firefox and geckodriver
```

`tests/pong/test_pong_viewer_data.py` checks that each recording's hits and misses, tic by tic, are its
scored row's, that its pulses add up to the row's, and, for the worm, that the motor neurons' spikes sit
on the tics where the game counted them.

## What is drawn

All 299 of the worm's neurons, at their published cell-body positions (`build/worm_soma.csv`, from OpenWorm's
c302, source 6 in `sources.yaml`), seen from the side and to scale, with the head drawn again enlarged.
The worm bends as its motor neurons fire: a recording carries `body.junctions`, rows of `[neuron, muscle
row 0 to 23, pull on the back's muscles, pull on the belly's]` from the published neuromuscular junctions
(`build/worm_muscles.csv`; acetylcholine counted as contracting, GABA as relaxing, other transmitters
left out). The page adds each spike to those muscles, lets activation fade over a tenth of a second, and
bends each of 24 stretches by up to 0.3 radians as `tanh((back - belly) / 150)`. The 0.3 and the 150 are
set by eye; there is no muscle or body model and no ground. Of the culture's 4,000, a
sample: up to 26 under each sensory electrode, up to 20 under each motor electrode and 420 of the rest,
drawn where the model puts them on the array. The notes at the foot of the page give the counts.

## Could these run live in a browser?

The page replays; it does not simulate. On size alone the two small networks could run live:

- **Worm**: 299 neurons and 3,392 connections at 1,000 steps a second is a few million operations a
  second. Trivial for JavaScript. In Python the whole 20-minute session takes under two minutes.
- **Culture**: 4,000 neurons, 240,000 connections, about 6,500 spikes a second. Each spike touches 60
  connections, plus plasticity on most of them: a few million operations a second again. It should hold
  real time in a browser; in Python it runs about four times faster than real time.
- **Fly**: 138,639 neurons. No: it runs about nine times slower than real time here in compiled NumPy.

What a live version would need is a second implementation of the engine (`dives.spiking.engine`) in
JavaScript, checked spike for spike against the Python one. That check is the work; it has not been done.
