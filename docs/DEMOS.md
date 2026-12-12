# Demos, and how to rerun things

Everything here is a simulation. Run commands from the top of the repository.

## Pages you can open straight away

```bash
python3 -m http.server 8000
```

then open <http://localhost:8000/docs/demos.html>. These pages are recordings built into the repository
(and one small model that runs in the browser). They need no install and no downloaded data. They load
two fonts, and the Doom replay page three.js, from public CDNs.

| Page | What it shows |
|---|---|
| `dives/2026-dishbrain-pong/viewer/index.html` | Scored Pong sessions replayed beside the neurons: the simulated culture, the worm as registered, and the worm wired by its head sensors. The last one lets a worm loose on the page; that worm is run by worm-sim, not by our model, and needs `tools/fetch_data.py --worm` run once. |
| `dives/2026-dishbrain-pong/play/index.html` | Pong against the worm model, computed live in the page. A demonstration, not a result. |
| `dives/2026-fly-connectome-doom/viewer/index.html` | Doom replays: the fly model, the fly with its sides scrambled, and the software reflex. |
| `dives/2026-fly-connectome-doom/eye/index.html` | A moving bar and a looming disc shown to the model's eye. |
| `dives/2026-fly-connectome-doom/eye/doom.html` | Recorded Doom footage shown to both eyes. |
| `dives/2026-fly-connectome-doom/eye/play.html` | Doom played through the fly's eyes: the longest of its fifty games, picked and labelled as such. |
| `dives/2026-fly-connectome-doom/eye/dream.html` | The dream: feedback neurons fired, eyes shown nothing. |

## The talking worm

You poke a worm model and a small language model speaks for it. The worm hands the language model three
numbers; it is never told in words what was poked. The sentences are the language model's and are not a
report of feeling.

```bash
uv sync --extra dev --extra fly --extra lm
uv run python tools/fetch_data.py --worm
uv run --extra lm python -m dives.fly_doom.worm_chat --port 8765
```

Open <http://localhost:8765/>. The first start downloads Qwen2.5 1.5B Instruct (about 3 GB) from Hugging
Face. It runs on a GPU if torch finds one and on the processor otherwise, where each line takes longer.

To put it on the internet for other people, see [HOSTING.md](HOSTING.md).

## Quick runs (seconds to minutes)

These need `uv sync --extra dev --extra fly`; the worm ones need `tools/fetch_data.py --worm`. Outputs go
under `runs/`, which git ignores.

```bash
# The worm plays one minute of Pong in the corrected game (about 5 seconds).
uv run --extra fly python -m dives.pong.run --rules 2 --brains worm --conditions stim \
    --seeds 9001 --pilot-tics 6000 --workers 1 --out runs/pilot/sessions.jsonl --root runs/pilot

# Doom with no brain: standing still, and the software reflex (seconds).
uv run --extra fly python -m dives.fly_doom.play --arms still,reflex --seeds 1-2 --workers 1 \
    --out runs/doom.jsonl

# What the worm's muscles do for each of ten senses, real wiring against 20 shuffled (about 90 seconds).
uv run --extra fly python -m dives.fly_doom.worm_says --out runs/worm_says.json
```

Seeds of 9000 and above are pilot seeds. Under the second-pass rules the registered seeds will not run a
brain until the noise paddle has been played and checked (see amendment A1.5 in the Pong README), which is
why the quick run above uses a pilot seed.

## The fly in a game

This needs the fly's wiring (`tools/fetch_data.py`, about 125 MB). One game took about half a minute here.

```bash
uv run --extra fly python -m dives.fly_doom.play --arms fly --seeds 1-1 --workers 1 --out runs/doom_fly.jsonl
```

## Rerunning the experiments

The exact commands for every scored run are in the write-ups, next to the results they produced:

| Experiment | Where the commands are | How long it took here |
|---|---|---|
| Dish, worm and fly Pong, both passes | `dives/2026-dishbrain-pong/README.md` and the end of each read-out | Hours for the culture and worm; the fly's 36 sessions took 1.8 to 7 hours each |
| Worm Pong exploration and its confirming run | `dives/2026-dishbrain-pong/findings/exploration.md` | Minutes to hours |
| Worm crawl | `dives/2026-dishbrain-pong/findings/crawl.md` | Minutes |
| Fly Doom, the three runs and the learning passes | `dives/2026-fly-connectome-doom/README.md` and `findings/readout.md` | Hours; the last learning pass ran for about a day and a half |
| Fly's eyes, the dream | `findings/eye.md`, `findings/eye_play.md`, `findings/dream.md` | Hours |
| The splices and the talking worm | the end of `findings/moreau.md` | The cyborg arms took most of a day |

Those commands were written for the machine the work was done on. Two things differ here: paths that
point at an archive directory should point at a folder of your own (for example `runs/`), and the
language-model commands written as `lm/bin/python` are `uv run --extra lm python` in this repository.

Scores are compared seed for seed, so a rerun on the same seeds should reproduce the recorded rows. That
was checked on the original machine; it has not been checked on another machine or operating system.

## Rebuilding the pages

Each page folder has a `README.md` or a `build_*.py` saying how its data was recorded and built. The
built pages are committed, so you only need this if you change something.
