# Setup

Tested on Linux with Python 3.12 or later. The code is plain Python with numpy and numba; nothing needs a
GPU except, optionally, the talking worm.

## 1. Install

The project uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev --extra fly
```

- `dev` adds pytest.
- `fly` adds what the registered Pong and Doom runs need: Cortical Labs' simulator (`cl-sdk`), ViZDoom,
  pyarrow, matplotlib and pillow. ViZDoom ships with Freedoom, so no game files are needed.
- `lm` adds torch and transformers for the talking worm. Leave it out unless you want that demo.

Without uv: `pip install -e ".[dev,fly]"` in a virtual environment does the same.

## 2. Download the wiring data

The wiring tables are other people's files and are not in this repository.

```bash
uv run python tools/fetch_data.py          # worm (about 200 KB) and fly (about 125 MB)
uv run python tools/fetch_data.py --worm   # worm only
```

Each file is checked against a recorded hash. They go in `data/` (ignored by git), or wherever
`DIVES_DATA` points. The worm's wiring is enough for worm Pong, the crawl and the talking worm. Anything
with the fly in it needs the fly's.

Both forms also download two files of worm-sim into the Pong replay page's `vendor/worm-sim` folder
(also ignored by git). The loose worm on that page and the crawl's positive control need them.

Not downloaded by the script, and only needed to recheck the game against the paper's own records
(`dives.pong.fidelity`): the data Kagan et al. deposited on OSF (CC BY-NC-ND) and the replay in Cortical
Labs' SpikeStream. Where to get them is in `dives/2026-dishbrain-pong/sources.yaml`.

## 3. Run the tests

```bash
uv run --extra dev --extra fly pytest -q
```

About four minutes here. The first run is slower while numba compiles the engine. The tests do not need the
downloaded data: they build small networks of their own. A few are skipped without Node.js, which is only
used to check the pages' JavaScript.

## 4. Look at something

```bash
python3 -m http.server 8000
```

and open <http://localhost:8000/docs/demos.html>. [DEMOS.md](DEMOS.md) has the rest.

## Troubleshooting

- **Warnings about "leaked shared_memory objects" or "Jitter detection" at the end of a run.** They come
  from `cl-sdk`'s simulator as it shuts down, and the rows are written before them.

- **`FileNotFoundError` naming a file under `data/`.** Run `tools/fetch_data.py`.
- **"The worm could not be fetched" on the Pong replay page, or tests skipped with "worm-sim is not
  downloaded".** Two files of worm-sim are downloaded, not kept in this repository
  ([THIRD_PARTY.md](../THIRD_PARTY.md) says why). Run `tools/fetch_data.py --worm`.
- **The pages show nothing when opened as files.** Some browsers block a page opened from disk from
  loading its data. Serve the folder with `python3 -m http.server` as above.
- **ViZDoom fails to start on a machine with no display.** It runs headless here; if your build does not,
  see ViZDoom's own installation notes.
- **Long runs.** A fly session of Pong took between 1.8 and 7 hours here, and the last Doom learning pass
  ran for days. The commands in DEMOS.md that take long say so.
