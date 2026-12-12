# Replay viewer: the game and the neurons, tic by tic

`index.html` replays six recorded games side by side with the model's activity: the game frame, the room from
above, and a 3D map of the fly's neurons that flash as they fire. Open it from a local web server
(`python -m http.server` in this directory); it loads three.js from cdnjs and the files in `data/`.

The games are seeds 25 and 29 of the fly model, the fly with lateral steering, and the software reflex,
recorded on 8 December 2026 on the published rules (the third run, README amendment 6). Every recording has
the same length and the same step counts as its scored row in `findings/data/episodes_published.jsonl`;
`tests/fly_doom/test_viewer_data.py` checks that.

## Rebuild

Recording changes nothing that is played. `$LIVE` is a directory outside git (the logs are about 40 MB).

```bash
mkdir -p $LIVE/log
for arm in fly fly_lateral reflex; do
  FLY_VIEW_LOG=$LIVE/log FLY_VIEW_SEEDS=25,29 FLY_SPIKE_LOG=$LIVE/log/spikes_$arm.bin \
    uv run --extra fly python -m dives.fly_doom.play --arms $arm --seeds 21-30 --out $LIVE/rows_$arm.jsonl
done
uv run --extra fly python dives/2026-fly-connectome-doom/viewer/build/make_data.py $LIVE
cp $LIVE/data/* dives/2026-fly-connectome-doom/viewer/data/
```

The seeds are played 21 to 30 in one session, as in the scored run, because a game's random stream depends on
the games before it in its session. `build/check_page.py` is a headless browser check of the page (it needs
Playwright and Chromium, which are not in this project's dependencies).

## What is drawn

Of the model's 138,639 neurons the page draws about 22,700, each at its place in the FlyWire annotation
table: every neuron that fired in these recordings, the looming detectors, the descending neurons, and 20,000
of the silent rest picked at random for the shape of the brain. For a few hours on 10 December 2026 it drew
all of them; that was slow, and Pat said to sample ("we can't have it being slow"). The notes at the foot of
the page give the counts.
