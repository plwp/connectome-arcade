# Other people's work this stands on

Fuller entries for most of these, with the licence text quoted and file hashes, are in each dive's `sources.yaml`. worm-sim is described here and in its folder's README, not there.

## In this repository

| What | Where | From | Licence |
|---|---|---|---|
| A worm simulation's body, and its rules for crawling | `dives/2026-dishbrain-pong/viewer/vendor/worm-sim/body.js` (cut from its `js/main.js`, with a header and one line added); parts of it and of its `connectome.js` are ported to Python in `src/dives/pong/crawl.py`, listed below | [worm-sim](https://github.com/heyseth/worm-sim), Seth Miller and contributors, commit `32a3240b9d` | MIT (copy in that folder) |
| The worm's wiring as the Pong model uses it, as numbers | embedded in `dives/2026-dishbrain-pong/play/index.html` by `play/build.py` | [OpenWorm ConnectomeToolbox](https://github.com/openworm/ConnectomeToolbox) (White et al. 1986, Varshney et al. 2011) | MIT |
| Worm cell-body positions and neuromuscular junctions | `dives/2026-dishbrain-pong/viewer/build/worm_soma.csv`, `worm_muscles.csv` | [OpenWorm c302](https://github.com/openworm/c302) | MIT |
| Recorded game frames in the Doom replay pages | `dives/2026-fly-connectome-doom/viewer/data/`, `eye/*.html` | Rendered by [ViZDoom](https://github.com/Farama-Foundation/ViZDoom) (MIT) with [Freedoom](https://github.com/freedoom/freedoom) art | Freedoom: BSD 3-clause (notice below) |
| Positions of fly neurons drawn in the pages | the Doom viewer and eye pages' data | FlyWire, via the annotations of Schlegel et al. 2024 | CC BY 4.0 |
| The paper's published numbers, quoted in tables | the Pong write-ups | Kagan et al. 2022, Neuron | CC BY 4.0 |

The pages load two Google fonts, and the Doom replay page three.js, from public CDNs when opened.

**worm-sim's other two files are not here.** The loose worm on the Pong replay page, and the crawl
experiment's positive control, also need worm-sim's `connectome.js` and `constants.js`. `tools/fetch_data.py`
downloads them from worm-sim's own repository at that commit. This repository does not pass them on, for
two reasons:

- `connectome.js` carries a header saying it is based on the Python
  [GoPiGo Connectome](https://github.com/Connectome/GoPiGo) by Timothy Busbice, Gabriel Garrett and
  Geoffrey Churchill, which is published under GPL-2.0. worm-sim is published as MIT. How much of the
  earlier code survives in the file we have not established, so we treat it as possibly GPL.
- `constants.js` holds wiring from Cook et al. 2019 with synapse signs from Fenyves et al. 2020, as
  worm-sim built it. We found no licence stated for the Cook et al. tables at their source
  (`dives/2026-fly-connectome-doom/sources.yaml` records that), and did not use them in our own model.

What is kept from worm-sim, under its MIT licence (Copyright (c) 2017 Seth Miller; copy in the vendor
folder):

- its body: `body.js`, and a line-for-line port of it in `src/dives/pong/crawl.py`;
- in the same Python file, translated from `connectome.js`: the stretch-sensing rule and head rhythm,
  the muscle model (gain, coupling between rows, how junctions are weighed), which motor neuron plays
  which role, and the two groups of command neurons that inhibit each other, with their constants. The
  write-up of the crawl says so piece by piece.

We compared GoPiGo's `connectome.py` (its master branch) with worm-sim's `connectome.js` at that commit
and with our Python. The two files share no lines. What is left of GoPiGo in `connectome.js` is the
credit, one function's name and a list of ten nose-touch neurons in the same order; GoPiGo has no worm
body, bend sensing, rhythm or muscle rows, and none of what is left appears in our Python. That is a
reading by people who are not lawyers, of one file of GoPiGo and not its history, which is why the file
itself is still fetched and not kept here.

If you host the replay page with the two files beside it, you are the one passing them on.

**Derived files.** `findings/data/worm_topics.npy` and `worm_map.json` in the Doom dive are directions
and a fitted map computed from Qwen2.5 1.5B Instruct's activations. `findings/data/fidelity.json` in the
Pong dive holds summary statistics we computed from the OSF data and the SpikeStream replay named at
the end of this page: aggregates, not copies of either.

**Freedoom's notice.** The recorded frames show Freedoom's art.

> Copyright © 2001-2024 Contributors to the Freedoom project. All rights reserved.
>
> Redistribution and use in source and binary forms, with or without modification, are permitted
> provided that the following conditions are met:
>
> - Redistributions of source code must retain the above copyright notice, this list of conditions and
>   the following disclaimer.
> - Redistributions in binary form must reproduce the above copyright notice, this list of conditions
>   and the following disclaimer in the documentation and/or other materials provided with the
>   distribution.
> - Neither the name of the Freedoom project nor the names of its contributors may be used to endorse
>   or promote products derived from this software without specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED
> WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
> PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
> ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
> LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
> INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
> TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
> ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Downloaded by `tools/fetch_data.py`, not in this repository

| What | From | Licence |
|---|---|---|
| The fly's connection table as the model uses it (FlyWire v783) | [Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model), Philip Shiu and Nico Spiller; underlying data FlyWire (Dorkenwald et al. 2024) | MIT (repository); FlyWire data CC BY 4.0 |
| Neuron annotations: type, side, class | Schlegel et al. 2024, Supplementary Data 1 | CC BY 4.0 |
| The worm's wiring as a table (White et al. 1986 as completed by Varshney et al. 2011) | [OpenWorm ConnectomeToolbox](https://github.com/openworm/ConnectomeToolbox) | MIT |
| worm-sim's `connectome.js` and `constants.js` | [worm-sim](https://github.com/heyseth/worm-sim), commit `32a3240b9d` | MIT as published; see the note above |

## Installed as dependencies, not in this repository

| What | Licence | Note |
|---|---|---|
| `cl-sdk`, Cortical Labs' simulator and API | CC BY-NC 4.0, with MIT parts | Non-commercial. Only installed with the `fly` extra, and only the registered Pong and Doom runs use it. |
| ViZDoom, with Freedoom | MIT; BSD 3-clause | The Doom engine and its free game data. |
| Qwen2.5 1.5B Instruct | Apache 2.0 | Downloaded by `transformers` the first time the talking worm runs. |

## Models and rules reimplemented here

- The fly model's neuron and synapse rules follow Shiu et al. 2024 ("A Drosophila computational brain
  model reveals sensorimotor processing", Nature) and the authors' `model.py`.
- The Pong protocol follows Kagan et al. 2022 ("In vitro neurons learn and exhibit sentience when embodied
  in a simulated game-world", Neuron), and the paddle rule of the second pass was read from the replay in
  Cortical Labs' SpikeStream.
- The reward-modulated learning rule follows Izhikevich 2007.

Read only to check the game, and never copied here: the data Kagan et al. deposited on OSF (CC BY-NC-ND
4.0) and the SpikeStream replay (no licence stated).
