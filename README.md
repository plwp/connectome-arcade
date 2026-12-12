# Connectome Arcade

Simulated brains playing games. A model dish culture, a worm's wiring and a fly's wiring are put where
Cortical Labs puts living neurons, and asked to play Pong and Doom. Then the models are spliced to each
other, and the worm is wired to a language model.

**Everything here is a simulation.** No living neurons, no Cortical Labs hardware, account or spend, and
Cortical Labs was not contacted. Nothing here is a verdict on anyone's paper or says anything about a
living animal.

## What is in here

| Experiment | Question | Answer, briefly | Write-up |
|---|---|---|---|
| Dish Pong | Does a simulated culture get better at Pong under the feedback Kagan et al. (2022) describe? | No. In the corrected game it plays like noise, with learning on or off. | [read-out](dives/2026-dishbrain-pong/findings/readout_pass2.md), [first pass](dives/2026-dishbrain-pong/findings/readout.md) |
| Worm Pong | Does the worm's wiring? | Not as first wired. Wired through head sensors it improves, but any stimulation does it, related to the game or not. | [exploration](dives/2026-dishbrain-pong/findings/exploration.md) |
| Worm crawl | Given a body, does the worm model crawl? | No. With three hand-made pieces it moves, in a circle. | [crawl](dives/2026-dishbrain-pong/findings/crawl.md) |
| Fly Pong | Does the fly's wiring? | Wired one way it runs from the ball; wired the other it returns nearly every ball with learning switched off. A reflex, not learning. One registered test for responding to the feedback passed, thinly. | [read-out](dives/2026-dishbrain-pong/findings/readout_pass2.md) |
| Fly Doom | Can the fly's wiring dodge fireballs better than random steps? | A little. A software reflex with no neurons does better. In the last learning pass the worm and the culture passed the test for learning, modestly; it has not been repeated. | [read-out](dives/2026-fly-connectome-doom/findings/readout.md) |
| Fly's own eyes | Can it play from what its model eyes see? | Yes, with software firing the eye cells from the picture, and mostly by stepping away from the side that got darker. | [eye](dives/2026-fly-connectome-doom/findings/eye.md), [playing](dives/2026-fly-connectome-doom/findings/eye_play.md) |
| The dream | Does firing the fly's feedback neurons put a picture on its eyes? | Four cells light the eyes. No picture. | [dream](dives/2026-fly-connectome-doom/findings/dream.md) |
| The splices | Fly eyes on worm muscles; a trained net reading the fly; the worm nudging a language model. | The first barely works, the second works and the wiring was not shown to be why, the third has two things to say. | [Moreau](dives/2026-fly-connectome-doom/findings/moreau.md) |

The two `README.md` files under `dives/` are the pre-registrations: the questions, tests and decision
rules, written before the runs, with every amendment since. They are long, and they are the record. The
lab notes in `dives/2026-fly-connectome-doom/notes/` are an informal diary and include the mistakes.

### Reading the record

The documents under `dives/` are working documents, published as they were written. Some things in them
will not resolve from here:

- **Commits and pull requests.** This repository starts from a single commit. The work was done in a
  private repository, and the short commit hashes, pull request numbers and branches the write-ups cite
  (for example as evidence that a rule was written before a run) are that repository's. They cannot be
  checked from this one.
- **"The archive", "the task", service names.** Run outputs too large to commit were kept in an archive
  on the machine the work was done on; where a table says its rows are in the archive, they are not here.
  "The task" is the written brief a piece of work started from.
- **Reviews.** "Codex" is a second AI model used to review changes. Where the notes say a review is
  owed, it is still owed.
- **"Private".** Remarks that the work is private, or within a licence because it is private, were true
  when written. See [THIRD_PARTY.md](THIRD_PARTY.md) for how things stand now.
- **Earlier statements.** A later read-out supersedes an earlier one. Earlier documents were not
  rewritten, so some say "not done yet" about things that were done later. Each read-out starts with
  its newest result.
- **Rerun commands.** The commands at the end of each read-out were written for the original machine.
  `dives.pong.analyse` and the other `analyse` modules read and rewrite the committed files under
  `findings/data/`; point them at a copy if you rerun.

## Try it

```bash
git clone https://github.com/plwp/connectome-arcade && cd connectome-arcade
uv sync --extra dev --extra fly      # needs uv: https://docs.astral.sh/uv/
python3 -m http.server 8000          # then open http://localhost:8000/docs/demos.html
```

The replay pages and the Pong-against-the-worm page are static and need nothing else, with one exception:
the "Release the worm" button on the Pong replay needs `python tools/fetch_data.py --worm` run once.
[docs/SETUP.md](docs/SETUP.md) covers installing, downloading the wiring data and running the tests.
[docs/DEMOS.md](docs/DEMOS.md) lists every demo and the command to rerun each experiment.
[docs/HOSTING.md](docs/HOSTING.md) is how to host the talking worm for other people, and what it costs.

## Layout

```
src/dives/spiking/     the spiking network engine, the three brains, the learning rules
src/dives/pong/        the Pong game, sessions, scoring, the exploration and the crawl
src/dives/fly_doom/    Doom, the fly's eyes, the dream, the splices, the talking worm
dives/2026-dishbrain-pong/         pre-registration, read-outs, data, charts, pages (Pong)
dives/2026-fly-connectome-doom/    pre-registration, read-outs, data, charts, pages (Doom and after)
tests/                 the test suite
tools/fetch_data.py    downloads the wiring tables and checks their hashes
deploy/modal_worm.py   the talking worm as a hosted service (docs/HOSTING.md)
```

## Which parts use Cortical Labs' simulator

The registered Pong and Doom runs put each brain model behind the `cl` API of Cortical Labs' open
simulator (`cl-sdk`), so the game talks to the model the way it would talk to a dish. The later
explorations (the worm's head-sensor wiring, the crawl, the fly's own eyes, the dream, the splices and
the talking worm) drive our own engine directly and do not use it.

`cl-sdk` is licensed CC BY-NC 4.0. It is a dependency, not part of this repository, and it is only
installed with the `fly` extra.

## Licence and credits

Our code and documents are under the MIT licence ([LICENSE](LICENSE)). Other people's work in the tree
stays under its own terms. All of it is listed, with licences, in [THIRD_PARTY.md](THIRD_PARTY.md),
which also says why two files of worm-sim are downloaded at setup and not kept here. Full sources for each dive are in its `sources.yaml`.

Written with Claude, an AI assistant, which did most of the coding and drafting; the lab notes say so and
record its mistakes.
