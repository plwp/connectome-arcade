# worm-sim, as used by the replay page

The worm that the replay page lets out is run by [worm-sim](https://github.com/heyseth/worm-sim) by Seth Miller
and contributors, used under its MIT licence (`LICENSE.md`). Taken from commit `32a3240b9d` (19 October 2026):

| File here | From | Changed |
|---|---|---|
| `constants.js` (downloaded, not in this repository) | `js/constants.js` | no |
| `connectome.js` (downloaded, not in this repository) | `js/connectome.js` | no |
| `body.js` | `js/main.js`, lines 174 to 339 (`PhysicsWorm`) | a header and one line that declares `VIEW` |

`tests/pong/test_pong_viewer_crawl.py` holds the first two to their checksums and the third to the lines it was cut from.

Only `body.js` is kept here. The other two are fetched into this folder by `tools/fetch_data.py`, from that
commit and checked against those checksums. `connectome.js` says in its header that it is based on the GoPiGo
Connectome, which is published under GPL-2.0, and `constants.js` holds wiring tables for which we found no licence
stated at their source, so this repository does not pass either on. Until they are fetched, the page's "Release
the worm" button answers "The worm could not be fetched. Try again".

What worm-sim is, in its own README's terms: the adult hermaphrodite wiring of Cook et al. (2019), synapse signs
predicted by Fenyves et al. (2020), graded neurons, and a chain-of-segments body with thirty times more drag
sideways than lengthwise. Built in by hand, not read from the wiring: the head's (and, backing up, the tail's)
rhythm; the stretch sensing by which each motor neuron follows the bend next to it; mutual inhibition between the
forward and backward command neurons; and the rule that a long reversal ends in an omega turn.

It is not the model that played Pong in this dive. That model has 299 neurons; worm-sim has 272 of them, and the
page lights those by name. The 27 it lacks (the pharynx's twenty, HSNL and HSNR, VC1 to VC5) stay dim on the loose worm.
