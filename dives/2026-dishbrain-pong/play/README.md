# Play the worm

`index.html` is a game of Pong for a person against the worm model, computed in the page as it is played.
It is one file; open it in a browser. Asked for by Pat on 10 December 2026 ("Can you play against the
worm?", "maybe make the human paddle smaller to handicap the human").

**A demonstration, not a result.** The registered tests (the dive's README) are of one paddle and a wall.
Here the far wall is a second paddle. Nothing from the page is scored or kept.

## What is the same as the tested game

- The network: `dives.spiking.engine` with learning off, in JavaScript (`engine.js`). The test holds it to
  the Python model spike for spike.
- The worm's side: the second pass's rules, senses and paddle drive (`dives.pong.game`, `dives.pong.session`),
  on the head-sensor wiring (`dv_fast`, README amendment A2). With the far wall returning every ball, the
  page's match is the Python session tick for tick over five minutes of play (tested).

## What is new

- A person's paddle on the far wall, a quarter of the worm's height unless changed.
- Where the ball meets that paddle bends its path, never past the steepest angle a serve can have.
- A point is scored when either side misses; the next serve goes towards whoever lost it; the pause after
  a point is one second, not eight.
- The game can be run at two or three times its own pace. The worm's world speeds up with it.

## What is drawn

The worm, as the replay viewer draws it: its body from the side and to scale, each neuron a dot at its
published place and lit as it fires, the body bending as motor neurons pull on its muscles (the viewer's
neuromuscular junctions and decay; `Muscles` in `engine.js`), and the head enlarged and drawn straight
beside it. The bend is drawn about twenty times larger than the viewer draws it (a full pull is 8 here, 150
there, both set by eye): in live play the motor neurons fire some thirty times less often than in the
viewer's sessions, and at the viewer's strength the body does not visibly move. The bend is a picture: the paddle is moved by the eight head motor neurons, not by the body.
The viewer's "Release the worm" (the body swimming free) is not on this page.

## Playing

Mouse: the paddle follows the pointer over the court. Keys: arrows or W and S; space pauses. Touch: a
drag anywhere on the court, or on the pad under it, moves the paddle by one and a half times the drag
from where it was, so a thumb need not sit on the paddle (Pat, 10 December 2026: "my thumb makes it hard
to see where my paddle is"). A key held when the tab or window is left is let go.

## The two worms

"As wired" is the wiring table unchanged. "After practice" carries the connection strengths the model had
at the end of its twenty-minute session on seed 9700 under the paper's feedback (158 balls returned, 21
missed; the session the replay viewer shows). The builder plays that session again to get them.

The builder also runs a fixed ten-minute trial of each against a quarter-size paddle that follows the
ball. As built: the worm as wired returned 82 of 128 balls; the practised worm 101 of 101. Read the second
with findings/exploration.md in hand: the same gain came from stimulation that had nothing to do with the
game, so the practice did not teach the worm Pong.

## Building

    uv run --extra fly python dives/2026-dishbrain-pong/play/build.py

Needs the worm wiring table in the archive and `node` (for the trial). `template.html` is the page,
`engine.js` the model and the game.
