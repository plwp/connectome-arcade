"""Single-paddle Pong as DishBrain played it: a ball in a square court, one paddle on the left wall.

The paper gives the rules and not the numbers ("a ball moving around a play area at a fixed speed,
'bouncing' off the edges of the play area and off the paddle, until it hits the edge of the play area
behind the 'paddle'"; Kagan et al. 2022, STAR Methods). The numbers here are read from the one session
Cortical Labs published as a replay (SpikeStream, a December 2020 pilot), and they reproduce the timing in
the paper's deposited rally data: 12.7 s from one miss to the next when nothing is hit, and 6 s more for
each hit. Sources and the reading are in the dive's sources.yaml.

One step is 10 ms, the paper's game and spike-count interval.
"""

from __future__ import annotations

import numpy as np

TICS_PER_SECOND = 100
COURT = 600.0            # units, square
PADDLE = 250.0           # paddle height; it sits on the wall x = 0
SERVE_X = 300.0
BALL_DX = 2.0            # units a tic along the court, constant
SERVE_DY = 2.0           # the serve's sideways speed is uniform in [-SERVE_DY, SERVE_DY]: about +-45 degrees
FREEZE_TICS = 820        # after a miss: 4 s of feedback, 4 s of rest, and the 0.2 s the replay shows on top

# The second pass (README, amendment A1), read tick by tick from the same replay after the first pass was scored
FREEZE_TICS_2 = 821      # the replay's pause, counted exactly
FACE = 10.0              # the paddle's face stands this far off its wall; the ball turns there
SPEED_KEPT = 0.9         # the paddle keeps this share of its speed from one tick to the next


class Pong:
    """`step(move)` advances one tic: the paddle's top edge moves by `move` units, then the ball moves.
    Returns "hit", "miss" or None. `paddle` is the paddle's top edge (its low-y end).

    `rules=2` is the second pass's game: `move` is a kick to the paddle's speed, which otherwise fades by a
    tenth a tick and is lost at a wall or a miss; the ball turns at the paddle's face, ten units off the
    wall, and a ball already past the face is still returned, from the face, if the paddle comes across it.
    A hit or a miss is returned on the tick it is judged and shows in the ball's position on the next."""

    def __init__(self, seed: int, reset_on_miss: bool = True, rules: int = 1):
        if rules not in (1, 2):
            raise ValueError(f"no such rules: {rules}")
        self._rng = np.random.default_rng(seed)
        self.reset_on_miss = reset_on_miss
        self.rules = rules
        self.speed = 0.0
        self._judged = None           # second pass: last tick's hit or miss, shown on the next
        self.tic = 0
        self._hold = 0
        self._serve()

    def _serve(self) -> None:
        self.ball_x, self.ball_y = SERVE_X, COURT / 2
        self.dx = BALL_DX
        self.dy = float(self._rng.uniform(-SERVE_DY, SERVE_DY))
        self.paddle = (COURT - PADDLE) / 2
        self.speed = 0.0

    @property
    def frozen(self) -> bool:
        return self._hold > 0 or (self._judged == "miss" and self.reset_on_miss)

    def hold(self, tics: int) -> None:
        """Stop the game for `tics` steps (feedback is being delivered)."""
        self._hold = max(self._hold, int(tics))

    def step(self, move: float) -> str | None:
        self.tic += 1
        if self._hold:
            self._hold -= 1
            return None
        if self.rules == 2:
            return self._step2(move)
        self.paddle = min(max(self.paddle + move, 0.0), COURT - PADDLE)
        self.ball_x += self.dx
        self.ball_y += self.dy
        if self.ball_y < 0.0:
            self.ball_y, self.dy = -self.ball_y, -self.dy
        elif self.ball_y > COURT:
            self.ball_y, self.dy = 2 * COURT - self.ball_y, -self.dy
        if self.ball_x >= COURT:
            self.ball_x, self.dx = 2 * COURT - self.ball_x, -self.dx
        elif self.ball_x <= 0.0:
            if 0.0 <= self.ball_y - self.paddle <= PADDLE:
                self.ball_x, self.dx = -self.ball_x, -self.dx
                return "hit"
            if self.reset_on_miss:
                self._serve()
                self._hold = FREEZE_TICS
            else:
                self.ball_x, self.dx = -self.ball_x, -self.dx
            return "miss"
        return None

    def _step2(self, kick: float) -> str | None:
        """The second pass's tick, in the replay's order. The paddle moves, then the ball, and the ball is
        judged where it now stands: at or past the paddle's face and within the paddle is a hit, at the wall
        a miss. The judgement shows on the next tick: after a hit the ball leaves from the face; after a
        miss the ball and paddle are put back, the ball moves once, and the pause begins."""
        self.speed = SPEED_KEPT * self.speed + kick
        self.paddle = min(max(self.paddle + self.speed, 0.0), COURT - PADDLE)
        if self.paddle <= 0.0 or self.paddle >= COURT - PADDLE:      # at a wall, however it got there
            self.speed = 0.0
        judged, self._judged = self._judged, None
        if judged == "hit":
            self.ball_x, self.dx = FACE, -self.dx
        elif judged == "miss":
            if self.reset_on_miss:
                self._serve()
                self._hold = FREEZE_TICS_2
            else:
                self.ball_x, self.dx = 0.0, -self.dx
        self.ball_x += self.dx
        self.ball_y += self.dy
        if self.ball_y < 0.0 or self.ball_y > COURT:                 # past a side wall: it turns from where it is,
            self.dy = -self.dy                                       # as the replay's ball does (up to 2 units out)
        if self.ball_x >= COURT:
            self.ball_x, self.dx = 2 * COURT - self.ball_x, -self.dx
        elif self.dx < 0 and self.ball_x <= FACE and 0.0 <= self.ball_y - self.paddle <= PADDLE:
            self._judged = "hit"
        elif self.dx < 0 and self.ball_x <= 0.0:
            self._judged = "miss"
        return self._judged
