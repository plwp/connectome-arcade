"""Does the paddle follow the ball or run from it? Read from a session's per-tick trace."""

import numpy as np

from dives.pong import fly_track as T


def _trace(path, ball, paddle):
    tics = np.zeros((len(ball), 7), np.int16)
    tics[:, 1], tics[:, 2] = ball, paddle
    np.savez_compressed(path, tics=tics)


def test_a_paddle_that_follows_scores_plus_one_and_one_that_flees_minus_one(tmp_path):
    ball = np.arange(100, 500)
    _trace(tmp_path / "fly.swapped.frozen.s201.npz", ball, ball - 125)          # centred on the ball
    _trace(tmp_path / "fly.straight.frozen.s201.npz", ball, 475 - ball)         # mirror image
    _trace(tmp_path / "worm.straight.frozen.s201.npz", ball, ball)              # not asked for
    got = T.tracking(tmp_path, "fly")
    assert set(got) == {"fly.swapped.frozen", "fly.straight.frozen"}
    assert got["fly.swapped.frozen"] == dict(sessions=1, follows=1.0, off_centre=0.0)
    assert got["fly.straight.frozen"]["follows"] == -1.0 and got["fly.straight.frozen"]["off_centre"] > 100
