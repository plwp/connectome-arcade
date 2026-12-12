"""Software stand-in for the fly's eye and motion pathway: frames in, looming energy per eye out.

The connectome model used here cannot compute motion from luminance (direction selectivity in T4 and
T5 depends on cell-specific time courses the uniform point-neuron model does not have; see the dive
README). So this module does that part in ordinary arithmetic, and the fly model starts at the
looming-sensitive visual projection neurons. Everything here is fixed in the pre-registration.

1. The frame (grey, 120 degrees wide) is averaged into a 24 x 18 grid, 5 degrees a cell, close to the
   spacing of a fly's ommatidia.
2. Each cell is high-passed against a slow running mean, so only change counts.
3. A Hassenstein-Reichardt correlator between neighbouring cells gives signed horizontal and vertical
   motion (delay arm: a one-frame low-pass).
4. A looming unit at each cell has four arms. It responds when motion points away from it on two
   opposite arms at once (left and right, or up and down), which is what an approaching object centred
   on the unit produces and what a drifting or receding one does not. This follows the radial-motion
   arrangement described for LPLC2 by Klapoetke et al. 2017, reduced to its simplest form.
5. Looming energy is summed over the left and right halves of the grid.
"""

from __future__ import annotations

import numpy as np

GRID_W, GRID_H = 24, 18
ARM = 3            # cells along each arm of a looming unit (15 degrees)
MEAN_RATE = 0.05   # running-mean update per frame for the high-pass
DELAY_RATE = 0.5   # low-pass update per frame for the correlator's delayed arm


def downsample(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape
    bh, bw = h // GRID_H, w // GRID_W
    cut = frame[: bh * GRID_H, : bw * GRID_W].astype(np.float32) / 255.0
    return cut.reshape(GRID_H, bh, GRID_W, bw).mean(axis=(1, 3))


class LoomEncoder:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._mean: np.ndarray | None = None
        self._lp: np.ndarray | None = None

    def motion(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed motion between neighbouring cells: (rightward, downward)."""
        lum = downsample(frame)
        if self._mean is None:
            self._mean = lum.copy()
            self._lp = np.zeros_like(lum)
        hp = lum - self._mean
        self._mean += MEAN_RATE * (lum - self._mean)
        lp = self._lp
        right = lp[:, :-1] * hp[:, 1:] - hp[:, :-1] * lp[:, 1:]
        down = lp[:-1, :] * hp[1:, :] - hp[:-1, :] * lp[1:, :]
        self._lp = lp + DELAY_RATE * (hp - lp)
        return right, down

    def loom_map(self, frame: np.ndarray) -> np.ndarray:
        right, down = self.motion(frame)
        arm_r = np.zeros((GRID_H, GRID_W), dtype=np.float32)   # outward motion on each arm
        arm_l, arm_d, arm_u = arm_r.copy(), arm_r.copy(), arm_r.copy()
        for k in range(ARM):
            arm_r[:, : GRID_W - 1 - k] += right[:, k:]          # between columns c+k and c+k+1, rightward
            arm_l[:, k + 1:] -= right[:, : GRID_W - 1 - k]      # between columns c-k-1 and c-k, leftward
            arm_d[: GRID_H - 1 - k, :] += down[k:, :]
            arm_u[k + 1:, :] -= down[: GRID_H - 1 - k, :]
        relu = lambda a: np.maximum(a, 0.0)                     # noqa: E731
        return np.minimum(relu(arm_r), relu(arm_l)) + np.minimum(relu(arm_d), relu(arm_u))

    def __call__(self, frame: np.ndarray) -> tuple[float, float]:
        """Looming energy in the (left, right) half of the view."""
        m = self.loom_map(frame)
        half = GRID_W // 2
        return float(m[:, :half].sum()), float(m[:, half:].sum())
