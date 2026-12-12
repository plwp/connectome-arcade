"""Doom's take_cover scenario through ViZDoom, with the view shaped for a fly.

ViZDoom 1.3.3 ships the scenario and the Freedoom data it runs on; nothing else is downloaded.
The player stands against one wall of a room and can only step left or right; monsters along the
far wall throw fireballs. The score is the number of tics survived.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

FOV_DEGREES = 120
EPISODE_TIMEOUT = 2100          # tics; one minute at Doom's 35 tics a second
LEFT, STAY, RIGHT = -1, 0, 1


class TakeCover:
    def __init__(self, objects: bool = False) -> None:
        import vizdoom as vzd

        game = vzd.DoomGame()
        game.load_config(os.path.join(vzd.scenarios_path, "take_cover.cfg"))
        game.set_window_visible(False)
        game.set_doom_config_path(os.path.join(tempfile.gettempdir(), "fly_doom_vizdoom.ini"))
        game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        game.set_screen_format(vzd.ScreenFormat.GRAY8)
        game.set_episode_timeout(EPISODE_TIMEOUT)
        game.add_game_args(f"+fov {FOV_DEGREES}")
        if objects or os.environ.get("FLY_VIEW_LOG"):   # replay logging: expose object positions
            game.set_objects_info_enabled(True)
        game.init()
        self._vzd = vzd
        self._game = game
        self._last: np.ndarray | None = None

    def start(self, seed: int) -> None:
        self._game.set_seed(int(seed))
        self._game.new_episode()

    @property
    def finished(self) -> bool:
        return self._game.is_episode_finished()

    def frame(self) -> np.ndarray:
        state = self._game.get_state()
        if state is not None:
            self._last = state.screen_buffer
        return self._last

    def info(self) -> dict | None:
        """Replay logging only: health and the positions of the player and every other object."""
        state = self._game.get_state()
        if state is None:
            return None
        gv = self._vzd.GameVariable
        g = self._game.get_game_variable
        objs = [(o.id, o.name, round(o.position_x, 1), round(o.position_y, 1), round(o.position_z, 1))
                for o in (state.objects or [])]
        return dict(health=g(gv.HEALTH), px=g(gv.POSITION_X), py=g(gv.POSITION_Y), angle=g(gv.ANGLE), objects=objs)

    def act(self, action: int) -> None:
        self._game.make_action([action == LEFT, action == RIGHT], 1)

    @property
    def survived(self) -> int:
        """Tics survived: the scenario pays one point per tic alive."""
        return int(round(self._game.get_total_reward()))

    def close(self) -> None:
        self._game.close()
