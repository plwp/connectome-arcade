"""Where downloaded source data lives: outside git, on local disk.

The wiring tables are other people's files and are not committed. `tools/fetch_data.py` downloads them
into the data root, one directory per dive. The data root is `$DIVES_DATA` if set, otherwise `data/` at
the top of this repository.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data"


def data_root() -> Path:
    return Path(os.environ.get("DIVES_DATA") or DEFAULT_ROOT).expanduser()


def archive_root(dive_dir: Path, override: str | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    return data_root() / dive_dir.name
