"""Download the wiring tables the models are built from, and check each file's hash.

    python tools/fetch_data.py            # the worm's wiring (about 100 KB) and the fly's (about 125 MB)
    python tools/fetch_data.py --worm     # the worm's only: enough for worm Pong, the crawl and the talking worm

Files go under the data root (`$DIVES_DATA`, or `data/` in this repository), where the code looks for
them. None of them is committed here; each stays under its own licence (see THIRD_PARTY.md). A file
that is already present with the right hash is left alone.

Both forms also fetch two files of worm-sim, which runs the loose worm on the Pong replay page and is the
crawl experiment's positive control. Those go beside the page, in its `vendor/worm-sim` folder.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dives import paths  # noqa: E402

DIVE = "2026-fly-connectome-doom"
SHIU = "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/"
WORM = [
    ("raw/openworm/aconnectome_white_1986_whole.csv",
     "https://raw.githubusercontent.com/openworm/ConnectomeToolbox/ffe570268b7cffb9329cd009a1bb37d60db2d465/"
     "cect/data/aconnectome_white_1986_whole.csv",
     "c8aac78756b71f6337629951e5f4211448e85d148f6db9b367b2cd0450bb403a"),
]
WORM_SIM_AT = "https://raw.githubusercontent.com/heyseth/worm-sim/32a3240b9ddfad0d8fcd5ab0fe5b0acb3de97ca5/js/"
WORM_SIM_DIR = "dives/2026-dishbrain-pong/viewer/vendor/worm-sim/"
WORM_SIM = [      # paths from the repository's root, not the data root
    (WORM_SIM_DIR + "constants.js", WORM_SIM_AT + "constants.js",
     "4a5e6bfbf4a3952d75f886d173ec7ccda1c2a8f652d4507bbedc42ab85bb1612"),
    (WORM_SIM_DIR + "connectome.js", WORM_SIM_AT + "connectome.js",
     "b3d3898e5d03351b68eacba8da9f49673a2ec3f19b8489c25b573b66e5670da4"),
]
FLY = [
    ("raw/shiu/Connectivity_783.parquet", SHIU + "Connectivity_783.parquet",
     "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347"),
    ("raw/shiu/Completeness_783.csv", SHIU + "Completeness_783.csv",
     "bbb847a4cc2caaa7a16349722d220c087317b946d148d4d592d94d250617a311"),
    ("raw/schlegel-nature/41586_2024_7686_MOESM5_ESM.tsv",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-07686-5/MediaObjects/"
     "41586_2024_7686_MOESM5_ESM.tsv",
     "30be6c73975a70c56d930e27911f36455d3886e15abf383b78edd2a5d679e0b6"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(root: Path, rel: str, url: str, want: str) -> bool:
    path = root / rel
    if path.exists() and sha256(path) == want:
        print(f"have   {rel}")
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"fetch  {rel}")
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, part.open("wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    got = sha256(part)
    if got != want:
        print(f"WRONG  {rel}: sha256 {got}, expected {want}. Left as {part.name}; not used.")
        return False
    part.replace(path)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--worm", action="store_true", help="the worm's wiring only")
    args = ap.parse_args()
    root = paths.data_root() / DIVE
    ok = all([fetch(REPO, *item) for item in WORM_SIM]                  # small ones first
             + [fetch(root, *item) for item in (WORM if args.worm else WORM + FLY)])
    print(f"data root: {paths.data_root()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
