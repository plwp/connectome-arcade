"""The talking worm on Modal: one small GPU that wakes when someone pokes and sleeps a minute after.

    WORM_PAGE_ORIGIN=https://example.org modal deploy deploy/modal_worm.py

`WORM_PAGE_ORIGIN` is the address the page is served from (scheme and host, no path). The server answers
that page and no other. docs/HOSTING.md has the whole of it: the account, what it costs, the spending
limit and where the page goes. Run `python tools/fetch_data.py --worm` first: the worm's wiring is carried
into the image from `data/`.

Nothing is kept warm. The language model's weights are downloaded once, when the image is built, so waking
is loading them from the image's disk and not fetching them.
"""

import os
import re
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"                     # as dives.fly_doom.worm_voice.MODEL
PORT = 8000
ORIGIN = os.environ.get("WORM_PAGE_ORIGIN", "")
# All that goes into the image from this repository, each named: the code, and the four files the talking worm reads.
CARRIED = [
    "src",
    "dives/2026-fly-connectome-doom/eye/worm_chat.html",
    "dives/2026-fly-connectome-doom/findings/data/worm_topics.npy",
    "dives/2026-dishbrain-pong/viewer/build/worm_soma.csv",
    "data/2026-fly-connectome-doom/raw/openworm/aconnectome_white_1986_whole.csv",
]


def fetch_model():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.15.0", "transformers==5.27.0", "numpy", "numba", "huggingface_hub")   # torch and transformers as uv.lock has them
    .run_function(fetch_model)
    .env({"PYTHONPATH": "/root/worm/src", "WORM_PAGE_ORIGIN": ORIGIN, "HF_HUB_OFFLINE": "1"})
)
if modal.is_local():                                     # deploying: check what is asked for, then name what is carried
    if not re.fullmatch(r"https?://[^/\s]+", ORIGIN):
        raise SystemExit("set WORM_PAGE_ORIGIN to the address the page is served from, e.g. https://example.org (no path, no trailing /)")
    for rel in CARRIED:
        if not (REPO / rel).exists():
            raise SystemExit(f"{rel} is not here: run python tools/fetch_data.py --worm")
for rel in CARRIED:
    if rel == "src":
        image = image.add_local_dir(REPO / rel, remote_path="/root/worm/src", ignore=["**/__pycache__"])
    else:
        image = image.add_local_file(REPO / rel, remote_path=f"/root/worm/{rel}")
app = modal.App("talking-worm", image=image)


# cpu and memory are (asked for, most allowed): Modal bills what is used above what is asked for, so the second number is the ceiling
@app.function(gpu="T4", cpu=(1, 2), memory=(8192, 8192), max_containers=1, scaledown_window=60, timeout=600)
@modal.concurrent(max_inputs=40)                         # more than worm_chat's thirty places, so it is the server that says busy; it answers one at a time
@modal.web_server(PORT, startup_timeout=300)
def worm():
    """Load both models here, so a failure stops the start at once, then listen. Modal waits for the port."""
    import threading

    from dives.fly_doom import worm_chat
    origin = os.environ.get("WORM_PAGE_ORIGIN")
    if not origin:
        raise RuntimeError("no page address: deploy with WORM_PAGE_ORIGIN set")
    server = worm_chat.serve("0.0.0.0", PORT, origin)
    threading.Thread(target=server.serve_forever, daemon=True).start()
