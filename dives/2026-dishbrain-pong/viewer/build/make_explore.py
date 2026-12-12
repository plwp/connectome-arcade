"""Add the confirming run's well-playing worm to the replay viewer: play two of its sessions again with every
spike kept, check each against its stored row, and write them beside the registered recordings.

    uv run --extra fly python dives/2026-dishbrain-pong/viewer/build/make_explore.py

The sessions are the head-sensor worm (`dv_fast`, README amendment A2) on seed 9700 under the paper's
feedback, with learning on and its learning-off twin. They are played through the exploration harness
(`dives.pong.explore`), which is deterministic, so the recording is the stored session or the build stops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_data as M  # noqa: E402

DIVE = Path(__file__).resolve().parents[2]
SEED, VARIANT = 9700, "dv_fast"
LABEL = "Worm, wired by its head sensors"
SAME = ("hits", "misses", "rallies", "hit_tics", "pulses", "spikes_up", "spikes_down", "connections_moved")


def name_of(learning: bool) -> str:
    return f"worm.headsensors.{'stim' if learning else 'frozen'}.s{SEED}"


def build(learning: bool, stored: list[dict]) -> dict:
    from dives.pong import explore as E
    from dives.pong import explore_rounds as R
    from dives.spiking import wormdata

    v = {x.name: x for x in R.confirm()}[VARIANT]
    (want,) = [r for r in stored if r["variant"] == VARIANT and r["played_as"] == "stim" and r["seed"] == SEED
               and (r["condition"] != "frozen") == learning]
    record = {}
    row = E.play(v, "stim", SEED, listen=want["listen"], learning=learning, record=record)
    wrong = [k for k in SAME if row[k] != want[k]]
    if wrong:
        raise ValueError(f"{name_of(learning)}: played again it is not the stored session ({wrong})")
    trace, names = record["trace"], list(wormdata.load().names)
    n = len(names)
    role, site = np.zeros(n, np.int8), np.full(n, -1, np.int8)
    for s, pool in enumerate(record["roles"]["sites"]):      # three sites a side share their sensors: the last one names them
        role[pool], site[pool] = 1, s
    role[record["roles"]["up"]], role[record["roles"]["down"]] = 2, 3
    counts = np.array([len(s) for s in record["spikes"]])
    who = np.concatenate(record["spikes"])
    xy = M.worm_shape(names)
    along, across = M.worm_body(names)
    return dict(
        name=name_of(learning), brain="worm", config="headsensors", condition="stim" if learning else "frozen", seed=SEED,
        label=LABEL, source="confirm", tics=int(len(trace)), hits=row["hits"], misses=row["misses"], gain=1.0,
        neurons=n, shown=n, spikes_shown=int(len(who)), spikes_all=int(len(who)),
        x=[round(float(a), 4) for a in xy[:, 0]], y=[round(float(a), 4) for a in xy[:, 1]],
        role=role.tolist(), site=site.tolist(),
        ball_x=M.pack(trace[:, 0].astype("<i2")), ball_y=M.pack(trace[:, 1].astype("<i2")),
        paddle=M.pack(trace[:, 2].astype("<i2")), up=M.pack(trace[:, 3].astype("u1")), down=M.pack(trace[:, 4].astype("u1")),
        stim_site=M.pack(trace[:, 5].astype("i1")), event=M.pack(trace[:, 6].astype("u1")),
        random_sites=M.pack(record["random"]),
        spike_count=M.pack(counts.astype("<u2")), spike_who=M.pack(who.astype("<u2")),
        body=dict(rows=M.ROWS, slender=M.SLENDER, s=[round(float(a), 4) for a in along],
                  across=[round(float(a), 3) for a in across], junctions=M.junctions(names)))


def main() -> int:
    stored = [json.loads(line) for line in (DIVE / "findings" / "data" / "confirm_a2.jsonl").read_text().splitlines()]
    text = (M.OUT / "manifest.js").read_text()
    manifest = [m for m in json.loads(text[text.index("["): text.rindex("]") + 1]) if m.get("source") != "confirm"]
    for learning in (False, True):
        d = build(learning, stored)
        (M.OUT / f"{d['name']}.js").write_text(f"window.PONG=window.PONG||{{}};window.PONG[{json.dumps(d['name'])}]={json.dumps(d)};\n")
        manifest.append({k: d[k] for k in ("name", "brain", "config", "condition", "seed", "label", "source", "tics", "hits",
                                           "misses", "neurons", "shown", "spikes_shown", "spikes_all")})
        print(d["name"], d["hits"], "hits", d["misses"], "misses", (M.OUT / f"{d['name']}.js").stat().st_size // 1024, "KB")
    (M.OUT / "manifest.js").write_text(f"window.PONG_MANIFEST={json.dumps(manifest, indent=1)};\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
