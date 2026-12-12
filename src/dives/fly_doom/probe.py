"""The descriptive probe: pulse one eye's looming channels and see which descending neurons answer.

500 ms of pulses at the game's top rate (one every 7 ms) on the left-eye pools only, then, from rest, on
the right-eye pools only. The model and pulse rule are the ones the game uses (flysource.py); the probe
calls the model directly so it can count spikes in every neuron, not only the mapped channels.

Run: uv run --extra fly python -m dives.fly_doom.probe dives/2026-fly-connectome-doom/findings/data/probe.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import connectome as C
from . import lif
from .channels import CHANNEL_MAP

PULSE_EVERY_STEPS = 35     # 7 ms: four pulses a 28 ms tic
STIM_STEPS = 2500          # 500 ms
DRAIN_STEPS = 500          # 100 ms more, so late spikes are counted


def run(net: lif.Network, pools: list[np.ndarray]) -> np.ndarray:
    net.reset()
    counts = np.zeros(net.n, dtype=np.int32)
    for step in range(STIM_STEPS + DRAIN_STEPS):
        if step < STIM_STEPS and step % PULSE_EVERY_STEPS == 0:
            for p in pools:
                net.kick(p)
        fired = net.step()
        counts[fired] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    out = Path((argv or sys.argv[1:])[0])
    con, ann = C.load_connectome(), C.load_annotations()
    pools = {c.channel: C.pool(con, ann, c.cell_types, c.side) for c in CHANNEL_MAP}
    result: dict = {"stim_ms": STIM_STEPS * 0.2, "pulse_hz": 1000 / (PULSE_EVERY_STEPS * 0.2), "conditions": {}}
    ids = con.root_ids.tolist()
    for kind, source in (("fly", con), ("shuffled", C.shuffled(con, 1809))):
        net = lif.Network(source.n, source.pre, source.post, source.weight)
        for c in CHANNEL_MAP:
            if c.role == "stim":
                net.no_refractory(pools[c.channel])
        for side in ("left", "right"):
            stim = [pools[c.channel] for c in CHANNEL_MAP if c.role == "stim" and c.side == side]
            counts = run(net, stim)
            channels = {c.name: int(counts[pools[c.channel]].sum()) for c in CHANNEL_MAP}
            by_class: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])   # neurons, active neurons, spikes
            dn: dict[str, dict[str, int]] = defaultdict(lambda: {"left": 0, "right": 0, "n_left": 0, "n_right": 0})
            for i, rid in enumerate(ids):
                a = ann[rid]
                k = by_class[a["super_class"] or "unlabelled"]
                k[0] += 1
                k[1] += counts[i] > 0
                k[2] += int(counts[i])
                if a["super_class"] == "descending" and a["side"] in ("left", "right"):
                    name = a["cell_type"] or a["hemibrain_type"] or "untyped"
                    dn[name][a["side"]] += int(counts[i])
                    dn[name]["n_" + a["side"]] += 1
            result["conditions"][f"{kind}:{side}"] = {
                "channels": channels,
                "super_class": {k: [int(x) for x in v] for k, v in sorted(by_class.items())},
                "descending": {k: v for k, v in sorted(dn.items()) if v["left"] or v["right"]},
                "descending_types_total": len(dn),
            }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
