"""Exploratory checks added after the run and after an adversarial review. None was pre-registered.

1. Read-out null: in the probe, how many active descending-neuron types fire more on the side opposite
   the stimulated eye, more on the same side, or equally? (Is DNa02's sign special?)
2. Drive sensitivity: the probe again with the input event as the published model delivers it (on the
   membrane, forcing a spike), synchronous and as independent Poisson events.
3. Lateral shuffle: the probe on a connectome whose pathways are kept but whose left and right are
   scrambled (connectome.lateral_shuffled).

Run: uv run --extra fly python -m dives.fly_doom.explore dives/2026-fly-connectome-doom/findings/data
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import connectome as C
from . import lif
from .channels import CHANNEL_MAP
from .probe import DRAIN_STEPS, PULSE_EVERY_STEPS, STIM_STEPS

READ = ("steer_left_dna02", "steer_right_dna02", "steer_left_dna01", "steer_right_dna01",
        "giant_fibre_left", "giant_fibre_right")


def drive(net: lif.Network, pools: list[np.ndarray], mode: str, seed: int = 0) -> np.ndarray:
    net.reset()
    counts = np.zeros(net.n, dtype=np.int32)
    everyone = np.concatenate(pools)
    rng = np.random.default_rng(seed)
    p_step = (1000 / (PULSE_EVERY_STEPS * net.p.dt)) * net.p.dt / 1000     # same mean rate as the pulses
    for step in range(STIM_STEPS + DRAIN_STEPS):
        if step < STIM_STEPS:
            if mode == "v_poisson":
                hit = everyone[rng.random(len(everyone)) < p_step]
                if hit.size:
                    net.kick(hit, to="v")
            elif step % PULSE_EVERY_STEPS == 0:
                net.kick(everyone, to="v" if mode == "v_sync" else "g")
        counts[net.step()] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    data = Path((argv or sys.argv[1:])[0])
    probe = json.loads((data / "probe.json").read_text())
    out: dict = {"readout_null": {}, "drive_sensitivity": {}, "lateral_shuffle": {}}
    for side in ("left", "right"):
        other = "right" if side == "left" else "left"
        dn = probe["conditions"][f"fly:{side}"]["descending"]
        paired = {k: v for k, v in dn.items() if v["n_left"] and v["n_right"]}
        out["readout_null"][f"stim_{side}"] = dict(
            active_types_with_both_sides=len(paired),
            opposite_side_higher=sum(v[other] > v[side] for v in paired.values()),
            same_side_higher=sum(v[side] > v[other] for v in paired.values()),
            equal=sum(v[side] == v[other] for v in paired.values()),
        )
    con, ann = C.load_connectome(), C.load_annotations()
    pools = {c.name: C.pool(con, ann, c.cell_types, c.side) for c in CHANNEL_MAP}
    for kind, source in (("fly", con), ("lateral", C.lateral_shuffled(con, ann, 1809))):
        net = lif.Network(source.n, source.pre, source.post, source.weight)
        for c in CHANNEL_MAP:
            if c.role == "stim":
                net.no_refractory(pools[c.name])
        modes = ("g_sync", "v_sync", "v_poisson") if kind == "fly" else ("g_sync",)
        for mode in modes:
            for side in ("left", "right"):
                stim = [pools[c.name] for c in CHANNEL_MAP if c.role == "stim" and c.side == side]
                runs = [drive(net, stim, mode, seed) for seed in ((1, 2, 3) if mode == "v_poisson" else (0,))]
                row = {name: [int(r[pools[name]].sum()) for r in runs] for name in READ}
                row["input_spikes_per_neuron"] = [round(float(r[np.concatenate(stim)].mean()), 1) for r in runs]
                target = out["drive_sensitivity"] if kind == "fly" else out["lateral_shuffle"]
                target[f"{mode}:stim_{side}"] = row
    (data / "exploratory.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
