"""Load the FlyWire v783 connectome as the Shiu et al. model uses it, and name its neurons.

Two files, both outside git under the dive's archive directory (see sources.yaml):

- shiu/Connectivity_783.parquet and shiu/Completeness_783.csv, from the model's repository (MIT):
  one row per connected pair with the synapse count and the sign the authors assigned from the
  predicted transmitter. The row order of the completeness file is the neuron index.
- schlegel-nature/41586_2024_7686_MOESM5_ESM.tsv, Supplementary Data 1 of Schlegel et al. 2024
  (CC BY 4.0): one row per neuron with its cell type and side.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dives import paths

SLUG = "2026-fly-connectome-doom"
CONNECTIVITY = "raw/shiu/Connectivity_783.parquet"
COMPLETENESS = "raw/shiu/Completeness_783.csv"
ANNOTATIONS = "raw/schlegel-nature/41586_2024_7686_MOESM5_ESM.tsv"


def archive() -> Path:
    return paths.data_root() / SLUG


@dataclass(frozen=True)
class Connectome:
    root_ids: np.ndarray   # (n,) FlyWire root id of each neuron index
    pre: np.ndarray        # (e,) presynaptic neuron index
    post: np.ndarray       # (e,) postsynaptic neuron index
    weight: np.ndarray     # (e,) synapse count, negative when the presynaptic neuron is inhibitory

    @property
    def n(self) -> int:
        return len(self.root_ids)


def load_connectome(root: Path | None = None) -> Connectome:
    root = root or archive()
    cache = root / "derived" / "connectome_783.npz"
    if cache.exists():
        z = np.load(cache)
        return Connectome(z["root_ids"], z["pre"], z["post"], z["weight"])
    import pyarrow.parquet as pq

    with open(root / COMPLETENESS, newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    root_ids = np.array([int(r[0]) for r in rows], dtype=np.int64)
    table = pq.read_table(root / CONNECTIVITY).to_pydict()
    pre = np.asarray(table["Presynaptic_Index"], dtype=np.int32)
    post = np.asarray(table["Postsynaptic_Index"], dtype=np.int32)
    weight = np.asarray(table["Excitatory x Connectivity"], dtype=np.int32)
    pre_id = np.asarray(table["Presynaptic_ID"], dtype=np.int64)
    if not np.array_equal(root_ids[pre], pre_id):
        raise ValueError("completeness row order does not match the connectivity indices")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, root_ids=root_ids, pre=pre, post=post, weight=weight)
    return Connectome(root_ids, pre, post, weight)


def load_annotations(root: Path | None = None) -> dict[int, dict[str, str]]:
    """root id -> {cell_type, hemibrain_type, side, super_class}."""
    root = root or archive()
    out: dict[int, dict[str, str]] = {}
    with open(root / ANNOTATIONS, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            out[int(row["root_id"])] = {k: row[k] for k in ("cell_type", "hemibrain_type", "side", "super_class")}
    return out


def pool(connectome: Connectome, annotations: dict[int, dict[str, str]],
         cell_types: tuple[str, ...], side: str) -> np.ndarray:
    """Indices of the neurons whose cell type (FlyWire or hemibrain name) and side match."""
    wanted = set(cell_types)
    idx = [i for i, rid in enumerate(connectome.root_ids.tolist())
           if (a := annotations.get(rid)) and a["side"] == side
           and (a["cell_type"] in wanted or a["hemibrain_type"] in wanted)]
    return np.asarray(idx, dtype=np.int64)


def shuffled(connectome: Connectome, seed: int) -> Connectome:
    """The wiring control: every connection keeps its source, sign and strength; targets are permuted."""
    rng = np.random.default_rng(seed)
    return Connectome(connectome.root_ids, connectome.pre, rng.permutation(connectome.post), connectome.weight)


def lateral_shuffled(connectome: Connectome, annotations: dict[int, dict[str, str]], seed: int) -> Connectome:
    """Exploratory control: keep what connects to what, scramble which side it lands on.

    Each neuron with a left or right label is paired with a neuron of the same cell type on the other
    side (the k-th left with the k-th right, in table order; types with unequal counts wrap round).
    Each connection's target is then replaced by its partner with probability one half. Signals still
    travel the same pathways with the same total strength, but no longer know left from right.
    """
    groups: dict[tuple[str, str], list[int]] = {}
    for i, rid in enumerate(connectome.root_ids.tolist()):
        a = annotations.get(rid)
        name = a and (a["cell_type"] or a["hemibrain_type"])
        if name and a["side"] in ("left", "right"):
            groups.setdefault((name, a["side"]), []).append(i)
    partner = np.arange(connectome.n)
    for (name, side), members in groups.items():
        other = groups.get((name, "right" if side == "left" else "left"))
        if other:
            for k, i in enumerate(members):
                partner[i] = other[k % len(other)]
    rng = np.random.default_rng(seed)
    swap = rng.random(len(connectome.post)) < 0.5
    post = np.where(swap, partner[connectome.post], connectome.post).astype(connectome.post.dtype)
    return Connectome(connectome.root_ids, connectome.pre, post, connectome.weight)
