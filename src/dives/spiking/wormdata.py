"""The C. elegans hermaphrodite wiring table, as OpenWorm's ConnectomeToolbox ships it.

File: raw/openworm/aconnectome_white_1986_whole.csv in the dive's archive (outside git; source, licence
and hash in the dive's sources.yaml). Tab-separated: pre, post, type (chemical or electrical), synapses.
The toolbox describes it as White et al.'s 1986 reconstruction as completed by Varshney et al. 2011,
pharynx included. It names 300 of the 302 neurons (CANL and CANR make no synapses) and nine things that
are not neurons, which are dropped.

Signs: a chemical synapse is inhibitory when its sender is one of the 26 GABA neurons of the six classes
RME, AVL, RIS, DVB, DD and VD (Gendrel, Atlas and Hobert 2016, eLife 5:e17686), excitatory otherwise.
That is a simplification: the same paper finds GABA in more cell types, and acetylcholine and glutamate
can inhibit in the worm. A gap junction becomes one excitatory connection each way.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = "raw/openworm/aconnectome_white_1986_whole.csv"
SHA256 = "c8aac78756b71f6337629951e5f4211448e85d148f6db9b367b2cd0450bb403a"
NOT_NEURONS = frozenset({"GLRDL", "GLRDR", "GLRL", "GLRR", "GLRVL", "GLRVR", "LegacyBodyWallMuscles", "pm1", "pm4"})
GABA = frozenset(["RMED", "RMEV", "RMEL", "RMER", "AVL", "RIS", "DVB"]
                 + [f"DD{i}" for i in range(1, 7)] + [f"VD{i}" for i in range(1, 14)])


@dataclass(frozen=True)
class Worm:
    names: list[str]
    pre: np.ndarray
    post: np.ndarray
    signed_count: np.ndarray   # synapse or gap-junction count, negative from a GABA neuron
    chemical: np.ndarray       # False for the two directions of a gap junction

    @property
    def inhibitory_share(self) -> float:
        return sum(n in GABA for n in self.names) / len(self.names)


def parse(lines) -> Worm:
    rows = [r for r in csv.DictReader(lines, delimiter="\t")
            if r["pre"] not in NOT_NEURONS and r["post"] not in NOT_NEURONS]
    names = sorted({r["pre"] for r in rows} | {r["post"] for r in rows})
    index = {name: i for i, name in enumerate(names)}
    chem: dict[tuple[int, int], int] = {}
    gap: dict[tuple[int, int], int] = {}
    for r in rows:
        a, b, k = index[r["pre"]], index[r["post"]], int(r["synapses"])
        if r["type"] == "chemical":
            chem[(a, b)] = chem.get((a, b), 0) + k
        else:                                   # listed once or both ways: keep one count per pair
            key = (min(a, b), max(a, b))
            gap[key] = max(gap.get(key, 0), k)
    pre, post, count, chemical = [], [], [], []
    for (a, b), k in sorted(chem.items()):
        pre.append(a), post.append(b), count.append(-k if names[a] in GABA else k), chemical.append(True)
    for (a, b), k in sorted(gap.items()):
        if a != b:
            pre.extend((a, b)), post.extend((b, a)), count.extend((k, k)), chemical.extend((False, False))
    return Worm(names, np.array(pre), np.array(post), np.array(count), np.array(chemical))


@lru_cache(maxsize=1)
def load(path: Path | None = None) -> Worm:
    import hashlib

    from dives.fly_doom.connectome import archive

    path = path or archive() / FILE
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the file registered in sources.yaml")
    return parse(data.decode().splitlines())
