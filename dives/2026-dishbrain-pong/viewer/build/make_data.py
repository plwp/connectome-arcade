"""Build the replay viewer's data from sessions recorded with `dives.pong.run --spikes`.

    uv run --extra fly python dives/2026-dishbrain-pong/viewer/build/make_data.py <recording root> <session> ...

`<recording root>` holds `rows.jsonl`, `traces/<session>.npz` and `replay/spikes_<session>.bin`. Each
session becomes `viewer/data/<session>.js`: the game for every tic, and the spikes of the neurons drawn.
The spike log is lined up with the game by matching the paddle's own spike counts, and the build stops
unless that match is exact for both motor pools on every tic.
"""

from __future__ import annotations

import base64
import gzip
import json
import sys
from pathlib import Path

import numpy as np

FRAMES_PER_TIC = 250             # 25,000 samples a second, 100 tics a second
COUNT_CAP = 255                  # the trace holds a tic's spike count up to this (session.Play)
MAX_SHOWN = {"sensory": 26, "motor": 20, "other": 420}   # culture only: neurons drawn per electrode / in all
OUT = Path(__file__).resolve().parents[1] / "data"


def line_up(frames: np.ndarray, who: np.ndarray, up: np.ndarray, down: np.ndarray, want_up, want_down) -> np.ndarray:
    """The tic of every logged spike. The log starts before the game does, by a whole number of tics; find it."""
    is_up, is_down = np.isin(who, up), np.isin(who, down)
    tics = len(want_up)
    for start in range(0, 400):
        tic = frames // FRAMES_PER_TIC - start
        inside = (tic >= 0) & (tic < tics)
        if (np.array_equal(np.minimum(np.bincount(tic[inside & is_up], minlength=tics), COUNT_CAP), want_up)
                and np.array_equal(np.minimum(np.bincount(tic[inside & is_down], minlength=tics), COUNT_CAP), want_down)):
            return tic
    raise ValueError("the spike log does not match the game's own spike counts at any start")


def pack(a: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9, mtime=0)).decode()


ROWS = 24                  # the body wall muscles lie in 24 rows from nose to tail, in four quadrants
SLENDER = 0.035            # half the body's width over its length: an adult is about 1 mm by 70 micrometres
EXCITES, RELAXES = ("Acetylcholine",), ("GABA",)


def _table(name: str) -> list[list[str]]:
    lines = (Path(__file__).parent / name).read_text().splitlines()
    return [line.split(",") for line in lines if line and not line.startswith("#")][1:]      # less the heading


def half_width(s):
    """Half the body's width at `s` (0 nose, 1 tail tip), in body lengths: a blunt nose and a long thin tail."""
    s = np.asarray(s, float)
    return SLENDER * np.minimum(1.0, np.minimum(s / 0.05, (1 - s) / 0.25) ** 0.6)


def junctions(names) -> list[list[int]]:
    """[neuron, muscle row 0..23, pull on the back's muscles, pull on the belly's] from the published
    neuromuscular junctions (worm_muscles.csv): the number of connections, counted as contracting the
    muscle where the transmitter is acetylcholine and as relaxing it (negative) where it is GABA. Junctions
    with other transmitters, and the anal and vulval muscles, are left out."""
    import re

    index = {name: i for i, name in enumerate(names)}
    total: dict[tuple[int, int], list[int]] = {}
    for neuron, muscle, count, transmitter in _table("worm_muscles.csv"):
        m = re.fullmatch(r"M([DV])[LR](\d\d)", muscle)
        sign = 1 if any(t in transmitter for t in EXCITES) else -1 if transmitter in RELAXES else 0
        if not m or not sign or neuron not in index:
            continue
        slot = total.setdefault((index[neuron], int(m.group(2)) - 1), [0, 0])
        slot[0 if m.group(1) == "D" else 1] += sign * int(count)
    return [[j, row, back, belly] for (j, row), (back, belly) in sorted(total.items())]


def worm_body(names):
    """Where each named neuron's cell body sits: `s` along the worm (0 nose, 1 tail) and `across` it
    (-1 belly edge, +1 back edge), from its published position (worm_soma.csv), to scale along the body.
    Across: belly to back, nudged by left or right so twins do not overlap; where every cell nearby is at
    one height the cells are the belly's nerve cord and go on the belly side."""
    soma = {k: [float(u) for u in v] for k, *v in _table("worm_soma.csv")}
    p = np.array([soma[k] for k in names])
    s = 0.02 + 0.96 * (p[:, 1] - p[:, 1].min()) / np.ptp(p[:, 1])
    order = np.argsort(s)
    across = np.empty(len(names))
    for k, i in enumerate(order):
        near = p[order[max(0, k - 12):k + 13], 2]
        lo, mid, hi = np.percentile(near, [25, 50, 75])
        height = -0.6 if hi - lo < 6.0 else float(np.clip((p[i, 2] - mid) / 16.0, -1, 1)) * 0.72
        across[i] = height + float(np.clip(p[i, 0] / 25.0, -1, 1)) * 0.2
    return s, across


def worm_shape(names) -> np.ndarray:
    """Each named neuron's place in the worm lying straight, in the unit square; the back is drawn up."""
    s, across = worm_body(names)
    return np.column_stack([0.05 + 0.9 * s, 0.5 - across * half_width(s) * 0.9])


def layout(brain_name: str, seed: int):
    """Neurons drawn: index, x, y in 0..1, role (0 other, 1 sensory, 2 up, 3 down), site for sensory ones."""
    from dives.pong.maps import layout_of
    from dives.spiking import brains

    b = brains.build(brain_name, "real", seed if brain_name == "culture" else 0, "off", layout="pong")
    lay = layout_of(brain_name)
    n = b.net.n
    role, site = np.zeros(n, np.int8), np.full(n, -1, np.int8)
    for s, chans in enumerate(lay.sites):
        for c in chans:
            role[b.pools[c]], site[b.pools[c]] = 1, s
    up = np.concatenate([b.pools[c] for c in lay.up if c in b.pools])
    down = np.concatenate([b.pools[c] for c in lay.down if c in b.pools])
    role[up], role[down] = 2, 3
    rng = np.random.default_rng(0)
    if brain_name == "culture":
        xy = b.facts["xy"] / 8.0
        keep = []
        for c, pool in b.pools.items():
            kind = "sensory" if role[pool[0]] == 1 else "motor" if role[pool[0]] > 1 else None
            if kind and len(pool):
                keep.append(rng.permutation(pool)[:MAX_SHOWN[kind]])
        rest = np.flatnonzero(role == 0)
        keep.append(rng.permutation(rest)[:MAX_SHOWN["other"]])
        shown = np.unique(np.concatenate(keep))
    else:
        from dives.spiking import wormdata
        xy = worm_shape(wormdata.load().names)
        shown = np.arange(n)
    return b, shown, xy, role, site, up, down


def random_sites(event: np.ndarray, condition: str, seed: int, sites: int = 8) -> np.ndarray:
    """Which sites got a random pulse at each tic, one bit a site: the session's own draws, made again.

    A trace does not hold them (its site column is the ball's place only). They come from a stream of
    their own, seeded by the session and drawn only while the random stimulation plays, so the events are
    enough to repeat them exactly (`dives.pong.session.Play.tic`)."""
    from dives.pong.session import CONDITIONS, TICS_PER_SECOND, UNPREDICTABLE_HZ, UNPREDICTABLE_TICS

    c = CONDITIONS[condition]
    rng = np.random.default_rng([seed, 5])
    mask = np.zeros(len(event), np.uint8)
    left = 0
    for i, e in enumerate(event):
        if (e == 1 and c.on_hit == "unpredictable") or (e == 2 and c.on_miss == "unpredictable"):
            left = UNPREDICTABLE_TICS
        if left:
            left -= 1
            for k in range(sites):
                if rng.random() < UNPREDICTABLE_HZ / TICS_PER_SECOND:
                    mask[i] |= 1 << k
    return mask


def pulses_in(trace: np.ndarray, mask: np.ndarray, condition: str, sites: int = 8) -> int:
    """Every pulse the recording shows: the ball's place, the random ones, and the regular bursts."""
    from dives.pong.session import CONDITIONS, PREDICTABLE_HZ, PREDICTABLE_TICS, TICS_PER_SECOND

    c = CONDITIONS[condition]
    burst = PREDICTABLE_HZ * PREDICTABLE_TICS // TICS_PER_SECOND * sites
    bursts = int((trace[:, 6] == 1).sum()) * (c.on_hit == "predictable") + int((trace[:, 6] == 2).sum()) * (c.on_miss == "predictable")
    return int((trace[:, 5] >= 0).sum()) + int(np.unpackbits(mask).sum()) + bursts * burst


def build(root: Path, name: str, rows: dict) -> dict:
    row = rows[name]
    brain_name, config, condition, seed = name.split(".")
    seed = int(seed[1:])
    trace = np.load(root / "traces" / f"{name}.npz")["tics"]
    log = np.fromfile(root / "replay" / f"spikes_{name}.bin", dtype=np.int64).reshape(-1, 2)
    b, shown, xy, role, site, up, down = layout(brain_name, seed)
    tic = line_up(log[:, 0], log[:, 1], up, down, trace[:, 3].astype(np.int64), trace[:, 4].astype(np.int64))
    mask = random_sites(trace[:, 6], condition, seed)
    if pulses_in(trace, mask, condition) != row["pulses"]:
        raise ValueError(f"{name}: the pulses made again ({pulses_in(trace, mask, condition)}) are not the session's {row['pulses']}")
    slot = np.full(b.net.n, -1, np.int32)
    slot[shown] = np.arange(len(shown))
    keep = (tic >= 0) & (tic < len(trace)) & (slot[log[:, 1]] >= 0)
    t, who = tic[keep], slot[log[keep, 1]]
    order = np.argsort(t, kind="stable")
    counts = np.bincount(t, minlength=len(trace))
    if counts.max() > 65535:
        raise ValueError("more spikes in a tic than the format holds")
    data = dict(
        name=name, brain=brain_name, config=config, condition=condition, seed=seed, tics=int(len(trace)),
        hits=row["hits"], misses=row["misses"], gain=row["gain"], neurons=int(b.net.n), shown=int(len(shown)),
        spikes_shown=int(len(who)), spikes_all=int(((tic >= 0) & (tic < len(trace))).sum()),
        x=[round(float(v), 4) for v in xy[shown, 0]], y=[round(float(v), 4) for v in xy[shown, 1]],
        role=role[shown].tolist(), site=site[shown].tolist(),
        ball_x=pack(trace[:, 0].astype("<i2")), ball_y=pack(trace[:, 1].astype("<i2")),
        paddle=pack(trace[:, 2].astype("<i2")), up=pack(trace[:, 3].astype("u1")), down=pack(trace[:, 4].astype("u1")),
        stim_site=pack(trace[:, 5].astype("i1")), event=pack(trace[:, 6].astype("u1")),
        random_sites=pack(mask),
        spike_count=pack(counts.astype("<u2")), spike_who=pack(who[order].astype("<u2")))
    if brain_name == "worm":
        from dives.spiking import wormdata

        names = list(wormdata.load().names)
        along, across = worm_body(names)
        data["body"] = dict(rows=ROWS, slender=SLENDER, s=[round(float(v), 4) for v in along],
                            across=[round(float(v), 3) for v in across], junctions=junctions(names))
    return data


def main(argv: list[str] | None = None) -> int:
    args = argv or sys.argv[1:]
    root, names = Path(args[0]), args[1:]
    rows = {}
    for line in (root / "rows.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[f"{r['brain']}.{r['config']}.{r['condition']}.s{r['seed']}"] = r
    OUT.mkdir(exist_ok=True)
    manifest = []
    for name in names:
        d = build(root, name, rows)
        (OUT / f"{name}.js").write_text(f"window.PONG=window.PONG||{{}};window.PONG[{json.dumps(name)}]={json.dumps(d)};\n")
        manifest.append({k: d[k] for k in ("name", "brain", "config", "condition", "seed", "tics", "hits", "misses",
                                           "neurons", "shown", "spikes_shown", "spikes_all")})
        print(name, "drawn", d["shown"], "of", d["neurons"], "spikes", d["spikes_shown"], "of", d["spikes_all"],
              (OUT / f"{name}.js").stat().st_size // 1024, "KB")
    (OUT / "manifest.js").write_text(f"window.PONG_MANIFEST={json.dumps(manifest, indent=1)};\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
