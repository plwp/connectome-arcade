"""The registered runs of the crawl exploration (findings/crawl.md, section 3), and their summary.

    uv run python -m dives.pong.crawl_runs run     # every run; rows to findings/data/crawl_rows.jsonl
    uv run python -m dives.pong.crawl_runs summary # findings/data/crawl_summary.json, from the rows

Each row is one run: what was run (part, arm, drive rate, wiring, seed, and any sensitivity setting) and what
`crawl.measure` read off it.
"""

from __future__ import annotations

import base64
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pathlib import Path

from dives.pong import crawl

FINDINGS = crawl.VIEWER.parent / "findings"
ROWS = FINDINGS / "data" / "crawl_rows.jsonl"
SUMMARY = FINDINGS / "data" / "crawl_summary.json"
FOLLOWUP = FINDINGS / "data" / "crawl_followup.jsonl"

RATES = (10.0, 30.0, 100.0, 300.0)            # Hz of drive pulses to each driven neuron
REAL_SEEDS = (0, 1, 2, 3, 4)                  # drive-pulse seeds for the real wiring
SHUFFLES = tuple(range(1, 50))                # 49 shuffled wirings; shuffle k is driven with seed k
SECONDS, SETTLE = 35.0, 5.0
RECORDINGS = ("worm.straight.stim.s201", "worm.headsensors.stim.s9700", "worm.headsensors.frozen.s9700")
RELABELS = tuple(range(1, 50))
WINDOW = 30.0
DRAG_LITERATURE = 40.0                        # crawl.md, 2.2: the sensitivity run's drag ratio
RATE_FULL_SENSITIVITY = (12.5, 200.0)


def arms() -> dict[str, crawl.Arm]:
    out = {"a": crawl.Arm("a")}
    for hz in RATES:
        h = int(hz)
        out[f"c_avb_{h}"] = crawl.Arm(f"c_avb_{h}", crawl.FORWARD_COMMAND, hz)
        out[f"c_head_{h}"] = crawl.Arm(f"c_head_{h}", crawl.HEAD_MOTOR, hz)
        out[f"d_stretch_{h}"] = crawl.Arm(f"d_stretch_{h}", crawl.FORWARD_COMMAND, hz, stretch=True)
        out[f"d_stretch_head_{h}"] = crawl.Arm(f"d_stretch_head_{h}", crawl.FORWARD_COMMAND, hz, stretch=True,
                                               head_rhythm=True)
    return out


def followup_arms() -> dict[str, crawl.Arm]:
    """After the registered runs, not registered (crawl.md, section 5): the stretch-and-head-rhythm arm at 30 a
    second with worm-sim's mutual inhibition of the command neurons added, or with the backward-circuit motor
    neurons' (DA, VA) and AS neurons' muscle junctions cut."""
    base = dict(drive_to=crawl.FORWARD_COMMAND, drive_hz=30.0, stretch=True, head_rhythm=True)
    return {"f_inhibit_30": crawl.Arm("f_inhibit_30", command_inhibition=20.0, **base),
            "f_cut_a_30": crawl.Arm("f_cut_a_30", cut=("DA", "VA", "AS"), **base),
            "f_both_30": crawl.Arm("f_both_30", command_inhibition=20.0, cut=("DA", "VA", "AS"), **base)}


def _closed(job: dict) -> dict:
    arm = {**arms(), **followup_arms()}[job["arm"]]
    rec = crawl.run(arm, job["wiring"], SECONDS, job["seed"], drag_ratio=job.get("drag_ratio", crawl.DRAG_RATIO),
                    rate_full=job.get("rate_full", crawl.RATE_FULL))
    return {**job, "part": job["arm"].split("_")[0], "hz": arm.drive_hz, **crawl.measure(rec, SETTLE)}


def closed_jobs() -> list[dict]:
    jobs = []
    for name in arms():
        for seed in REAL_SEEDS:
            jobs.append(dict(arm=name, wiring="real", seed=seed))
        for k in SHUFFLES:
            jobs.append(dict(arm=name, wiring=k, seed=k))
        if name != "a":
            jobs.append(dict(arm=name, wiring="real", seed=0, drag_ratio=DRAG_LITERATURE, sensitivity="drag"))
            for rf in RATE_FULL_SENSITIVITY:
                jobs.append(dict(arm=name, wiring="real", seed=0, rate_full=rf, sensitivity="rate_full"))
    return jobs


# --- (b) the recorded Pong sessions, open loop -------------------------------------------------------------

def recording(name: str) -> tuple[np.ndarray, np.ndarray, int, float]:
    """(tic of each spike, neuron of each spike, neurons, seconds a tic) from the replay page's data file."""
    text = (crawl.VIEWER / "data" / f"{name}.js").read_text()
    d = json.loads(text[text.index("]=") + 2:text.rindex(";")])
    if d["shown"] != d["neurons"]:
        raise ValueError(f"{name}: not every neuron is in the file")
    unpack = lambda key, dt: np.frombuffer(gzip.decompress(base64.b64decode(d[key])), dtype=dt)
    counts = unpack("spike_count", "<u2").astype(np.int64)
    who = unpack("spike_who", "<u2").astype(np.int64)
    if counts.sum() != who.size or who.size != d["spikes_all"]:
        raise ValueError(f"{name}: the spike counts do not add up")
    return np.repeat(np.arange(len(counts)), counts), who, int(d["neurons"]), 0.01


def relabel(names: list[str], k: int) -> np.ndarray:
    """The control for recorded output: the neurons that have muscle junctions swap junctions at random."""
    pre, _, _ = crawl.junction_table(names)
    motor = np.unique(pre)
    rng = np.random.default_rng([k, 3101])
    out = np.arange(len(names))
    out[motor] = rng.permutation(motor)
    return out


def _replayed(job: dict) -> dict:
    names = crawl.wormdata.load().names
    tics, who, n, tic_s = recording(job["recording"])
    lab = None if job["relabel"] == 0 else relabel(names, job["relabel"])
    rec = crawl.replay(tics, who, n, names, tic_s, relabel=lab)
    whole = crawl.measure(rec, SETTLE)
    per = int(WINDOW * crawl.TICK_HZ)
    windows = []
    for start in range(int(SETTLE * crawl.TICK_HZ), len(rec.xy) - per + 1, per):
        sub = crawl.Record(rec.xy[start:start + per], rec.heading[start:start + per], rec.bends[start:start + per],
                           rec.spikes[start:start + per])
        windows.append(crawl.measure(sub, 0.0))
    fw = [w["forward_bl_s"] for w in windows]
    return {**job, "part": "b", **whole, "windows": len(windows),
            "windows_crawling": sum(w["crawls"] for w in windows),
            "windows_head_to_tail": sum(w["travels"] == "head_to_tail" for w in windows),
            "window_forward_max": max(fw), "window_forward_median": float(np.median(fw))}


def replay_jobs() -> list[dict]:
    return [dict(recording=r, relabel=k) for r in RECORDINGS for k in (0, *RELABELS)]


# --- the positive control ----------------------------------------------------------------------------------

def _worm_sim(job: dict) -> dict:
    rec, reversing = crawl.worm_sim(SECONDS, job["seed"])
    k0 = int(SETTLE * crawl.TICK_HZ)
    return {**job, "part": "worm_sim", **crawl.measure(rec, SETTLE), "reversing_share": float(reversing[k0:].mean())}


def _one(job: dict) -> dict:
    if "recording" in job:
        return _replayed(job)
    if job.get("worm_sim"):
        return _worm_sim(job)
    return _closed(job)


def run(workers: int = 6) -> None:
    jobs = [dict(worm_sim=True, seed=s) for s in REAL_SEEDS] + replay_jobs() + closed_jobs()
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    with ROWS.open("w") as f, ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(_one, jobs, chunksize=4)):
            f.write(json.dumps(row) + "\n")
            if i % 100 == 0:
                print(i, "of", len(jobs), flush=True)


# --- summary -----------------------------------------------------------------------------------------------

def summary(rows: list[dict]) -> dict:
    """Per arm: the real wiring's runs against the shuffles', and the registered verdicts (crawl.md, 3.6)."""
    out = {"worm_sim": [r for r in rows if r["part"] == "worm_sim"], "b": {}, "arms": {}}
    for r in RECORDINGS:
        mine = [x for x in rows if x.get("recording") == r]
        real = next(x for x in mine if x["relabel"] == 0)
        ctrl = [x for x in mine if x["relabel"] != 0]
        out["b"][r] = dict(real={k: real[k] for k in ("forward_bl_s", "freq_hz", "travels", "wavelength_bl",
                                                      "travelling", "crawls", "windows", "windows_crawling",
                                                      "windows_head_to_tail", "window_forward_max", "spikes_per_s",
                                                      "bend_rms")},
                           relabeled_crawl=sum(x["crawls"] for x in ctrl), relabeled=len(ctrl),
                           relabeled_windows_crawling=sum(x["windows_crawling"] for x in ctrl),
                           relabeled_windows=sum(x["windows"] for x in ctrl),
                           relabeled_forward_p95=float(np.percentile([x["forward_bl_s"] for x in ctrl], 95)))
    for name in arms():
        main = [x for x in rows if x.get("arm") == name and "sensitivity" not in x]
        real = [x for x in main if x["wiring"] == "real"]
        shuf = [x for x in main if x["wiring"] != "real"]
        if not real:
            continue
        rf = np.array([x["forward_bl_s"] for x in real])
        sf = np.array([x["forward_bl_s"] for x in shuf])
        p95 = float(np.percentile(sf, 95)) if sf.size else None
        crawls = sum(x["crawls"] for x in real)
        real_crawls = crawls >= 3
        out["arms"][name] = dict(
            real_forward=rf.tolist(), real_forward_median=float(np.median(rf)), real_crawls=crawls,
            real_travels=[x["travels"] for x in real], real_freq=[x["freq_hz"] for x in real],
            real_wavelength=[x["wavelength_bl"] for x in real], real_spikes_per_s=[x["spikes_per_s"] for x in real],
            real_bend_rms=[x["bend_rms"] for x in real],
            shuffled_forward_median=float(np.median(sf)) if sf.size else None, shuffled_forward_p95=p95,
            shuffled_crawls=sum(x["crawls"] for x in shuf), shuffled=len(shuf),
            shuffled_share_at_or_above_real=float((sf >= np.median(rf)).mean()) if sf.size else None,
            verdict=("crawls" if real_crawls else "no crawl"),
            wiring_credited=bool(real_crawls and p95 is not None and np.median(rf) > p95),
            sensitivity=[{k: x[k] for k in ("drag_ratio", "rate_full", "forward_bl_s", "travels", "freq_hz", "crawls")
                          if k in x} for x in rows if x.get("arm") == name and "sensitivity" in x])
    return out


def followup(workers: int = 6) -> None:
    jobs = [dict(arm=a, wiring="real", seed=s) for a in followup_arms() for s in REAL_SEEDS]
    jobs += [dict(arm=a, wiring=k, seed=k) for a in followup_arms() for k in SHUFFLES]
    with FOLLOWUP.open("w") as f, ProcessPoolExecutor(workers) as pool:
        for row in pool.map(_closed, jobs, chunksize=4):
            f.write(json.dumps(row) + "\n")


def main(argv: list[str]) -> int:
    if argv[:1] == ["followup"]:
        followup(int(argv[1]) if len(argv) > 1 else 6)
        return 0
    if argv[:1] == ["run"]:
        run(int(argv[1]) if len(argv) > 1 else 6)
        return 0
    if argv[:1] == ["summary"]:
        rows = [json.loads(line) for line in ROWS.read_text().splitlines()]
        SUMMARY.write_text(json.dumps(summary(rows), indent=1) + "\n")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


# --- charts ------------------------------------------------------------------------------------------------

def charts(out: Path, picks: list[tuple[str, dict]]) -> None:
    """For each (title, run settings): the bend along the body over time (head at the top) and the body's
    midline every half second. Settings are those of a row: arm, wiring, seed, or recording and a window."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(picks), 2, figsize=(10, 2.3 * len(picks)), gridspec_kw=dict(width_ratios=[1.6, 1]))
    axes = np.atleast_2d(axes)
    for (title, job), (kymo, track) in zip(picks, axes):
        rec = _record(job)
        k0 = int(job.get("from_s", SETTLE) * crawl.TICK_HZ)
        k1 = k0 + int(job.get("show_s", 30.0) * crawl.TICK_HZ)
        b = rec.bends[k0:k1, 1:]
        kymo.imshow(b.T, aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=0.3, interpolation="nearest",
                    extent=[0, len(b) / crawl.TICK_HZ, 1, 0])
        kymo.set_ylabel("head to tail")
        kymo.set_yticks([0, 1])
        kymo.set_title(title, loc="left", fontsize=9)
        nodes = rec.nodes[k0:k1]
        for i in range(0, len(nodes), crawl.TICK_HZ // 2):
            shade = 0.25 + 0.75 * i / max(1, len(nodes) - 1)
            track.plot(nodes[i, :, 0] / crawl.LENGTH, nodes[i, :, 1] / crawl.LENGTH, color=(0.1, 0.3, 0.6, shade), lw=1)
            track.plot(nodes[i, 0, 0] / crawl.LENGTH, nodes[i, 0, 1] / crawl.LENGTH, "o", ms=2, color=(0.7, 0.2, 0.1, shade))
        track.set_aspect("equal")
        track.tick_params(labelsize=7)
    axes[-1, 0].set_xlabel("seconds (red: bent toward the belly, blue: toward the back)")
    axes[-1, 1].set_xlabel("body lengths (midline every half second, head dotted)")
    fig.tight_layout()
    fig.savefig(out / "crawl.png", dpi=130)
    plt.close(fig)


def _record(job: dict) -> crawl.Record:
    if "recording" in job:
        names = crawl.wormdata.load().names
        tics, who, n, tic_s = recording(job["recording"])
        return crawl.replay(tics, who, n, names, tic_s, keep_nodes=True)
    if job.get("worm_sim"):
        return crawl.worm_sim(SECONDS, job["seed"])[0]
    return crawl.run({**arms(), **followup_arms()}[job["arm"]], job["wiring"], SECONDS, job["seed"], keep_nodes=True)
