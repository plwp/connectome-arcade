"""Score the learning arms by the rules in README amendment 3, and draw the charts.

Reads findings/data/episodes_learning.jsonl (this run) and episodes.jsonl (the first run's arms on the same
50 seeds). Writes summary_learning.json, three charts and the small replay traces.

Run: uv run --extra fly python -m dives.fly_doom.analyse_learning dives/2026-fly-connectome-doom [archive root]
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyse import BG, BOOT_SEED, BOOTSTRAPS, INK, _style, paired
from .learn import ARMS, frozen_arm

BRAINS = ("fly", "worm", "culture")
MODES = (("rstdp", "reward-modulated"), ("dish", "DishBrain protocol"))
FIRST_RUN = ("reflex", "fly", "cl_random", "random", "still")
REPLAY_SEEDS = (1, 2, 3)
LABEL = {"fly": "Fly model", "worm": "Worm model", "culture": "Simulated culture", "generic": "Random 299-neuron network",
         "reflex": "Software reflex, no neurons", "cl_random": "Cortical Labs random source",
         "random": "Random steps", "still": "Never moves"}


def label(arm: str) -> str:
    if "_draw" in arm:
        return f"{LABEL[arm.split('_draw')[0]]}, extra draw {arm.split('_draw')[1]} (exploratory)"
    if arm in LABEL:
        return LABEL[arm] + (" (first run)" if arm == "fly" else "")
    brain, *rest = arm.split("_")
    kind = {"frozen": "learning off", "rstdp": "trained, reward", "dish": "trained, DishBrain"}[rest[-1]]
    return f"{LABEL[brain]}{', sides scrambled' if 'lateral' in rest else ''}: {kind}"


def load(data: Path) -> tuple[dict, dict, dict]:
    """(test scores: arm -> seed -> mean over replicates, training rows, control rows)."""
    per = defaultdict(lambda: defaultdict(list))
    train, control = defaultdict(list), defaultdict(list)
    seen = set()
    for line in (data / "episodes_learning.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["arm"], r["phase"], r["rep"], r["seed"])
        if key in seen:
            raise ValueError(f"duplicate episode {key}")
        seen.add(key)
        if r["phase"] == "relog":      # rep 0 is the registered replay; later reps are exploratory extra draws
            per[r["arm"] + ("_relog" if r["rep"] == 0 else f"_draw{r['rep']}")][r["seed"]].append(r)
        elif r["phase"] == "test":
            per[r["arm"]][r["seed"]].append(r)
        elif r["phase"] == "train":
            train[r["arm"]].append(r)
        elif r["phase"] == "control":
            control[r["arm"]].append(r)
    for line in (data / "episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["arm"] in FIRST_RUN:
            per[r["arm"]][r["seed"]].append(r)
    return per, train, control


def load_extra(data: Path) -> dict[str, dict[str, list]]:
    """The exploratory phases run after the review (amendment 5): phase -> arm -> rows."""
    out = {"matched": defaultdict(list), "carry": defaultdict(list)}
    for line in (data / "episodes_learning.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["phase"] in out:
            out[r["phase"]][r["arm"]].append(r)
    return out


def paired_by_session(a: np.ndarray, b: np.ndarray, block: int = 10) -> dict:
    """As `paired`, but resampling whole scoring sessions (ten consecutive seeds played in one simulator
    session) instead of single games, because games in a session share the brain's running state."""
    d = (np.asarray(a, float) - np.asarray(b, float)).reshape(-1, block).mean(axis=1)
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, len(d), size=(BOOTSTRAPS, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(mean_difference=round(float(d.mean()), 1), ci_low=round(float(lo), 1), ci_high=round(float(hi), 1),
                verdict="higher" if lo > 0 else "lower" if hi < 0 else "no difference shown", sessions=len(d))


def _same_games(a: list[dict], b: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    base = {(r["rep"], r["seed"]): r["survived"] for r in b}
    both = [(r["survived"], base[(r["rep"], r["seed"])]) for r in a if (r["rep"], r["seed"]) in base]
    return np.array(both, float).reshape(-1, 2).T


def scores(per: dict, arm: str) -> np.ndarray:
    seeds = sorted(per[arm])
    if len({len(per[arm][s]) for s in seeds}) != 1:
        raise ValueError(f"{arm}: some seeds were played by more replicates than others")
    return np.array([np.mean([r["survived"] for r in per[arm][s]]) for s in seeds])


def rise(train: list[dict], control: list[dict]) -> dict | None:
    """L1: trained minus frozen on the same training games, last third of training minus first third."""
    base = {(r["rep"], r["seed"]): r["survived"] for r in control}
    d = defaultdict(list)
    n = max(r["episode"] for r in train) + 1
    for r in train:
        if (r["rep"], r["seed"]) in base:
            d[min(2, r["episode"] * 3 // n)].append(r["survived"] - base[(r["rep"], r["seed"])])
    if not d[0] or not d[2]:
        return None
    first, last = np.array(d[0], float), np.array(d[2], float)
    rng = np.random.default_rng(BOOT_SEED)
    boot = (last[rng.integers(0, len(last), (BOOTSTRAPS, len(last)))].mean(axis=1)
            - first[rng.integers(0, len(first), (BOOTSTRAPS, len(first)))].mean(axis=1))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(first_third=round(float(first.mean()), 1), last_third=round(float(last.mean()), 1),
                change=round(float(last.mean() - first.mean()), 1), ci_low=round(float(lo), 1),
                ci_high=round(float(hi), 1), n_first=len(first), n_last=len(last),
                verdict="rises" if lo > 0 else "falls" if hi < 0 else "no change shown")


def summarise(per: dict, train: dict, control: dict, extra: dict | None = None) -> dict:
    out: dict = dict(arms={}, tests=[], checks={})
    for arm in sorted(per):
        s = scores(per, arm)
        rows = [r for seed in per[arm] for r in per[arm][seed]]
        tics = sum(r["left"] + r["stay"] + r["right"] for r in rows) or 1
        out["arms"][arm] = dict(label=label(arm.removesuffix("_relog")), mean=round(float(s.mean()), 1),
                                median=round(float(np.median(s)), 1), seeds=len(s),
                                replicates=len(next(iter(per[arm].values()))),
                                share_left=round(sum(r["left"] for r in rows) / tics, 3),
                                share_stay=round(sum(r["stay"] for r in rows) / tics, 3),
                                share_right=round(sum(r["right"] for r in rows) / tics, 3),
                                pulses=sum(r.get("pulses", 0) for r in rows),
                                spikes_left=sum(r.get("spikes_left", 0) for r in rows),
                                spikes_right=sum(r.get("spikes_right", 0) for r in rows))
    for arm in sorted(train):
        rows = train[arm]
        out.setdefault("training", {})[arm] = dict(
            games=len(rows), replicates=len({r["rep"] for r in rows}), mean=round(float(np.mean([r["survived"] for r in rows])), 1),
            hits=sum(r["hits"] for r in rows), good_events=sum(r["goods"] for r in rows),
            held_tics=sum(r["held"] for r in rows), pulses_lost=sum(r.get("pulses_lost", 0) for r in rows),
            control_games=len(control.get(arm, [])),
            control_mean=round(float(np.mean([r["survived"] for r in control[arm]])), 1) if control.get(arm) else None)
        base = {(r["rep"], r["seed"]): r["survived"] for r in control.get(arm, [])}
        both = [(r["survived"], base[(r["rep"], r["seed"])]) for r in rows if (r["rep"], r["seed"]) in base]
        if both:
            # Not a registered test (amendment 5): the gap over every training game, not its change.
            a, b = np.array(both, float).T
            out["training"][arm]["gap_all_games"] = paired(a, b)

    def test(name, question, a, b):
        if a in per and b in per and len(per[a]) == len(per[b]) == 50:
            out["tests"].append(dict(test=name, question=question, first=a, second=b,
                                     **paired(scores(per, a), scores(per, b))))

    for brain in BRAINS + ("generic",):
        for mode, _ in MODES:
            arm = f"{brain}_{mode}"
            if arm not in ARMS:
                continue
            r = rise(train.get(arm, []), control.get(arm, [])) if train.get(arm) else None
            if r:
                out["tests"].append(dict(test="L1", question="survival rises with training", first=arm,
                                         second=f"{frozen_arm(arm)} on the training games", **r))
            test("L2", "trained beats the same brain with learning off", arm, frozen_arm(arm))
            test("L3", "real wiring learns better than the same wiring with sides scrambled", arm, f"{brain}_lateral_{mode}")
            test("L4", "trained beats Cortical Labs' random source", arm, "cl_random")
            test("L5", "trained against the software reflex", arm, "reflex")
            if brain == "worm":
                test("G", "worm wiring against a random network of the same size, both trained", arm, f"generic_{mode}")
        test("F", "learning off against Cortical Labs' random source", f"{brain}_frozen", "cl_random")
    if "fly_frozen" in per and "fly" in per:
        a, b = scores(per, "fly_frozen"), scores(per, "fly")
        out["checks"]["fly_frozen_reproduces_first_run_fly"] = dict(
            seeds_identical=int((a == b).sum()), of=len(a), mean_new=round(float(a.mean()), 1),
            mean_first_run=round(float(b.mean()), 1), largest_difference=int(np.abs(a - b).max()),
            seeds_within_2_tics=int((np.abs(a - b) <= 2).sum()), **{"paired_" + k: v for k, v in paired(a, b).items()})
    for arm in ("reflex", "cl_random"):
        if arm + "_relog" in per:
            a, b = scores(per, arm + "_relog"), scores(per, arm)[: len(per[arm + "_relog"])]
            out["checks"][f"{arm}_relog_reproduces_first_run"] = dict(
                seeds_identical=int((a == b).sum()), of=len(a), mean_new=round(float(a.mean()), 1),
                mean_first_run=round(float(b.mean()), 1), largest_difference=int(np.abs(a - b).max()))
    ex = out["exploratory"] = {}
    # After the review (amendment 5). L2 again, resampling scoring sessions instead of single games.
    ex["l2_resampling_sessions"] = [
        dict(first=t["first"], second=t["second"], **paired_by_session(scores(per, t["first"]), scores(per, t["second"])))
        for t in out["tests"] if t["test"] == "L2"]
    for arm, rows in sorted((extra or {}).get("matched", {}).items()):
        # L1 and the training gap again, against a baseline that shares training's sessions and feedback stream.
        a, b = _same_games(train.get(arm, []), rows)
        if len(a):
            ex.setdefault("matched_baseline", {})[arm] = dict(
                games=len(rows), mean=round(float(np.mean([r["survived"] for r in rows])), 1),
                l1=rise(train[arm], rows), gap_all_games=paired(a, b))
    for arm, rows in sorted((extra or {}).get("carry", {}).items()):
        # The brain training left behind, learning off, feedback on, on the training games.
        entry = ex.setdefault("carry", {}).setdefault(arm, dict(
            games=len(rows), mean=round(float(np.mean([r["survived"] for r in rows])), 1)))
        a, b = _same_games(rows, extra["matched"].get(arm, []))
        if len(a):
            entry["against_never_trained_same_feedback"] = paired(a, b)
        a, b = _same_games(train.get(arm, []), rows)
        if len(a):
            entry["learning_on_against_carry"] = paired(a, b)
    draws = ["cl_random", "cl_random_relog"] + sorted(a for a in per if a.startswith("cl_random_draw"))
    draws = [a for a in draws if a in per and len(per[a]) == 50]
    if len(draws) > 2:
        # Exploratory (amendment 5): the random source is a different stream of spikes each time it is
        # played, so one 50-game draw is a noisy yardstick. Compare against the per-seed mean of all draws.
        pooled = np.mean([scores(per, a) for a in draws], axis=0)
        ex.update(cl_random_draws={a: round(float(scores(per, a).mean()), 1) for a in draws},
                  cl_random_all_draws_mean=round(float(pooled.mean()), 1), against_all_draws=[])
        for arm in ["fly", "reflex"] + sorted(a for a in per if a in ARMS):
            if len(per[arm]) == 50:
                ex["against_all_draws"].append(dict(first=arm, **paired(scores(per, arm), pooled)))
    return out


def charts(per: dict, train: dict, control: dict, summary: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hue = {"fly": "#b4532a", "worm": "#2a7a6b", "culture": "#3d5a99", "generic": "#7a6f8a"}
    grey = "#9a958c"
    arms = [a for a in per if not a.endswith("_relog") and "_draw" not in a]
    arms.sort(key=lambda a: scores(per, a).mean())
    fig, ax = plt.subplots(figsize=(9.2, 0.36 * len(arms) + 1.4), facecolor=BG)
    _style(ax)
    rng = np.random.default_rng(0)
    for i, a in enumerate(arms):
        s = scores(per, a)
        c = hue.get(a.split("_")[0], grey) if a in ARMS else grey
        ax.scatter(s, i + rng.uniform(-0.18, 0.18, len(s)), s=10, color=c, alpha=0.25, linewidths=0)
        boot = s[np.random.default_rng(BOOT_SEED).integers(0, len(s), size=(BOOTSTRAPS, len(s)))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        ax.plot([lo, hi], [i, i], color=INK, linewidth=2, solid_capstyle="round")
        ax.scatter([s.mean()], [i], s=46, color=c, edgecolors=INK, linewidths=0.8, zorder=3)
        ax.text(max(s.max(), hi) + 12, i, f"{s.mean():.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(arms)), [summary["arms"][a]["label"] for a in arms], fontsize=8.5)
    ax.set_xlabel("Tics survived per game (35 tics = 1 second)\ndot = mean of 50 games, bar = 95% interval", fontsize=9)
    ax.set_title("Survival on the 50 registered games, learning switched off for scoring", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "learning_survival_by_arm.png", dpi=160, facecolor=BG)
    plt.close(fig)

    fig, axes = plt.subplots(len(MODES), 4, figsize=(14, 5.8), facecolor=BG, sharey=True)
    for row, (mode, mode_name) in enumerate(MODES):
        for col, brain in enumerate(BRAINS + ("generic",)):
            ax = axes[row][col]
            _style(ax)
            arm = f"{brain}_{mode}"
            for rows, colour, name in ((control.get(arm, []), grey, "learning off, same games"),
                                       (train.get(arm, []), hue[brain], "learning on")):
                if not rows:
                    continue
                by = defaultdict(list)
                order = {s: i for i, s in enumerate(sorted({r["seed"] % 1000 for r in rows}))}
                for r in rows:
                    by[order[r["seed"] % 1000]].append(r["survived"])
                x = np.array(sorted(by))
                y = np.array([np.mean(by[k]) for k in x])
                k = 10
                smooth = np.convolve(y, np.ones(k) / k, mode="valid")
                ax.plot(x, y, color=colour, alpha=0.18, linewidth=0.8)
                ax.plot(x[k - 1:], smooth, color=colour, linewidth=2, label=name)
            ax.set_title(f"{LABEL[brain]}\n{mode_name}", loc="left", fontsize=9, color=INK)
            if row == len(MODES) - 1:
                ax.set_xlabel("Training game", fontsize=8.5)
            if col == 0:
                ax.set_ylabel("Tics survived\n(10-game average)", fontsize=8.5)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Learning curves: survival over training games, against the same brain with learning off",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160, facecolor=BG)
    plt.close(fig)

    tests = [t for t in summary["tests"] if t["test"] in ("L1", "L2", "L3", "L4")]
    fig, ax = plt.subplots(figsize=(9.2, 0.33 * len(tests) + 1.4), facecolor=BG)
    _style(ax)
    for i, t in enumerate(reversed(tests)):
        mid = t.get("mean_difference", t.get("change"))
        c = hue.get(t["first"].split("_")[0], grey)
        ax.plot([t["ci_low"], t["ci_high"]], [i, i], color=INK, linewidth=2, solid_capstyle="round")
        ax.scatter([mid], [i], s=46, color=c, edgecolors=INK, linewidths=0.8, zorder=3)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(range(len(tests)), [f"{t['test']}  {label(t['first'])}" for t in reversed(tests)], fontsize=8)
    ax.set_xlabel("Difference in tics survived, with 95% interval\n(right of the line = the trained brain is ahead)", fontsize=9)
    ax.set_title("The learning tests: L1 rises with training, L2 beats learning-off,\nL3 beats sides-scrambled, L4 beats Cortical Labs' random source",
                 loc="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(out / "learning_tests.png", dpi=160, facecolor=BG)
    plt.close(fig)


def weight_changes(root: Path, arms: list[str] | None = None) -> dict:
    """How far each trained brain's plastic connections ended from where they started (saved weights
    against a freshly built brain). Shares are of the plastic connections; a ceiling is three times the
    starting weight."""
    from dives.spiking import brains

    from .learn import final_weights, source_seed

    out = {}
    for arm in arms or [a for a, spec in ARMS.items() if spec["mode"] != "off"]:
        spec = ARMS[arm]
        for rep in range(spec["replicates"]):
            path = final_weights(root, arm, rep)
            if not path.exists():
                continue
            brain = brains.build(spec["brain"], spec["wiring"], source_seed(arm, rep), "off")
            net = brain.net
            w, w0 = np.load(path).astype(float), net.w0.astype(float)
            rel = (w - w0) / w0
            # plastic connections leaving the neurons the game's pulses land on: total strength now / at the start
            first = np.isin(net.p_pre, np.concatenate([brain.pools[c] for c in brain.stim_channels]))
            out[f"{arm}.r{rep}"] = dict(
                input_connections=int(first.sum()),
                input_strength_left=round(float(w[first].sum() / w0[first].sum()), 3) if first.any() else None,
                plastic=int(w.size), mean_abs_change=round(float(np.abs(rel).mean()), 4),
                share_moved_over_5pct=round(float((np.abs(rel) > 0.05).mean()), 4),
                share_weaker=round(float((rel < -0.05).mean()), 4), share_stronger=round(float((rel > 0.05).mean()), 4),
                share_at_zero=round(float((w <= 1e-6).mean()), 4),
                share_at_ceiling=round(float((w >= net.p_max - 1e-4).mean()), 4))
    return out


def movement(archive_traces: Path) -> dict:
    """From every scored game's trace: how often a step was commanded, and how often the player's
    recorded position was the same on the next tic. The trace holds the position rounded to a whole map
    unit (`learn.Doom.scene`), so "the same" also covers a move of under a unit, a start and a reversal:
    it is not a measure of touching a wall. A step command is not a dodge."""
    tally = defaultdict(lambda: [0, 0, 0])
    for path in sorted(archive_traces.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                t = json.loads(line)
                if t.get("rep", 0) and t["arm"] in ("cl_random", "reflex"):
                    continue                                   # extra draws of the random source
                tics = t["tics"]
                c = tally[t["arm"]]
                for now, nxt in zip(tics, tics[1:]):
                    c[0] += 1
                    if now[0]:
                        c[1] += 1
                        c[2] += nxt[7] == now[7]
    return {arm: dict(tics=c[0], share_step_commanded=round(c[1] / c[0], 3),
                      share_of_steps_rounded_position_unchanged=round(c[2] / c[1], 3) if c[1] else None)
            for arm, c in sorted(tally.items())}


def replay(archive_traces: Path, out: Path) -> int:
    """Copy the per-tic traces of a few seeds into git-sized files, one per arm (replicate 0 only)."""
    out.mkdir(parents=True, exist_ok=True)
    keep = defaultdict(dict)
    for path in sorted(archive_traces.glob("*.r0.*.jsonl.gz")):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                t = json.loads(line)
                if t["seed"] in REPLAY_SEEDS:
                    keep[t["arm"]][t["seed"]] = t
    fields = ["action (-1 left, 0 stay, 1 right)", "looming energy, left half", "looming energy, right half",
              "pulses sent, left channels", "pulses sent, right channels", "read-out spikes voting left",
              "read-out spikes voting right", "player position along the wall (map units)", "player health",
              "fireballs as [x, y] in map units (player's wall is at x = -416, monsters at x = 64)"]
    for arm, by_seed in keep.items():
        doc = dict(arm=arm, fields=fields, episodes=[by_seed[s] for s in sorted(by_seed)])
        (out / f"{arm}.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    return len(keep)


def collect(root: Path, out: Path) -> int:
    """Gather the runner's per-phase files (`episodes_*.jsonl` in the archive) into the one committed file.
    The run was stopped and resumed, and phases ran side by side into separate files; an episode that
    appears twice must be the same row both times."""
    order = {"train": 0, "control": 1, "test": 2, "relog": 3, "matched": 4, "carry": 5}
    rows: dict[tuple, dict] = {}
    for path in sorted(root.glob("episodes_*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = (order[r["phase"]], r["arm"], r["rep"], r["seed"])
            if rows.setdefault(key, r) != r:
                raise ValueError(f"{path.name}: episode {key} differs from an earlier copy")
    out.write_text("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)))
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    dive = Path(argv[0])
    data = dive / "findings" / "data"
    if len(argv) > 1 and any(Path(argv[1]).glob("episodes_*.jsonl")):
        print(collect(Path(argv[1]), data / "episodes_learning.jsonl"), "episodes collected")
    per, train, control = load(data)
    summary = summarise(per, train, control, load_extra(data))
    if len(argv) > 1:
        summary["weights"] = weight_changes(Path(argv[1]))
        summary["exploratory"]["movement"] = movement(Path(argv[1]) / "traces")
    (data / "summary_learning.json").write_text(json.dumps(summary, indent=1) + "\n")
    charts(per, train, control, summary, dive / "findings" / "charts")
    if len(argv) > 1:
        print(replay(Path(argv[1]) / "traces", data / "traces"), "arms with replay traces")
    for t in summary["tests"]:
        print(t["test"], t["first"], "vs", t["second"], t.get("mean_difference", t.get("change")), t["ci_low"], t["ci_high"], t["verdict"])
    print(summary["checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
