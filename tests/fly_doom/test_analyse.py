"""The scoring rule: paired differences, bootstrap interval, the README's verdict words."""

import json

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import analyse  # noqa: E402


def test_paired_verdicts():
    base = np.arange(50) * 3 + 100
    up = analyse.paired(base + 40 + (np.arange(50) % 5), base)
    assert up["verdict"] == "higher" and up["ci_low"] > 0 and up["n"] == 50 and up["seeds_first_higher"] == 50
    assert analyse.paired(base, base + 40 + (np.arange(50) % 5))["verdict"] == "lower"
    noise = np.random.default_rng(1).normal(0, 50, 50)
    flat = analyse.paired(base + noise, base)
    assert flat["verdict"] == "no difference shown" and flat["ci_low"] < 0 < flat["ci_high"]
    same = analyse.paired(base, base)
    assert same["mean_difference"] == 0 and same["verdict"] == "no difference shown" and same["seeds_equal"] == 50


def test_summarise_requires_the_same_seeds_and_no_duplicates(tmp_path):
    rows = [dict(arm=a, seed=s, survived=100 + s + (50 if a == "fly" else 0), left=1, stay=2, right=1)
            for a in ("random", "fly") for s in range(1, 11)]
    p = tmp_path / "episodes.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = analyse.summarise(analyse.load(p))
    assert s["episodes_per_arm"] == 10 and s["arms"]["fly"]["mean"] == 155.5
    h1 = next(c for c in s["comparisons"] if c["test"] == "H1")
    assert h1["mean_difference"] == 50 and h1["verdict"] == "higher"
    p.write_text(p.read_text() + json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError):
        analyse.load(p)
    p.write_text("\n".join(json.dumps(r) for r in rows[:-1]) + "\n")
    with pytest.raises(ValueError):
        analyse.summarise(analyse.load(p))


def test_a_tagged_analysis_reads_and_writes_its_own_files_and_leaves_the_first_runs_alone(tmp_path):
    pytest.importorskip("matplotlib")
    import json

    data = tmp_path / "findings" / "data"
    data.mkdir(parents=True)
    arms = ("random", "still", "reflex", "cl_random", "fly", "fly_steer4", "fly_mirror", "fly_shuffled")
    rows = [dict(arm=a, seed=s, survived=100 + 10 * i + s, left=1, stay=2, right=1)
            for i, a in enumerate(arms) for s in (1, 2, 3)]
    (data / "episodes_published.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (data / "summary.json").write_text("the first run's\n")
    assert analyse.main([str(tmp_path), "--tag", "published"]) == 0
    assert (data / "summary.json").read_text() == "the first run's\n"
    got = json.loads((data / "summary_published.json").read_text())
    assert got["arms"]["fly"]["mean"] == pytest.approx(142.0)
    assert (tmp_path / "findings" / "charts" / "published" / "survival_by_arm.png").exists()
    assert not (tmp_path / "findings" / "charts" / "survival_by_arm.png").exists()


def test_a_tagged_analysis_uses_its_own_probe_and_its_own_run_date(tmp_path, monkeypatch):
    data = tmp_path / "findings" / "data"
    data.mkdir(parents=True)
    arms = ("random", "still", "reflex", "cl_random", "fly", "fly_steer4", "fly_mirror", "fly_shuffled")
    rows = [dict(arm=a, seed=s, survived=100 + s, left=1, stay=2, right=1) for a in arms for s in (1, 2, 3)]
    (data / "episodes_published.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (data / "probe.json").write_text('{"which": "first"}')
    (data / "probe_published.json").write_text('{"which": "published"}')
    seen = {}
    monkeypatch.setattr(analyse, "charts", lambda arms, summary, probe, out, ran=None: seen.update(probe=probe, ran=ran, out=out))
    assert analyse.main([str(tmp_path), "--tag", "published", "--ran", "8 December 2026"]) == 0
    assert seen["probe"] == {"which": "published"} and seen["ran"] == "8 December 2026"
    assert seen["out"].name == "published"


def test_the_chart_footer_prints_the_run_date_it_is_given(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib.figure

    texts = []
    real = matplotlib.figure.Figure.text
    monkeypatch.setattr(matplotlib.figure.Figure, "text", lambda self, x, y, s, **kw: (texts.append(s), real(self, x, y, s, **kw))[1])
    arms = ("random", "still", "reflex", "cl_random", "fly", "fly_steer4", "fly_mirror", "fly_shuffled")
    rows = {a: {s: dict(arm=a, seed=s, survived=100 + 10 * i + s, left=1, stay=2, right=1) for s in (1, 2, 3)}
            for i, a in enumerate(arms)}
    for ran, want in (("8 December 2026", "8 December 2026"), (None, "4 December 2026")):
        texts.clear()
        analyse.charts(rows, analyse.summarise(rows), None, tmp_path, ran=ran)
        footer = [t for t in texts if t.startswith("Source: Deeper Than Data run")]
        assert footer and f"run, {want}." in footer[0]
