"""The fly's second-pass figures in the read-out are the stored ones."""

import json
from pathlib import Path

DIVE = Path(__file__).resolve().parents[2] / "dives" / "2026-dishbrain-pong"
DATA = DIVE / "findings" / "data"
NAMES = {"frozen": "learning off", "stim": "full feedback", "silent": "silence"}


def test_the_flys_table_and_verdicts_are_what_the_stored_sessions_and_summary_give():
    rows = [json.loads(line) for line in (DATA / "sessions_pass2.jsonl").open()]
    assert len(rows) == 484
    fly = [r for r in rows if r["brain"] == "fly"]
    assert len(fly) == 36 and {r["rules"] for r in fly} == {2} and sum(r["pulses_lost"] for r in fly) == 0
    summary = json.loads((DATA / "summary_pass2.json").read_text())
    follows = json.loads((DATA / "fly_pass2_tracking.json").read_text())
    text = (DIVE / "findings" / "readout_pass2.md").read_text()
    for config in ("straight", "swapped"):
        b = summary["brains"][f"fly.{config}"]
        assert b["learns"] is False and b["sessions"] == 6
        for cond, name in NAMES.items():
            mine = [r for r in fly if r["config"] == config and r["condition"] == cond]
            hits, balls = sum(r["hits"] for r in mine), sum(r["hits"] + r["misses"] for r in mine)
            c = b["conditions"][cond]
            lengths = f"{c['t1_rally_length']:.2f} | {c['t2_rally_length']:.2f}" if config == "straight" else " | "
            corr = f"{follows[f'fly.{config}.{cond}']['follows']:+.2f}".replace("-", "−")
            line = f"| {config.capitalize()} | {name} | {hits:,} of {balls:,} ({100 * hits / balls:.1f}%) | {lengths} | {corr} |"
            assert line.replace("|  |  |", "| | |") in text, line
    t = summary["brains"]["fly.straight"]["tests"]
    assert [t[k]["verdict"] for k in ("L1", "L2", "L2_hit_rate", "F1")] == ["no difference shown", "higher", "higher", "higher"]
    assert t["F1_hit_rate"]["verdict"] == "higher"                    # F1 and F1h: the registered word, and the read-out says so
    assert 'by the registered word, it "responds to the feedback stimulation"' in " ".join(text.split())
    stim, silent = (sum(r["hits"] for r in fly if r["config"] == "straight" and r["condition"] == c) for c in ("stim", "silent"))
    assert (stim, silent) == (93, 79) and "93 balls returned with feedback against 79 in silence" in " ".join(text.split())
    unbroken = sum(r["misses"] == 0 for r in fly if r["config"] == "swapped")
    assert f"{unbroken} of its 18 sessions are one unbroken rally of 203 hits." in " ".join(text.split())
    s = summary["brains"]["fly.swapped"]["tests"]
    assert s["L1"]["verdict"] == s["L2"]["verdict"] == s["F1"]["verdict"] == "not scorable"
    assert s["L2_hit_rate"]["verdict"] == s["F1_hit_rate"]["verdict"] == "no difference shown"
    flat = " ".join(text.split())
    assert "By the registered rules the fly did not learn Pong, in either arrangement." in flat
    assert "the fly learned" not in flat.lower()
