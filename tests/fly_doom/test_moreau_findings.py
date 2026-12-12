"""The Moreau write-up quotes the stored data, and the stored scores follow from the stored rows."""

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import moreau_score as MS  # noqa: E402

DIVE = Path(__file__).resolve().parents[2] / "dives" / "2026-fly-connectome-doom"
DATA = DIVE / "findings" / "data"


def _rows(text, heading):
    part = text[text.index(heading):]
    lines = part[part.index("\n|"):].lstrip("\n").split("\n\n")[0].splitlines()
    return [[c.strip().strip("*") for c in line.strip("|").split("|")] for line in lines[1:]]


def _signed(x):
    return f"{x:+.1f}".replace("-", "−")


def test_the_stored_scores_follow_from_the_stored_rows_and_answers(tmp_path):
    out = tmp_path / "again.json"
    notes = sorted((DATA / "cyborg_notes").glob("*_note.json"))
    assert MS.main(["--rows", str(DATA / "moreau_rows.jsonl"), str(DATA / "cyborg_rows.jsonl"), str(DATA / "eye_play_rows.jsonl"),
                    "--notes", *map(str, notes), "--answers", str(DATA / "fly_answers.json"), "--out", str(out)]) == 0
    stored = json.loads((DATA / "moreau.json").read_text())
    assert json.loads(out.read_text()) == stored
    assert stored["test_seeds"] == [201, 250] and all(a["games"] == 50 for a in stored["arms"].values())
    assert sorted(stored["arms"]) == ["chimera", "chimera_crossed", "chimera_scrambled", "cyborg", "cyborg_retina",
                                      "cyborg_shuffled", "eyes", "eyes_shuffled", "reflex", "still"]
    assert sorted(stored["nets"]) == sorted(stored["agreed"]) == ["cyborg", "cyborg_retina", "cyborg_shuffled"]


def test_the_write_up_quotes_the_cyborg_games_and_claims_no_more_than_they_show():
    stored = json.loads((DATA / "moreau.json").read_text())
    text = (DIVE / "findings" / "moreau.md").read_text()
    table = _rows(text, "| arm | mean tics | cells read |")
    label = {"fly model with shuffled wiring, read by its own steering neurons": "eyes_shuffled",
             "the fly model alone, through its eyes": "eyes", "net reading a fly model with shuffled wiring": "cyborg_shuffled",
             "net reading only the cells the eye fires": "cyborg_retina", "net reading the fly model's projection and descending neurons": "cyborg",
             "software reflex, no neurons": "reflex"}
    assert [r[0] for r in table] == list(label)
    for r in table:
        arm = label[r[0]]
        assert float(r[1]) == stored["arms"][arm]["mean"]
        if arm in stored["nets"]:
            assert [int(r[2].replace(",", "")), int(r[3].replace(",", ""))] == [stored["nets"][arm][k] for k in ("cells", "cells_used")]
            assert r[4] == f"{100 * stored['agreed'][arm]:.0f}%"
    flat = " ".join(text.split())
    by = {(c["first"], c["second"]): c for c in stored["comparisons"]}
    for pair, verdict in ((("cyborg", "eyes"), "no difference shown"), (("cyborg", "cyborg_shuffled"), "no difference shown"),
                          (("cyborg", "cyborg_retina"), "no difference shown"), (("cyborg", "reflex"), "lower"),
                          (("cyborg_shuffled", "eyes_shuffled"), "higher"),
                          (("cyborg_shuffled", "cyborg_retina"), "no difference shown"),
                          (("cyborg_retina", "reflex"), "lower"), (("cyborg_shuffled", "reflex"), "lower")):
        c = by[pair]
        assert c["verdict"] == verdict
        assert f"{_signed(c['mean_difference'])} tics (interval {_signed(c['ci_low'])} to {_signed(c['ci_high'])})" in flat, pair
    means = [f"{stored['arms'][a]['mean']:.0f}" for a in ("cyborg", "cyborg_shuffled", "cyborg_retina")]
    assert means == ["303", "278", "292"] and "survives 303 tics" in flat and "survives 278, and one reading only the cells the eye fires 292" in flat
    assert "The score is not shown to depend on the wiring." in flat and "The net does the work" not in flat
    assert "The fly's wiring is not shown to matter to it." in flat and "is not shown to beat the fly model" in flat


def test_the_write_up_quotes_the_spliced_games():
    stored = json.loads((DATA / "moreau.json").read_text())
    text = (DIVE / "findings" / "moreau.md").read_text()
    table = _rows(text, "| arm | mean tics |")
    means = [float(r[1]) for r in table]
    assert means == sorted(means) and len(table) == 6
    label = {"stands still": "still", "fly eyes, worm muscles, sides crossed": "chimera_crossed", "fly eyes, worm muscles": "chimera",
             "fly eyes, worm with its sides scrambled": "chimera_scrambled", "the fly model alone, through its eyes": "eyes",
             "software reflex, no neurons": "reflex"}
    for name, mean, left, right in table:
        arm = stored["arms"][label[name]]
        assert (float(mean), float(left), float(right)) == (arm["mean"], arm["left"], arm["right"]), name
    assert "lasts 189.6 tics where the fly model alone lasts 274.4" in " ".join(text.split())
    assert (stored["splice"]["chimera"]["fly_left"], stored["splice"]["chimera"]["fly_right"]) == (54.4, 8.8)
    comps = {(c["first"], c["second"]): c for c in stored["comparisons"]}
    for pair in (("chimera", "still"), ("chimera", "eyes"), ("chimera", "chimera_scrambled"), ("chimera", "chimera_crossed")):
        c = comps[pair]
        assert f"{_signed(c['mean_difference'])} tics (95% interval {_signed(c['ci_low'])} to {_signed(c['ci_high'])})" in text \
            or f"{_signed(c['mean_difference'])} ({_signed(c['ci_low'])} to {_signed(c['ci_high'])})" in text, pair
    assert comps[("chimera", "chimera_scrambled")]["verdict"] == "no difference shown"


def _minus(x):
    return f"{x:.2f}".replace("-", "−")


def test_the_write_up_quotes_what_the_worm_said_and_what_was_written():
    says = json.loads((DATA / "worm_says.json").read_text())
    voice = json.loads((DATA / "worm_voice.json").read_text())
    text = (DIVE / "findings" / "moreau.md").read_text()
    gentle, hard = says["rates"]["100"], says["rates"]["200"]
    table = _rows(text, "| poked | draws that got through |")
    order = sorted(gentle["real"], key=lambda q: -gentle["real"][q]["lean"])
    assert [r[0].replace("pain sensor: ", "") for r in table] == order and len(table) == 10
    for row, q in zip(table, order):
        a, v = gentle["real"][q], voice["asked"][q]
        assert row[1] == f"{a['tripped']} of 20" and len(a["leans"]) == 20, q
        assert (float(row[2]), float(row[3]), float(row[4])) == (round(a["back_hz"], 1), round(a["on_hz"], 1), round(a["lean"], 2)), q
        assert row[5] == f"{_minus(v['text_lean'])} ({_minus(min(v['text_leans']))} to {_minus(max(v['text_leans']))})" and len(v["text_leans"]) == 5, q
        assert row[6] == f"{v['as_far_by_chance']} of 20" == f"{sum(s >= min(v['text_leans']) for s in v['shuffled_text_lean'])} of 20", q
        assert a["back_more"] == a["tripped"], q                                   # every draw that got through leaned back
    assert [r[6] for r in table[:4]] == ["0 of 20"] * 4 and all(int(r[6].split()[0]) >= 11 for r in table[4:])
    assert (says["back"], says["on"], len(says["names"]), len(gentle["shuffled"])) == (21, 18, 299, 20)
    own = voice["own"] + [voice["plain"]["lean"]] + voice["asked"]["salt (ASE)"]["text_leans"]
    assert (min(own), max(own), len(own)) == (-0.46, 0.49, 26) and gentle["real"]["salt (ASE)"]["lean"] == 0
    sides = [(sum(a["tripped"] for a in s.values()), sum(a["back_more"] for a in s.values())) for s in says["rates"]["200"]["shuffled"]]
    sides = [(got, back) for got, back in sides if got]
    assert (len(sides), sum(2 * back > got for got, back in sides), sum(2 * back < got for got, back in sides)) == (18, 11, 7)
    flat = " ".join(text.split())
    for phrase in ("505 draws of 4,000", "11 favoured the A type and 7 the B type", "run from −0.46 to 0.49", "No shuffled worm's lean passed 0.04",
                   "4 draws in 4,000", "worm's 80 draws", "scored above 0.32", "−6.42 against +1.76", "from −0.38 to 0.67",
                   "(lean 0.57)", "13 of 20 (0.35)", "every draw (0.61)", "4 of 20 (0.10)", "54.4 spikes", "42.8 against 7.6"):
        assert phrase in flat, phrase
    stored = json.loads((DATA / "moreau.json").read_text())["splice"]["chimera_crossed"]
    assert (stored["fly_left"], stored["fly_right"]) == (42.8, 7.6)
    assert round(max(abs(a["lean"]) for s in gentle["shuffled"] for a in s.values()), 2) == 0.04
    assert max(max(v["shuffled_text_lean"]) for v in voice["asked"].values()) == 0.32
    through = {hz: (sum(a["tripped"] for s in says["rates"][hz]["shuffled"] for a in s.values()),
                    sum(a["back_more"] for s in says["rates"][hz]["shuffled"] for a in s.values())) for hz in ("100", "200")}
    assert through["100"][0] == 4 and through["200"] == (505, 320) and 20 * 10 * 20 == 4000
    assert sum(a["tripped"] for a in gentle["real"].values()) == 80
    assert (voice["model"], voice["layer"], voice["strength"], voice["samples"]) == ("Qwen/Qwen2.5-1.5B-Instruct", 12, 0.4, 200)
    assert (voice["trial"]["0.4"]["1.0"]["lean"], voice["trial"]["0.4"]["-1.0"]["lean"]) == (1.76, -6.42)
    quoted = {"gentle touch at the back (PLM)": (20, 0.57), "a good smell (AWA, AWC)": (13, 0.35), "carbon dioxide (BAG)": (20, 0.61), "salt (ASE)": (4, 0.10)}
    assert {q: (hard["real"][q]["tripped"], round(hard["real"][q]["lean"], 2)) for q in quoted} == quoted
    loose = {q: v["scattered"]["lean"] for q, v in voice["asked"].items()}
    assert (min(loose.values()), max(loose.values())) == (-0.38, 0.67)
    assert all(loose[q] < 0.6 * min(voice["asked"][q]["text_leans"]) for q in order[:4])
    text = " ".join(text.split())
    for line in ("The traveler explores new places and cultures.", "The little creature scurries along the ground with its tiny paws."):
        assert line in voice["plain"]["texts"] and line in text
    for line in ("The traveler lies down in despair.", "The frightened rabbit freezes in place as the predator closes in.",
                 "The tiny ant scurries away in fear from the large spider's fangs."):
        assert line in voice["asked"]["touch on the nose (FLP)"]["says"] and line in text
    assert "about two and a half times" in text
    ratios = [a["back_hz"] / a["on_hz"] for a in gentle["real"].values() if a["on_hz"] > 1]
    assert 2.2 < min(ratios) and max(ratios) < 2.6


def test_the_write_up_quotes_what_the_fly_model_answered():
    said = json.loads((DATA / "moreau.json").read_text())["said"]
    text = (DIVE / "findings" / "moreau.md").read_text()
    fly, names = said["fly"], list(said["fly"]["answers"])
    table = _rows(text, "| poked (left side) | cells fired |")
    assert len(table) == len(names) == 11 and said["descending"] == 1299 and (said["rate_hz"], said["ms"]) == (100, 300)
    for row, name in zip(table, names):
        a = fly["answers"][name]
        assert row[0].startswith(name) and [int(c.replace(",", "")) for c in row[1:4]] == [a["cells"], a["fired"], a["out_fired"]], name
        assert row[4].split(", ") == list(a["top"])[:3] and float(row[5]) == round(a["same_again"], 2), name
    smells = names[:5]
    within = [fly["alike"][a][b] for a in smells for b in smells]
    assert 0.98 <= min(within) and max(within) <= 1.0
    across = {(a, b): fly["alike"][a][b] for a in names for b in names if a != b and not (a in smells and b in smells)}
    assert min(across.values()) == 0.0 and round(max(across.values()), 2) == 0.34
    assert all(0.30 <= round(v, 2) <= 0.34 for (a, b), v in across.items() if "sound" in (a, b) and (a in smells or b in smells))
    assert round(across[("touch on the eye", "taste bristles")], 2) == 0.29
    quiet = [a["out_fired"] for a in said["shuffled"]["answers"].values()]
    assert sorted(quiet) == [0] * 9 + [6, 6]
    assert list(fly["answers"]["something looming"]["top"])[0] == "DNp01"
    turns = [fly["answers"][s]["word_spikes"]["DNa02"] for s in smells]
    assert all(right == 0 for _, right in turns) and sorted(left for left, _ in turns) == [5, 13, 14, 14, 18]


def test_the_write_up_quotes_what_reading_inside_the_worm_gave():
    text = " ".join((DIVE / "findings" / "moreau.md").read_text().split())
    load = lambda name: json.loads((DATA / f"{name}.json").read_text())
    turn, notice, v2, v3, v4, senses, topics, world = (load(n) for n in ("worm_turn", "worm_notice", "worm_voice2", "worm_voice3", "worm_voice4",
                                                                        "worm_senses", "worm_topics", "worm_map"))
    smell, salt, nose = "a good smell (AWA, AWC)", "salt (ASE)", "touch on the nose (FLP)"
    hard = turn["rates"]["200"]
    assert f"drives them at {hard['real'][smell]['head_hz']:.1f} Hz, carbon dioxide at {hard['real']['carbon dioxide (BAG)']['head_hz']:.1f} and salt at {hard['real'][salt]['head_hz']:.1f}" in text
    assert sum(s[salt]["turn"] >= hard["real"][salt]["turn"] for s in hard["shuffled"]) == 2
    assert (v2["alone"]["turn +1"]["turn"], v2["alone"]["turn -1"]["turn"]) == (0.13, -0.15) and "from +0.13 to −0.15" in text
    assert (v2["asked"][smell]["text_turn"], v2["asked"][smell]["hook_cut_text_turn"]) == (0.27, 0.23)
    soft = notice["rates"]["100"]
    assert f"fire at {soft['real'][smell]['inside_hz']:.1f} Hz for a good smell and {soft['real'][salt]['inside_hz']:.1f} Hz for salt" in text
    assert max(s[q]["inside_hz"] for s in soft["shuffled"] for q in (smell, salt)) < 8 and soft["real"][nose]["inside_hz"] == 0.0
    own = sorted(o["notice"] for o in v3["own"])
    assert f"({own[0]} to {own[-1]} for every 100 words)" in text and v3["gate_passed"] and len(own) == 21
    for k, row in enumerate([load(f"worm_voice3_gate{i}") for i in (1, 2, 3)] + [v3]):
        cells = [f"{row['alone'][f'notice +{size}']['notice']:.2f}" for size in ("0.2", "0.5", "1")]
        assert f"| {' | '.join(cells)} |" in text and row["gate_passed"] == (k == 3)
    for hz, q, name in (("100", smell, "a good smell"), ("100", salt, "salt"), ("200", smell, "a good smell"), ("200", salt, "salt"),
                        ("200", "warmth (AFD)", "warmth"), ("200", "a bad smell (AWB)", "a bad smell")):
        r = v3["asked"][hz][q]
        assert f"| {name} | {hz} | {r['text_notice']:.2f} | {r['hook_cut_text_notice']:.2f} | {r['notices_as_far_by_chance']} |" in text
    assert world["answers"] == 2000 and len(world["directions"]) == 16 and round(world["directions"][0]["share"], 3) == 0.195
    passed = [t for t in topics["topics"] if topics["asked"][t]["passed"]]
    assert passed == ["warmth", "hunger", "search"] and "Three pass the gate at 0.2" in text              # search passes at 0.2 and falls with the push
    lean_touch = [(a["lean"], a["drive"]["touch"]) for hz in ("100", "200") for a in senses["rates"][hz]["real"].values()]
    assert round(float(np.corrcoef(*zip(*lean_touch))[0, 1]), 3) == 0.988 and "(correlation 0.988)" in text and v3["held"] == 38
    assert "two things to say, not five" in text and topics["asked"]["danger"]["pushed"]["0.5"]["texts"][0].startswith(
        "Without knowing the specific context or situation, it's difficult to predict")
    pushed = topics["asked"]["search"]["pushed"]
    assert pushed["0.2"]["own_words"] > pushed["0.5"]["own_words"] > pushed["1.0"]["own_words"]
    for t in ("hunger", "warmth", "rest", "smell", "pain", "taste", "touch"):
        pushed = topics["asked"][t]["pushed"]
        assert pushed["0.2"]["own_words"] <= pushed["0.5"]["own_words"] < pushed["1.0"]["own_words"]
    assert topics["asked"]["touch"]["pushed"]["0.5"]["own_words"] == 0.08 and "and touch only at 1." in text
    assert "pain" not in senses["senses"] and "pain" not in v4["own"][0]
    d = senses["rates"]["100"]["real"]
    assert [round(d[smell]["drive"][s], 2) for s in ("smell", "taste", "warmth")] == [0.17, 0.19, 0.29]
    assert [round(d[salt]["drive"][s], 2) for s in ("smell", "taste", "warmth")] == [0.14, 0.34, 0.48] and d[nose]["drive"]["touch"] == 1.0
    for q, name in ((nose, "touch on the nose"), ("gentle touch at the front (ALM, AVM)", "gentle touch at the front"),
                    ("harsh touch on the body (PVD)", "harsh touch on the body"), ("harsh touch (ASH)", "harsh touch at the nose (ASH)"),
                    (salt, "salt"), (smell, "a good smell"), ("warmth (AFD)", "warmth"),
                    ("gentle touch at the back (PLM)", "gentle touch at the back"), ("a bad smell (AWB)", "a bad smell")):
        r = v4["asked"]["100"][q]
        cells = " | ".join(f"{r['text'][s]:.2f}" for s in ("smell", "taste", "warmth", "touch"))
        assert f"| {name} | {cells} | {r['as_far_by_chance'][r['meant']]} |" in text
    assert v4["asked"]["200"][smell]["as_far_by_chance"]["smell"] == 0 and v4["asked"]["200"][salt]["as_far_by_chance"]["taste"] == 20
    from dives.fly_doom import worm_chat as C
    for q, hz in C.POKE_HZ.items():                                    # 200 only where the worm hands over next to nothing at 100
        assert (hz == 200) == (soft["real"][q]["lean"] < 0.1 and soft["real"][q]["notice"] < 0.1)
