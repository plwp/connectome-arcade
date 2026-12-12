"""The third learning pass's read-out quotes the stored data, and the stored summary follows from the stored games."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("numba")

from dives.fly_doom import analyse_pass3, pass3_beside  # noqa: E402

DIVE = Path(__file__).resolve().parents[2] / "dives" / "2026-fly-connectome-doom"
DATA = DIVE / "findings" / "data"
SHA = "c35084b785e84b5477966319d1d447d819ecd030b463c460f7f95995c4e58b07"


@pytest.fixture(scope="module")
def games(tmp_path_factory):
    raw = gzip.decompress((DATA / "episodes_pass3.jsonl.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == SHA
    path = tmp_path_factory.mktemp("pass3") / "episodes_pass3.jsonl"
    path.write_bytes(raw)
    return path


def test_the_stored_games_are_the_file_the_job_wrote_and_the_readme_names_it(games):
    assert SHA in (DIVE / "README.md").read_text()
    assert len(games.read_text().splitlines()) == 36160


def test_the_stored_summary_follows_from_the_stored_games(games, tmp_path):
    out = tmp_path / "again.json"
    assert analyse_pass3.main([str(games), str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads((DATA / "summary_pass3.json").read_text())


def test_the_figures_beside_the_tests_that_come_from_the_games_follow_from_them(games):
    rows = [json.loads(line) for line in games.read_text().splitlines()]
    stored = json.loads((DATA / "pass3_beside.json").read_text())
    assert pass3_beside.per_replicate(rows) == stored["per_replicate"]
    assert pass3_beside.stepped(rows) == stored["stepped"]
    assert pass3_beside.each_replicate(rows) == stored["each"]
    assert set(stored["away"]) == set(stored["stepped"]) and len(stored["weights"]) == 20


def test_every_table_in_the_read_out_is_the_one_the_stored_data_gives():
    text = (DIVE / "findings" / "readout.md").read_text()
    tables = pass3_beside.tables(json.loads((DATA / "summary_pass3.json").read_text()),
                                 json.loads((DATA / "pass3_beside.json").read_text()))
    assert set(tables) == {"arms", "tests", "weights", "each"}
    for name, table in tables.items():
        assert table in text, name


def test_the_read_out_says_only_what_the_registered_rule_allows():
    said = json.loads((DATA / "summary_pass3.json").read_text())["said"]
    learned = sorted(a for a, v in said.items() if v["learns_to_survive_longer"])
    assert learned == ["culture_dish3", "worm_dish3"]
    assert not said["fly_dish3"]["learns_to_survive_longer"]
    text = " ".join((DIVE / "findings" / "readout.md").read_text().split())
    each = json.loads((DATA / "pass3_beside.json").read_text())["each"]
    alone = {arm: [r["L1"]["verdict"] == "rises" and r["L2"]["verdict"] == "higher" for r in each[arm].values()]
             for arm in learned}
    assert alone == {"culture_dish3": [False, False], "worm_dish3": [True, True]}
    twins = [[x["verdict"] for x in r["L3"].values()] for r in each["worm_dish3"].values()]
    assert twins == [["higher", "no difference shown"]] * 2
    assert "the fly learned" not in text.lower() and "fly model learned" not in text.lower()
    for line in ("**Worm, DishBrain protocol: passes.**", "Each of its two trained replicates passes both halves on its own.",
                 "**Culture, DishBrain protocol: passes pooled, as registered. Neither culture passes both halves alone.**",
                 "**\"Its real wiring is why\" rests on one scrambled twin.**",
                 "**Fly, DishBrain protocol: does not pass, narrowly.**",
                 "By the rule written beforehand the fly did not learn.", "It is one pass and has not been repeated."):
        assert line in text, line
