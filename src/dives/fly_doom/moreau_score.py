"""Scores the spliced and the cyborg games against the arms already on file, game for game.

    uv run --extra fly python -m dives.fly_doom.moreau_score --rows moreau_rows.jsonl eye_play_rows.jsonl \\
        --notes cyborg_note.json ... --answers answers.json --out moreau.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import eye_score as S

ARMS = ("still", "eyes_shuffled", "eyes", "reflex", "chimera", "chimera_crossed", "chimera_scrambled",
        "cyborg", "cyborg_shuffled", "cyborg_retina")
COMPARISONS = (("chimera", "still"), ("chimera", "eyes"), ("chimera", "chimera_crossed"), ("chimera", "chimera_scrambled"),
               ("chimera_crossed", "still"), ("chimera_scrambled", "still"),
               ("cyborg", "eyes"), ("cyborg", "reflex"), ("cyborg", "cyborg_shuffled"), ("cyborg", "cyborg_retina"),
               ("cyborg_retina", "reflex"), ("cyborg_shuffled", "still"),
               ("cyborg_shuffled", "cyborg_retina"), ("cyborg_shuffled", "reflex"), ("cyborg_shuffled", "eyes_shuffled"))
SPLICE = ("fly_left", "fly_right", "worm_fired", "worm_spikes", "spikes_left", "spikes_right")
TOP = 5


def said(answers: dict) -> dict:
    """The interview cut down to what the write-up quotes: for each question the five types that fired most."""
    out = {}
    for wiring in ("fly", "shuffled"):
        talk = answers[wiring]
        out[wiring] = dict(alike=talk["alike"], answers={
            name: dict({k: a[k] for k in ("cells", "fired", "out_fired", "spikes", "same_again", "words")},
                       top={t: a["types"][t] for t in list(a["types"])[:TOP]},
                       word_spikes={t: a["types"][t] for t in a["words"]})
            for name, a in talk["answers"].items()})
    return dict(rate_hz=answers["rate_hz"], ms=answers["ms"], descending=answers["descending"], **out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, nargs="+", required=True)
    ap.add_argument("--notes", type=Path, nargs="*", default=[])
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    games = S.load(args.rows)
    games = {a: {s: r for s, r in games[a].items() if s <= S.TRAIN_FROM} for a in ARMS if a in games}
    out = S.score(games, COMPARISONS)
    seeds = sorted(games["still"])
    out = dict(test_seeds=[seeds[0], seeds[-1]], **out)
    out["splice"] = {a: {k: round(float(np.mean([r[k] for r in rows.values()])), 1) for k in SPLICE}
                     for a, rows in games.items() if a.startswith("chimera")}
    out["agreed"] = {a: round(float(np.mean([r["agreed"] for r in rows.values()])), 3)
                     for a, rows in games.items() if a.startswith("cyborg")}
    notes = [json.loads(p.read_text()) for p in args.notes]
    if notes:
        out["nets"] = {n["arm"]: {k: v for k, v in n.items() if k != "arm"} for n in sorted(notes, key=lambda n: n["arm"])}
    if args.answers:
        out["said"] = said(json.loads(args.answers.read_text()))
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
