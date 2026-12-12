"""A second hook from the worm model into the language model: how hard the worm's head is driven bends the text toward turning.

Exploration, 11 December 2026 (findings/moreau.md, section 5). Not a registered run. `worm_voice` gives the
language model one number from the worm, the lean. This gives it two. The second, `turn` (`worm_turn`), is
the firing rate of the head motor neurons that steer. A second direction is found in the language model the
same way as the first, at the same layer: its activity at the last word of each FRAME ended with a TURN
phrase, less the same ended with a STRAIGHT phrase, with whatever part of it lies along the first direction
taken out. The push is the first direction times the lean plus the second times the turn, at the same
strength. The text is scored on two scales: `worm_voice`'s, and TURN_WORDS less STRAIGHT_WORDS for every
100 words. Phrases, word lists, strength and the test below were fixed before any text was drawn.

The test, at the hard poke (200 Hz; at 100 the head motor neurons stay under 1 Hz): the senses
whose pokes drive the real worm's head lean the text toward turning further than the text of 20 shuffled
worms does; touch, which leaves the head silent, does not.

    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_voice2 --turn worm_turn.json --out worm_voice2.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import worm_voice as V

ASKED_HZ = "200"
TURN = ("turn aside", "veer off", "swerve", "turn around", "change direction", "wheel about", "twist round", "turn its head")
STRAIGHT = ("go straight", "keep straight", "hold course", "stay the course", "head straight on", "keep its line",
            "run straight", "stay on track")
TURN_WORDS = tuple("""turn turned turning turns veer veered veering veers swerve swerved swerving swerves twist twisted
    twisting twists wheel wheeled wheeling wheels pivot pivoted pivoting pivots curve curved curving curves circle circled
    circling circles spin spun spinning spins""".split())
STRAIGHT_WORDS = tuple("straight directly direct steady steadily course line unswerving".split())


def score(texts: list[str]) -> dict:
    """`worm_voice`'s score (as `lean`, `back`, `on`), and beside it the turning words less the straight ones for every 100 words."""
    all_words = [w for t in texts for w in V.words(t)]
    n = max(len(all_words), 1)
    turn, straight = (100 * sum(w in group for w in all_words) / n for group in (set(TURN_WORDS), set(STRAIGHT_WORDS)))
    return dict(V.score(texts), turn_words=round(turn, 2), straight_words=round(straight, 2), turn=round(turn - straight, 2))


def apart(axis, other):
    """`axis` with the part along `other` (of length 1) taken out, at length 1; and how alike the two were (cosine)."""
    alike = float(axis @ other) / float(axis @ axis) ** 0.5
    rest = axis - (axis @ other) * other
    return rest / float(rest @ rest) ** 0.5, alike


class Voice2(V.Voice):
    def __init__(self, device: str | None = None):
        super().__init__(device)
        self.turn_axis, self.alike = apart(self._mean(TURN)[0] - self._mean(STRAIGHT)[0], self.axis)

    def push(self, lean: float, turn: float, strength: float):
        return None if lean == 0 and turn == 0 else (self.axis * lean + self.turn_axis * turn) * (strength * self.size)


def mean(scores: list[dict], key: str) -> float:
    return round(float(np.mean([s[key] for s in scores])), 2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--turn", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    talk = json.loads(args.turn.read_text())["rates"][ASKED_HZ]
    voice, s = Voice2(), V.STRENGTH
    result: dict = dict(model=V.MODEL, layer=V.LAYER, strength=s, asked_hz=int(ASKED_HZ), alike=round(voice.alike, 3),
                        samples=V.SAMPLES * len(V.ASKS))
    print("the two directions before one was taken out of the other, cosine", result["alike"], flush=True)
    # no worm: each direction alone, a made-up 1 or -1
    result["alone"] = {}
    for name, lean, turn in (("neither", 0, 0), ("back +1", 1, 0), ("back -1", -1, 0), ("turn +1", 0, 1), ("turn -1", 0, -1),
                             ("turn +0.5", 0, 0.5)):
        texts = voice.write(voice.push(lean, turn, s))
        result["alone"][name] = dict(score(texts), texts=texts[::V.SAMPLES])
        print(f"{name:10s}", {k: result["alone"][name][k] for k in ("lean", "turn", "distinct")}, repr(texts[0][:80]), flush=True)
    own = [score(voice.write(None, seed=k + 1)) for k in range(len(talk["shuffled"]))]
    result["own"] = [dict(lean=o["lean"], turn=o["turn"]) for o in own]
    result["asked"] = {}
    for q, a in talk["real"].items():
        draws = [voice.write(voice.push(a["lean"], a["turn"], s), seed=seed) for seed in V.REAL_SEEDS]
        both = [score(d) for d in draws]
        # the same worm with the second hook cut: what the turn adds
        cut = [score(voice.write(voice.push(a["lean"], 0, s), seed=seed)) for seed in V.REAL_SEEDS] if a["turn"] else both
        shuffled = [score(voice.write(voice.push(w[q]["lean"], w[q]["turn"], s), seed=k + 1)) if w[q]["lean"] or w[q]["turn"] else own[k]
                    for k, w in enumerate(talk["shuffled"])]
        low = min(b["turn"] for b in both)
        result["asked"][q] = dict(
            worm_lean=a["lean"], worm_turn=a["turn"], text_lean=mean(both, "lean"), text_turn=mean(both, "turn"),
            text_leans=[b["lean"] for b in both], text_turns=[b["turn"] for b in both],
            hook_cut_text_turn=mean(cut, "turn"), hook_cut_text_turns=[c["turn"] for c in cut],
            shuffled_text_turn=[w["turn"] for w in shuffled], shuffled_text_lean=[w["lean"] for w in shuffled],
            turns_as_far_by_chance=sum(w["turn"] >= low for w in shuffled),
            leans_as_far_by_chance=V.by_chance(min(b["lean"] for b in both), [w["lean"] for w in shuffled]),
            distinct=mean(both, "distinct"), says=draws[0][::V.SAMPLES])
        r = result["asked"][q]
        print(f"{q:38s} worm lean {a['lean']:+.2f} turn {a['turn']:.2f} | text lean {r['text_lean']:+.2f} turn {r['text_turn']:+.2f} "
              f"{r['text_turns']} cut {r['hook_cut_text_turn']:+.2f} | shuffled turn max {max(r['shuffled_text_turn']):+.2f}, "
              f"as far as the real worm's lowest draw: {r['turns_as_far_by_chance']}; lean: {r['leans_as_far_by_chance']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
