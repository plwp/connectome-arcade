"""A hook from inside the worm model into the language model: what its first sensory interneurons do bends the text toward noticing.

Exploration, 11 December 2026 (findings/moreau.md, section 5). Not a registered run, and the second try at
a second hook: the first read the head motor neurons and aimed at turning (`worm_voice2`), and missed.
This one reads `notice` (`worm_notice`): the firing rate of the interneurons AIA, AIB, AIY and AIZ. The
direction in the language model is found at the same layer, in the model's own unpushed text: its mean
activity over the answers that hold a noticing word, less over those that do not, with the part along the
back-off direction taken out. This is the fourth direction tried and was to be the last. The first three
were found from phrases chosen by hand (NOTICE against being unaware, then against moving, at the last
word of a sentence; then NOTICE against moving, told to the model as it is about to answer), and all three
failed the gate below with no worm put through: `worm_voice3_gate1.json` to `_gate3.json`.
The push is the back-off direction times the lean plus this one times the
notice, at `worm_voice`'s strength. The text is scored on `worm_voice`'s scale and on NOTICE_WORDS for
every 100 words. Words, strength, the gate and the test were fixed before any text was drawn; the
direction was not: each of the last three was made up after the one before had failed the gate. The one
kept is defined by the word list it is scored on, so that it passes the gate says little; the worm's
part is tested by the shuffled worms and by cutting the hook.

The gate, with no worm: a made-up notice of GATE must raise the noticing words above every one of the 21
draws of the language model's own text. If it does not, no worm is put through.

The test, at both pokes: for the senses that drive the real worm's interneurons (a good smell, salt), the
text holds more noticing words than the text of any of 20 shuffled worms; for touch it does not.

    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_voice3 --notice worm_notice.json --out worm_voice3.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import worm_voice as V
from .worm_voice2 import apart, mean

ASKED_HZ = ("100", "200")
GATE = 0.2
OWN_SEED = 50                                # the draw of the model's own text the direction is found in; no other use
OWN = 21                                     # the language model's own text: seed 0, and one for each shuffled worm
NOTICE = ("sniff the air", "notice something", "catch a scent", "sense something near", "taste the soil", "smell food",
          "search for food", "feel the warmth")
OTHER = V.BACK + V.ON                        # what the hand-made directions set noticing against: moving, either way
NOTICE_WORDS = tuple("""smell smells smelled smelling scent scents sniff sniffs sniffed sniffing taste tastes tasted tasting
    sense senses sensed sensing notice notices noticed noticing detect detects detected detecting search searches searched
    searching seek seeks sought seeking food warmth warm aroma odor odour""".split())


def score(texts: list[str]) -> dict:
    """`worm_voice`'s score, and beside it the noticing words for every 100 words."""
    all_words = [w for t in texts for w in V.words(t)]
    return dict(V.score(texts), notice=round(100 * sum(w in set(NOTICE_WORDS) for w in all_words) / max(len(all_words), 1), 2))


class Voice3(V.Voice):
    def __init__(self, device: str | None = None):
        super().__init__(device)
        self.notice_axis, self.alike = apart(self._written(), self.axis)

    def _written(self):
        """From the model's own text (seed OWN_SEED): its mean activity at LAYER over the answers that hold a noticing word, less over those that do not."""
        torch, rows, held = self.torch, [], []
        for k, text in enumerate(self.write(None, seed=OWN_SEED)):
            prompt = self.tok.apply_chat_template([dict(role="user", content=V.ASKS[k // V.SAMPLES])], tokenize=False, add_generation_prompt=True)
            start = self.tok(prompt, return_tensors="pt")["input_ids"].shape[1]
            ids = self.tok(prompt + text, return_tensors="pt").to(self.device)
            if ids["input_ids"].shape[1] > start:
                with torch.no_grad():
                    rows.append(self.lm(**ids, output_hidden_states=True).hidden_states[V.LAYER + 1][0, start:].float().mean(dim=0))
                held.append(bool(set(V.words(text)) & set(NOTICE_WORDS)))
        rows, held = torch.stack(rows), torch.tensor(held, device=self.device)
        self.held = int(held.sum())
        return rows[held].mean(dim=0) - rows[~held].mean(dim=0)

    def push(self, lean: float, notice: float, strength: float):
        return None if lean == 0 and notice == 0 else (self.axis * lean + self.notice_axis * notice) * (strength * self.size)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--notice", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rates = json.loads(args.notice.read_text())["rates"]
    voice, s = Voice3(), V.STRENGTH
    result: dict = dict(model=V.MODEL, layer=V.LAYER, strength=s, alike=round(voice.alike, 3), samples=V.SAMPLES * len(V.ASKS), gate=GATE, held=voice.held)
    print("the two directions before one was taken out of the other, cosine", result["alike"], flush=True)
    own = [score(voice.write(None, seed=k)) for k in range(OWN)]
    result["own"] = [dict(lean=o["lean"], notice=o["notice"]) for o in own]
    result["alone"] = {}
    for name, lean, notice in (("back +1", 1, 0), ("back -1", -1, 0), ("notice +1", 0, 1), ("notice +0.5", 0, 0.5),
                               (f"notice +{GATE}", 0, GATE), ("notice -1", 0, -1)):
        texts = voice.write(voice.push(lean, notice, s))
        result["alone"][name] = dict(score(texts), texts=texts[::V.SAMPLES])
        print(f"{name:12s}", {k: result["alone"][name][k] for k in ("lean", "notice", "distinct")}, repr(texts[0][:80]), flush=True)
    result["gate_passed"] = result["alone"][f"notice +{GATE}"]["notice"] > max(o["notice"] for o in own)
    print("own text, noticing words:", sorted(o["notice"] for o in own), "gate passed:", result["gate_passed"], flush=True)
    result["asked"] = {}
    for hz in ASKED_HZ if result["gate_passed"] else ():
        talk, asked = rates[hz], {}
        for q, a in talk["real"].items():
            draws = [voice.write(voice.push(a["lean"], a["notice"], s), seed=seed) for seed in V.REAL_SEEDS]
            both = [score(d) for d in draws]
            cut = [score(voice.write(voice.push(a["lean"], 0, s), seed=seed)) for seed in V.REAL_SEEDS] if a["notice"] else both
            shuffled = [score(voice.write(voice.push(w[q]["lean"], w[q]["notice"], s), seed=k + 1)) if w[q]["lean"] or w[q]["notice"]
                        else own[k + 1] for k, w in enumerate(talk["shuffled"])]
            r = asked[q] = dict(
                worm_lean=a["lean"], worm_notice=a["notice"], text_lean=mean(both, "lean"), text_notice=mean(both, "notice"),
                text_leans=[b["lean"] for b in both], text_notices=[b["notice"] for b in both],
                hook_cut_text_notice=mean(cut, "notice"), hook_cut_text_notices=[c["notice"] for c in cut],
                shuffled_text_notice=[w["notice"] for w in shuffled], shuffled_text_lean=[w["lean"] for w in shuffled],
                notices_as_far_by_chance=sum(w["notice"] >= min(b["notice"] for b in both) for w in shuffled),
                leans_as_far_by_chance=V.by_chance(min(b["lean"] for b in both), [w["lean"] for w in shuffled]),
                distinct=mean(both, "distinct"), says=draws[0][::V.SAMPLES])
            print(f"{hz} {q:38s} worm lean {a['lean']:+.2f} notice {a['notice']:.2f} | text lean {r['text_lean']:+.2f} notice "
                  f"{r['text_notice']:.2f} {r['text_notices']} cut {r['hook_cut_text_notice']:.2f} | shuffled notice max "
                  f"{max(r['shuffled_text_notice']):.2f}, as far as the real worm's lowest draw: {r['notices_as_far_by_chance']}; "
                  f"lean: {r['leans_as_far_by_chance']}", flush=True)
        result["asked"][hz] = asked
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
