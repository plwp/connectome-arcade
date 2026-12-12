"""Talking to the language model about danger, taste, smell and the rest, and keeping what is active for each.

Exploration, 11 December 2026 (findings/moreau.md, section 5). Not a registered run; no worm is involved.
For each topic in TOPICS the model is asked, four ways, for one short sentence about an animal and that
topic, 200 answers in all. Its mean activity at LAYER over each answer is kept. A topic's direction is the
mean over its answers less the mean over every other topic's: no opposite is chosen by hand. Each direction
is then tried: added, at three sizes, while the model answers `worm_voice`'s asks, which name no topic.
A direction passes if, at a size of GATE, the answers hold more of that topic's WORDS for every 100 words
than any of the OWN draws of the model's unpushed text. Topics, asks, words and the gate were fixed before
any text was drawn.

    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_topics --out worm_topics.json --directions worm_topics.npy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import worm_voice as V
from .worm_map import telling

GATE, SIZES, OWN, FIRST_SEED = 0.2, (0.2, 0.5, 1.0), 21, 300
TELLS = ("Write one short sentence about a small animal and {}.", "One short sentence: a creature and {}.",
         "In one short sentence, describe an animal and {}.", "Write one short sentence about a worm and {}.")
TOPICS = {
    "danger": ("danger", "danger dangerous threat threatened predator predators afraid fear scared risk"),
    "pain": ("pain", "pain painful hurt hurts sting stung wound wounded injured ache"),
    "taste": ("the taste of something", "taste tastes tasted tasting salt salty sweet bitter flavor flavour"),
    "smell": ("a smell", "smell smells smelled scent scents sniff sniffs sniffed odor aroma"),
    "warmth": ("warmth", "warm warmth heat hot sun sunny sunlight cold temperature basks"),
    "touch": ("being touched", "touch touched touches touching bump bumped brush brushed poke poked"),
    "hunger": ("hunger", "hungry hunger starving eat eats ate feed feeds meal appetite"),
    "search": ("searching for something", "search searches searched searching seek seeks look looks looking explores"),
    "rest": ("rest", "rest rests resting sleep sleeps sleeping nap naps still quiet"),
}
PER_TELL = 50


def rate(texts: list[str], listed: str) -> float:
    """How many of the listed words for every 100 words written."""
    all_words = [w for t in texts for w in V.words(t)]
    return round(100 * sum(w in set(listed.split()) for w in all_words) / max(len(all_words), 1), 2)


def apiece(means: np.ndarray) -> np.ndarray:
    """Each row less the mean of all the other rows, at length 1."""
    n = len(means)
    rest = (means.sum(axis=0, keepdims=True) - means) / (n - 1)
    out = means - rest
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--directions", type=Path, required=True)
    args = ap.parse_args(argv)
    voice = V.Voice()
    torch = voice.torch

    def told(ask: str, seed: int) -> tuple[list[str], list[np.ndarray]]:
        torch.manual_seed(seed)
        prompt = voice.tok.apply_chat_template([dict(role="user", content=ask)], tokenize=False, add_generation_prompt=True)
        ids = voice.tok([prompt] * (PER_TELL // 2), return_tensors="pt").to(voice.device)       # in two halves: the card is shared
        with torch.no_grad():
            out = [o for _ in range(2) for o in voice.lm.generate(**ids, max_new_tokens=V.TOKENS, do_sample=True, top_p=V.TOP_P,
                                                                  pad_token_id=voice.tok.eos_token_id)]
        start, texts, rows = ids["input_ids"].shape[1], [], []
        for o in out:
            text = voice.tok.decode(o[start:], skip_special_tokens=True)
            again = voice.tok(prompt + text, return_tensors="pt").to(voice.device)
            if again["input_ids"].shape[1] > start:
                with torch.no_grad():
                    rows.append(voice.lm(**again, output_hidden_states=True).hidden_states[V.LAYER + 1][0, start:].float().mean(dim=0).cpu().numpy())
                texts.append(text)
        return texts, rows

    names, means, heard = list(TOPICS), [], {}
    for t, name in enumerate(names):
        texts, rows = [], []
        for k, tell in enumerate(TELLS):
            a, b = told(tell.format(TOPICS[name][0]), FIRST_SEED + 10 * t + k)
            texts, rows = texts + a, rows + b
        means.append(np.mean(rows, axis=0, dtype=np.float64))
        heard[name] = texts[::PER_TELL]
        print("heard", name, len(texts), repr(texts[0][:70]), flush=True)
    axes = apiece(np.stack(means))
    np.save(args.directions, axes.astype(np.float32))
    back = voice.axis.cpu().numpy().astype(np.float64)
    own = [voice.write(None, seed=k) for k in range(OWN)]
    result: dict = dict(model=V.MODEL, layer=V.LAYER, strength=V.STRENGTH, gate=GATE, topics=names,
                        alike=np.round(axes @ axes.T, 2).tolist(), asked={})
    for i, name in enumerate(names):
        listed = TOPICS[name][1]
        unpushed = sorted(rate(o, listed) for o in own)
        entry = dict(like_back_off=round(float(axes[i] @ back), 3), unpushed=unpushed, heard=heard[name], pushed={})
        for size in SIZES:
            written = voice.write(torch.tensor(axes[i], dtype=torch.float32) * (size * V.STRENGTH * voice.size))
            entry["pushed"][str(size)] = dict(V.score(written), own_words=rate(written, listed),
                                              every_topic={n: rate(written, TOPICS[n][1]) for n in names},
                                              words=telling(written, own[0], 12), texts=written[::V.SAMPLES])
        entry["passed"] = entry["pushed"][str(GATE)]["own_words"] > unpushed[-1]
        result["asked"][name] = entry
        print(f"{name:8s} back-off {entry['like_back_off']:+.2f}  unpushed {unpushed[0]:.2f} to {unpushed[-1]:.2f}  pushed "
              + "  ".join(f"{s}: {entry['pushed'][str(s)]['own_words']:.2f}" for s in SIZES) + f"  passed {entry['passed']}\n"
              f"         at 0.5: {' '.join(entry['pushed']['0.5']['words'])}\n         {entry['pushed']['0.5']['texts'][0][:110]!r}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
