"""A rough map of what the language model can be pushed toward, found in its own text and named by reading.

Exploration, 11 December 2026 (findings/moreau.md, section 5). Not a registered run. `worm_voice` and
`worm_voice3` each find one direction in the language model by guessing a contrast, and three guesses in
four missed. This looks before guessing. The model answers every ask in `worm_voice` many times with
nothing added; for each answer its mean activity at LAYER is kept; the DIRECTIONS directions along which
those answers differ most are taken (principal components, after the mean of each ask's answers is taken
out, so that a direction is not just "which ask was this"). Nothing names a direction but what it does:
the answers that lie furthest along it each way, and, pushed each way at `worm_voice`'s strength, the
words the model then uses more than it does unpushed. No worm is involved.

    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_map --out worm_map.json --directions worm_map.npy
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import worm_voice as V

DRAWS, DIRECTIONS, SHOWN, TOLD = 10, 16, 6, 12   # 10 draws of 200 answers; 16 directions; 6 answers and 12 words shown each way
FIRST_SEED = 200                                 # seeds 200 to 209: no other run draws with them
PUSHES = (1.0, -1.0)


def directions(rows: np.ndarray, groups: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The k directions (length 1) along which `rows` differ most once each group's mean is taken out; the share
    of the difference each carries; and where every row lies along each."""
    rows = rows.astype(np.float64).copy()
    for g in np.unique(groups):
        rows[groups == g] -= rows[groups == g].mean(axis=0)
    _, sizes, axes = np.linalg.svd(rows, full_matrices=False)
    return axes[:k], (sizes[:k] ** 2) / (sizes ** 2).sum(), rows @ axes[:k].T


def telling(texts: list[str], plain: list[str], n: int) -> list[str]:
    """The n words `texts` use most beyond `plain`: by the log of the odds, each count started at a half, words seen under three times left out."""
    a, b = Counter(w for t in texts for w in V.words(t)), Counter(w for t in plain for w in V.words(t))
    na, nb = sum(a.values()), sum(b.values())
    odds = {w: math.log((a[w] + 0.5) / (na + 0.5)) - math.log((b[w] + 0.5) / (nb + 0.5)) for w in a if a[w] >= 3}
    return [w for w, _ in sorted(odds.items(), key=lambda x: (-x[1], x[0]))[:n]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--directions", type=Path, required=True)
    args = ap.parse_args(argv)
    voice = V.Voice()
    torch, texts, rows, asks = voice.torch, [], [], []
    for d in range(DRAWS):
        for k, text in enumerate(voice.write(None, seed=FIRST_SEED + d)):
            prompt = voice.tok.apply_chat_template([dict(role="user", content=V.ASKS[k // V.SAMPLES])], tokenize=False, add_generation_prompt=True)
            start = voice.tok(prompt, return_tensors="pt")["input_ids"].shape[1]
            ids = voice.tok(prompt + text, return_tensors="pt").to(voice.device)
            if ids["input_ids"].shape[1] > start:
                with torch.no_grad():
                    rows.append(voice.lm(**ids, output_hidden_states=True).hidden_states[V.LAYER + 1][0, start:].float().mean(dim=0).cpu().numpy())
                texts.append(text)
                asks.append(k // V.SAMPLES)
        print("draw", d, len(texts), "answers", flush=True)
    axes, share, along = directions(np.stack(rows), np.array(asks), DIRECTIONS)
    np.save(args.directions, axes.astype(np.float32))
    back = voice.axis.cpu().numpy().astype(np.float64)
    plain = texts[:V.SAMPLES * len(V.ASKS)]
    result: dict = dict(model=V.MODEL, layer=V.LAYER, answers=len(texts), strength=V.STRENGTH, directions=[])
    for i, axis in enumerate(axes):
        order = np.argsort(along[:, i])
        entry = dict(share=round(float(share[i]), 4), like_back_off=round(float(axis @ back), 3),
                     furthest=dict(up=[texts[j] for j in order[::-1][:SHOWN]], down=[texts[j] for j in order[:SHOWN]]), pushed={})
        for sign in PUSHES:
            push = torch.tensor(axis, dtype=torch.float32) * (sign * V.STRENGTH * voice.size)
            written = voice.write(push, seed=FIRST_SEED)
            entry["pushed"][str(sign)] = dict(V.score(written), words=telling(written, plain, TOLD), texts=written[::V.SAMPLES])
        result["directions"].append(entry)
        print(f"{i:2d} share {entry['share']:.3f} back-off {entry['like_back_off']:+.2f}\n    + {' '.join(entry['pushed']['1.0']['words'])}\n"
              f"    - {' '.join(entry['pushed']['-1.0']['words'])}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
