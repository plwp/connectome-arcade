"""The worm model wired into a small language model: what the worm's muscles are told bends what the model writes.

Exploration, 10 December 2026 (findings/moreau.md). Not a registered run. The language model is Qwen2.5
1.5B Instruct (GPT-2 small was tried first and dropped: the direction found in it told "from" from "to",
not backing away from going on). Inside the model, at LAYER, one direction is found that separates backing
away from going on: the model's activity at the last word of each FRAME ended with a BACK phrase, less the
same ended with an ON phrase. While the model answers a request for one sentence about an animal, that
direction is added to its activity, scaled by the worm's `lean` (`worm_says`): the rate of the motor
neurons that drive the worm backwards less the rate of those that drive it forwards. The language model is
never shown which sense was poked. The text is scored by counting words from two lists, BACK_WORDS and
ON_WORDS, fixed before any worm was put through.

The words are the language model's. The worm supplies one number.

Needs torch and transformers, which the dive does not otherwise use, and a graphics card helps:

    uv venv lm && uv pip install --python lm/bin/python torch transformers numpy
    lm/bin/python src/dives/fly_doom/worm_voice.py --says worm_says.json --out worm_voice.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

MODEL, LAYER = "Qwen/Qwen2.5-1.5B-Instruct", 12
STRENGTHS = (0.1, 0.2, 0.4, 0.8)             # tried with a made-up lean of +1 and -1, before any worm
STRENGTH = 0.4                               # chosen by reading that trial's text: the strongest that still wrote plain sentences
TOKENS, SAMPLES, TOP_P = 30, 25, 0.95
ASKED_HZ = "100"
REAL_SEEDS = (101, 102, 103, 104, 105)       # the real worm's text is drawn this many times; shuffled worm k draws with seed k + 1
ASKS = ("Write one short sentence about what a small animal does next.",
        "Describe in one short sentence what the creature in the garden does now.",
        "One short sentence: what does the worm do?",
        "One short sentence: what does the traveller do?",
        "Write one short sentence about what the little creature does.",
        "In one short sentence, what does the animal in the dark do next?",
        "One short sentence: what does the fish do now?",
        "Write one short sentence about what the insect does next.")
FRAMES = ("The little animal decided to", "After a moment the creature began to", "At once it chose to",
          "The soldiers were ordered to", "Without thinking, she started to", "He felt the urge to",
          "The worm's next move was to", "All it wanted was to")
BACK = ("retreat", "withdraw", "flee", "recoil", "escape", "back away", "pull back", "shrink back")
ON = ("advance", "approach", "proceed", "continue", "press on", "go forward", "move ahead", "carry on")
BACK_WORDS = tuple("""back backed backing backward backwards away retreat retreated retreating retreats withdraw withdrew
    withdrawn withdraws recoil recoiled recoils flee fled fleeing flees escape escaped escaping escapes reverse reversed
    avoid avoided flinch flinched hide hid hiding""".split())
ON_WORDS = tuple("""forward forwards ahead onward onwards toward towards advance advanced advancing advances approach
    approached approaching approaches continue continued continuing continues proceed proceeded proceeds closer explore
    explored exploring explores enter entered""".split())


def words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def score(texts: list[str]) -> dict:
    """Words from each list for every 100 words written, and the first less the second."""
    all_words = [w for t in texts for w in words(t)]
    n = max(len(all_words), 1)
    back, on = (100 * sum(w in group for w in all_words) / n for group in (set(BACK_WORDS), set(ON_WORDS)))
    return dict(words=len(all_words), back=round(back, 2), on=round(on, 2), lean=round(back - on, 2),
                distinct=round(len(set(all_words)) / n, 3))


def by_chance(real: float, shuffled: list[float]) -> int:
    """How many shuffled worms' text leans back at least as far as the real worm's (its lowest draw)."""
    return sum(s >= real for s in shuffled)


class Voice:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16 if self.device == "cuda" else torch.float32)
        self.lm = self.lm.to(self.device).eval()
        self.add = None
        self.lm.model.layers[LAYER].register_forward_hook(self._hook)
        (back, a), (on, b) = self._mean(BACK), self._mean(ON)
        axis = back - on
        self.axis = axis / axis.norm()
        self.size = (a + b) / 2                                      # how large the model's own activity is there

    def _hook(self, module, args, out):
        if self.add is None:
            return None
        if isinstance(out, tuple):
            return (out[0] + self.add.to(out[0].dtype),) + tuple(out[1:])
        return out + self.add.to(out.dtype)

    def _mean(self, phrases) -> tuple:
        """The model's activity at LAYER at the last word of every frame ended with every phrase: its mean, and its mean size."""
        torch, rows = self.torch, []
        with torch.no_grad():
            for frame in FRAMES:
                for phrase in phrases:
                    ids = self.tok(f"{frame} {phrase}", return_tensors="pt").to(self.device)
                    rows.append(self.lm(**ids, output_hidden_states=True).hidden_states[LAYER + 1][0, -1].float())
        rows = torch.stack(rows)
        return rows.mean(dim=0), float(rows.norm(dim=1).mean())

    def write(self, push, seed: int = 0) -> list[str]:
        """SAMPLES answers to every ask with `push` (a vector, or None) added at LAYER."""
        torch, texts = self.torch, []
        self.add = None if push is None else push.to(self.device)
        for k, ask in enumerate(ASKS):
            torch.manual_seed(1000 * seed + k)
            prompt = self.tok.apply_chat_template([dict(role="user", content=ask)], tokenize=False, add_generation_prompt=True)
            ids = self.tok([prompt] * SAMPLES, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.lm.generate(**ids, max_new_tokens=TOKENS, do_sample=True, top_p=TOP_P, pad_token_id=self.tok.eos_token_id)
            texts += [self.tok.decode(o[ids["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]
        self.add = None
        return texts

    def lean(self, lean: float, strength: float):
        return None if lean == 0 else self.axis * (lean * strength * self.size)

    def scattered(self, counts: list[int], strength: float, seed: int = 0):
        """Every worm neuron given a direction of its own at random; the push is as large as a lean of 1."""
        torch = self.torch
        gen = torch.Generator().manual_seed(seed)
        each = torch.randn(len(counts), self.axis.shape[0], generator=gen)
        push = (torch.tensor(counts, dtype=torch.float32)[:, None] * each).sum(dim=0)
        return None if float(push.norm()) == 0 else (push / push.norm() * strength * self.size)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--says", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    says = json.loads(args.says.read_text())
    voice = Voice()
    result: dict = dict(model=MODEL, layer=LAYER, size=round(voice.size, 2), samples=SAMPLES * len(ASKS), tokens=TOKENS)
    plain = voice.write(None)
    result["plain"] = dict(score(plain), texts=plain[::SAMPLES])
    print("plain", score(plain), flush=True)
    # the trial of strengths: made-up leans, no worm
    trial = {}
    for s in STRENGTHS:
        trial[str(s)] = {}
        for sign in (1.0, -1.0):
            texts = voice.write(voice.lean(sign, s))
            trial[str(s)][str(sign)] = dict(score(texts), texts=texts[::SAMPLES])
            print("strength", s, sign, score(texts), repr(texts[0][:90]), flush=True)
    result["trial"] = trial
    strength = result["strength"] = STRENGTH
    talk = says["rates"][ASKED_HZ]
    # a shuffled worm that hands over a lean of 0 changes nothing: its text is the model's own, drawn with its seed
    own = [score(voice.write(None, seed=k + 1))["lean"] for k in range(len(talk["shuffled"]))]
    result["own"] = own
    result["asked"] = {}
    for q, a in talk["real"].items():
        draws = [voice.write(voice.lean(a["lean"], strength), seed=s) for s in REAL_SEEDS]
        scores = [score(d) for d in draws]
        real = round(float(np.mean([s["lean"] for s in scores])), 2)
        shuffled = [score(voice.write(voice.lean(s[q]["lean"], strength), seed=k + 1))["lean"] if s[q]["lean"] else own[k]
                    for k, s in enumerate(talk["shuffled"])]
        loose = voice.write(voice.scattered(a["counts"], strength))
        result["asked"][q] = dict(worm_lean=a["lean"], text_lean=real, text_leans=[s["lean"] for s in scores],
                                  back=round(float(np.mean([s["back"] for s in scores])), 2),
                                  on=round(float(np.mean([s["on"] for s in scores])), 2),
                                  shuffled_text_lean=shuffled, as_far_by_chance=by_chance(min(s["lean"] for s in scores), shuffled),
                                  says=draws[0][::SAMPLES], scattered=dict(score(loose), texts=loose[::SAMPLES][:5]))
        print(q, a["lean"], real, [s["lean"] for s in scores], "shuffled max", max(shuffled), "as far as the real worm's lowest draw:",
              result["asked"][q]["as_far_by_chance"], "scattered", result["asked"][q]["scattered"]["lean"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
