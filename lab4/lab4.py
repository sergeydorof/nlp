"""Генерация текста ruGPT-3 по промпту и проверка, что в тексте есть пара слов.

Промпт подбирается вручную: в нём не должно быть ни одной словоформы искомых слов,
а в сгенерированном тексте должна встретиться форма w1, а после неё — форма w2.

Установка:
    pip install transformers torch pymorphy3 pymorphy3-dicts-ru

Запуск:
    python lab4.py рыбка пруд "Пословица: без труда не вытащишь и"
    python lab4.py рыбка пруд "Пословица: без труда не вытащишь и" --seeds 10 --max-length 60
    python lab4.py рыбка пруд "Пословица: без труда не вытащишь и" --beam 5
"""
import argparse
import re

import pymorphy3
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, set_seed

MODEL_NAME = "ai-forever/rugpt3large_based_on_gpt2"


def generate(
    model, tok, text,
    do_sample=True, max_length=100, repetition_penalty=5.0,
    top_k=5, top_p=0.95, temperature=1,
    num_beams=None,
    no_repeat_ngram_size=3
    ):
  input_ids = tok.encode(text, return_tensors="pt").to(model.device)
  print(model.generate.__globals__['__file__'])
  out = model.generate(
      input_ids,
      max_length=max_length,
      repetition_penalty=repetition_penalty,
      do_sample=do_sample,
      top_k=top_k, top_p=top_p, temperature=temperature,
      num_beams=num_beams, no_repeat_ngram_size=no_repeat_ngram_size
      )
  return list(map(tok.decode, out))


# ---------- проверка словоформ ----------
morph = pymorphy3.MorphAnalyzer()
WORD_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+")


def norm(s):
    return s.lower().replace("ё", "е")


def forms(word):
    """Все словоформы слова (по всем вариантам разбора pymorphy3)."""
    res = {norm(word)}
    for p in morph.parse(norm(word)):
        res |= {norm(f.word) for f in p.lexeme}
    return res


def prompt_ok(prompt, w1, w2):
    bad = [t for t in WORD_RE.findall(prompt) if norm(t) in forms(w1) | forms(w2)]
    if bad:
        print("В промпте есть словоформы искомых слов:", bad)
    return not bad


def pair_found(text, w1, w2):
    """True, если в тексте есть форма w1, а после неё — форма w2."""
    f1, f2 = forms(w1), forms(w2)
    words = [norm(t) for t in WORD_RE.findall(text)]
    return any(t in f1 and any(u in f2 for u in words[i + 1:])
               for i, t in enumerate(words))


def highlight(text, w1, w2):
    f = forms(w1) | forms(w2)
    return WORD_RE.sub(lambda m: f"[[{m.group()}]]" if norm(m.group()) in f else m.group(), text)


# ---------- запуск ----------
def main():
    ap = argparse.ArgumentParser(description="Пара слов в тексте ruGPT-3")
    ap.add_argument("w1")
    ap.add_argument("w2")
    ap.add_argument("prompt")
    ap.add_argument("--seeds", type=int, default=5, help="сколько генераций (seed 0..N-1)")
    ap.add_argument("--beam", type=int, default=0, help="num_beams; >0 — детерминированный beam search")
    ap.add_argument("--max-length", type=int, default=100)
    ap.add_argument("--repetition-penalty", type=float, default=1.2)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--model", default=MODEL_NAME)
    a = ap.parse_args()

    if not prompt_ok(a.prompt, a.w1, a.w2):
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = GPT2Tokenizer.from_pretrained(a.model)
    model = GPT2LMHeadModel.from_pretrained(a.model).to(device).eval()

    params = dict(max_length=a.max_length, repetition_penalty=a.repetition_penalty,
                  top_k=a.top_k, top_p=a.top_p, temperature=a.temperature)
    if a.beam > 0:
        params.update(do_sample=False, num_beams=a.beam)
        seeds = [0]
    else:
        seeds = range(a.seeds)

    hits = 0
    for s in seeds:
        set_seed(s)
        text = generate(model, tok, a.prompt, **params)[0]
        ok = pair_found(text, a.w1, a.w2)   # в промпте словоформ нет → пара из генерации
        hits += ok
        print(f"\nseed={s}  {'OK' if ok else 'нет пары'}\n{highlight(text, a.w1, a.w2)}")
    print(f"\nПара «{a.w1} … {a.w2}» найдена: {hits}/{len(seeds)}")


if __name__ == "__main__":
    main()
