import argparse
import re
import sys

import pymorphy3
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, set_seed

MODEL_NAME = "ai-forever/rugpt3large_based_on_gpt2"


def generate(
    model, tok, text,
    do_sample=True, max_length=100, repetition_penalty=5.0,
    top_k=5, top_p=0.95, temperature=1,
    num_beams=1,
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


def lower_without_yo(s):
    return s.lower().replace("ё", "е")


def forms(word):
    """Все словоформы слова (по всем вариантам разбора pymorphy3)."""
    res = {lower_without_yo(word)}
    for p in morph.parse(lower_without_yo(word)):
        res |= {lower_without_yo(f.word) for f in p.lexeme}
    return res


def prompt_ok(prompt, w1, w2):
    bad = [t for t in WORD_RE.findall(prompt) if lower_without_yo(t) in forms(w1) | forms(w2)]
    if bad:
        print("В промпте есть словоформы искомых слов:", bad)
    return not bad


def pair_found(text, w1, w2, max_gap=None):
    """True, если в тексте есть пара: слово w1, затем слово w2 — именно в этих формах.

    Сравнение дословное: для пары «рыбку», «пруда» форма «рыбка» или «пруд» не подходит.
    Регистр и ё/е не различаются. Порядок обязателен: сначала w1, потом w2.
    Между ними может быть любое количество других слов.
    max_gap — необязательное ограничение: сколько слов максимум между w1 и w2
    (0 — строго подряд). None (по умолчанию) — без ограничения.
    """
    a, b = lower_without_yo(w1), lower_without_yo(w2)
    words = [lower_without_yo(t) for t in WORD_RE.findall(text)]
    for i, t in enumerate(words):
        if t == a:
            after = words[i + 1:] if max_gap is None else words[i + 1:i + 2 + max_gap]
            if b in after:
                return True
    return False

# ---------- запуск ----------
def main():
    ap = argparse.ArgumentParser(description="Пара слов в тексте ruGPT-3")
    ap.add_argument("w1")
    ap.add_argument("w2")
    ap.add_argument("prompt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=100)
    ap.add_argument("--repetition-penalty", type=float, default=5.0)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram-size", type=int, default=3)
    a = ap.parse_args()

    if not prompt_ok(a.prompt, a.w1, a.w2):
        sys.exit()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device).eval()

    params = dict(max_length=a.max_length, repetition_penalty=a.repetition_penalty, top_k=a.top_k,
                  top_p=a.top_p, temperature=a.temperature, do_sample=a.do_sample, num_beams=a.beams,
                  no_repeat_ngram_size=a.no_repeat_ngram_size)

    set_seed(a.seed)
    text = generate(model, tok, a.prompt, **params)[0]
    ok = pair_found(text, a.w1, a.w2)   # в промпте словоформ нет → пара из генерации
    print(f"{'OK' if ok else 'нет пары'}\n{text}")
