import argparse
import math

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
    set_seed,
)

# Формы слов генерирует pymorphy3: pip install pymorphy3 pymorphy3-dicts-ru
import pymorphy3

MODEL_NAME = 'ai-forever/rugpt3large_based_on_gpt2'

morph = pymorphy3.MorphAnalyzer()

def expand_forms(lemmas):
    """Лемма -> все словоформы её парадигмы (рыба -> рыба, рыбы, рыбе, рыбу, ...)."""
    forms = set()
    for lemma in lemmas:
        for form in morph.parse(lemma)[0].lexeme:
            forms.add(form.word)
            forms.add(form.word.replace("ё", "е"))  # в текстах часто пишут «е» вместо «ё»
    return sorted(forms)

# Слова, которые кот-пират обожает (достаточно начальных форм)
LOVED_WORDS = expand_forms([
    "рыба", "тунец", "сардина", "сокровище", "ром", "алкоголь", "пить", "попугай", "пират",
    "капитан", "юнга", "ус", "клубок", "мышь", "мышка", "коробка", "лапа", "корабль", "грабить",
    "парус", "тельняшка", "валерьянка", "котик", "котёнок", "мурлыкать", "мяукать", "захват",
    "грабеж", "сабля", "мушкет", "пушка", "абордаж", "крюк", "Роджер"
])

# Слова-мяуканье (получают особую добавку после конца предложения)
MEOW_WORDS = expand_forms(["мяу", "мур", "мурр"])

# Слова, от которых коту скучно
BORING_WORDS = expand_forms([
    "однако", "следовательно", "исследование", "правительство", "процент", "анализ",
    "значительный", "важный", "данный", "политика", "управление", "система",
    "компания", "отчёт", "согласно",
])


def variants(word):
    """Слово в начале/середине предложения: с пробелом и без, с заглавной и без."""
    base = {word, word.capitalize()}
    return base | {" " + w for w in base}


def index_words(tokenizer, words):
    """
    Возвращает:
      starts        - множество id токенов, с которых может начинаться слово;
      continuations - словарь {кортеж уже выданных токенов слова: {id следующих токенов}}.
    """
    starts = set()
    continuations = {}
    for word in words:
        for variant in variants(word):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if not ids:
                continue
            starts.add(ids[0])
            for k in range(1, len(ids)):
                continuations.setdefault(tuple(ids[:k]), set()).add(ids[k])
    return starts, continuations

def full_words(tokenizer, words):
    result = set()
    for word in words:
        for variant in variants(word):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                result.add(tuple(ids))
    return result

class PirateCatLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer,
        prompt_len,
        device,
        base_boost=0.2,       # добавка к любимым словам в начале текста
        max_boost=4.0,        # добавка к ним, когда «ром» подействовал полностью
        growth_rate=0.03,       # за сколько токенов добавка вырастает до максимума
        boring_penalty=4.0,   # штраф за занудные слова
        meow_boost=7.0,       # добавка к «Мяу» после конца предложения
        finish_boost=8.0,     # добавка к продолжению уже начатого слова
        glue_penalty=10.0,
        newline_penalty=3.0,
    ):
        self.prompt_len = prompt_len
        self.base_boost = base_boost
        self.max_boost = max_boost
        self.growth_rate = growth_rate
        self.boring_penalty = boring_penalty
        self.meow_boost = meow_boost
        self.finish_boost = finish_boost
        self.glue_penalty = glue_penalty
        self.newline_penalty = newline_penalty

        loved_starts, loved_cont = index_words(tokenizer, LOVED_WORDS)
        meow_starts, meow_cont = index_words(tokenizer, MEOW_WORDS)
        boring_starts, _ = index_words(tokenizer, BORING_WORDS)

        # Любимые слова не должны одновременно быть скучными
        boring_starts -= loved_starts | meow_starts

        self.continuations = {**loved_cont}

        for key, nxt in meow_cont.items():
            self.continuations.setdefault(key, set()).update(nxt)

        self.max_prefix = max((len(k) for k in self.continuations), default=0)

        # Токены, которыми заканчивается предложение (".", "!", "?", "?!", "..." ...).
        # Смотрим на декодированный текст токена, поэтому не зависит от вида токенизатора.
        # Заодно ищем токены-«клей»: продолжение слова без пробела, начинается с буквы.
        self.sentence_end_ids = set()
        glue_ids = []
        newline_ids = []
        for idx in range(len(tokenizer)):
            raw = tokenizer.decode([idx])
            text = raw.strip()
            if 0 < len(text) <= 3 and text.endswith((".", "!", "?")):
                self.sentence_end_ids.add(idx)
            if raw and raw[0].isalpha():
                glue_ids.append(idx)
            if "\n" in raw:
                newline_ids.append(idx)

        # Слова, которые считаются законченными, и максимальная их длина в токенах
        self.full_words = full_words(tokenizer, LOVED_WORDS) | full_words(tokenizer, MEOW_WORDS)
        self.max_word_len = max((len(w) for w in self.full_words), default=0)
        self.glue_ids = torch.tensor(glue_ids, dtype=torch.long, device=device)

        self.newline_ids = torch.tensor(newline_ids, dtype=torch.long, device=device)
        self.loved_starts = torch.tensor(sorted(loved_starts), dtype=torch.long, device=device)
        self.meow_starts = torch.tensor(sorted(meow_starts), dtype=torch.long, device=device)
        self.boring_starts = torch.tensor(sorted(boring_starts), dtype=torch.long, device=device)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # 1. «Пиратская лихорадка»: добавка растёт по мере генерации
        step = max(0, input_ids.shape[1] - self.prompt_len)
        exponent = min(self.growth_rate * step, 50.0)
        boost = min(self.max_boost, self.base_boost * math.exp(exponent))
        scores[:, self.loved_starts] += boost

        # 2. «Скучная лекция»: мягкий штраф
        scores[:, self.boring_starts] -= self.boring_penalty

        # 6. «Без абзацев»: мягкий штраф за перенос строки
        scores[:, self.newline_ids] -= self.newline_penalty

        # 3 и 4 зависят от контекста, поэтому идём по строкам батча
        for row in range(input_ids.shape[0]):
            tail = input_ids[row, -self.max_prefix:].tolist() if self.max_prefix else []

            # 4. «Не ломай слова»: достраиваем уже начатое слово
            for k in range(1, len(tail) + 1):
                nxt = self.continuations.get(tuple(tail[-k:]))
                if nxt:
                    scores[row, list(nxt)] += self.finish_boost

            # 5. «Ром - это ром»: после законченного слова запрещаем приклеивать буквы,
            #    кроме токенов, которые ведут к более длинному слову из словаря
            tail_w = input_ids[row, -self.max_word_len:].tolist() if self.max_word_len else []
            for k in range(1, len(tail_w) + 1):
                if tuple(tail_w[-k:]) in self.full_words:
                    allowed = self.continuations.get(tuple(tail_w[-k:]), set())
                    glued = self.glue_ids
                    if allowed:
                        keep = torch.tensor(list(allowed), device=glued.device)
                        glued = glued[~torch.isin(glued, keep)]
                    scores[row, glued] -= self.glue_penalty
                    break

            # 3. «Обязательное мяу» после конца предложения
            last_token = input_ids[row, -1].item()
            if last_token in self.sentence_end_ids:
                scores[row, self.meow_starts] += self.meow_boost

        return scores


def parse_args():
    p = argparse.ArgumentParser(
        description="Генерация текста с процессором «Кот-пират» (практика 5, NLP)."
    )
    p.add_argument("prompt")

    g = p.add_argument_group("параметры генерации (необязательные)")
    g.add_argument("--max-new-tokens", type=int, default=150)
    g.add_argument("--temperature", type=float, default=1.15)
    g.add_argument("--top-p", type=float, default=0.95)
    g.add_argument("--top-k", type=int, default=25)
    g.add_argument("--repetition-penalty", type=float, default=3.0)
    g.add_argument("--no-repeat-ngram-size", type=int, default=2)
    g.add_argument("--seed", type=int, default=42)

    c = p.add_argument_group("коэффициенты процессора (необязательные)")
    c.add_argument("--base-boost", type=float, default=None)
    c.add_argument("--max-boost", type=float, default=None)
    c.add_argument("--growth-rate", type=float, default=None)
    c.add_argument("--boring-penalty", type=float, default=None)
    c.add_argument("--meow-boost", type=float, default=None)
    c.add_argument("--finish-boost", type=float, default=None)
    c.add_argument("--glue-penalty", type=float, default=None)
    c.add_argument("--newline-penalty", type=float, default=None)
    return p.parse_args()



args = parse_args()
prompt = args.prompt
seed = args.seed

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)

inputs = tokenizer(prompt, return_tensors="pt").to(device)

# Коэффициенты процессора: передаём только те, что задал пользователь
coeffs = {
    "base_boost": args.base_boost,
    "max_boost": args.max_boost,
    "growth_rate": args.growth_rate,
    "boring_penalty": args.boring_penalty,
    "meow_boost": args.meow_boost,
    "finish_boost": args.finish_boost,
    "glue_penalty": args.glue_penalty,
    "newline_penalty": args.newline_penalty,
}
processor = PirateCatLogitsProcessor(
    tokenizer,
    prompt_len=inputs["input_ids"].shape[1],
    device=device,
    **{k: v for k, v in coeffs.items() if v is not None},
)
logits_processor = LogitsProcessorList([processor])

gen_kwargs = dict(
    max_new_tokens=args.max_new_tokens,
    do_sample=True,
    temperature=args.temperature,
    top_p=args.top_p,
    top_k=args.top_k,
    repetition_penalty=args.repetition_penalty,
    no_repeat_ngram_size=args.no_repeat_ngram_size,
    pad_token_id=tokenizer.eos_token_id,
)
gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

print("=" * 70)
print("PROMPT:", prompt)

# Обычная генерация (с тем же seed) - для сравнения
set_seed(seed)
plain = model.generate(**inputs, **gen_kwargs)
print("-" * 70)
print("БЕЗ ПРОЦЕССОРА:\n", tokenizer.decode(plain[0], skip_special_tokens=True))

# Генерация с кошачьим процессором
set_seed(seed)
cat = model.generate(**inputs, logits_processor=logits_processor, **gen_kwargs)
print("-" * 70)
print("КОТ-ПИРАТ:\n", tokenizer.decode(cat[0], skip_special_tokens=True))