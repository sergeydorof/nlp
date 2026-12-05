from gensim.models import KeyedVectors

model = KeyedVectors.load('cbow.kv', mmap='r')

def is_noun(word):
    return '_NOUN' in word

def add_noun_suffix(word):
    return word + '_NOUN'

def solve_vector_task(positive_words, negative_words, target, topn=10):
    positive_words = [add_noun_suffix(word) for word in positive_words] if positive_words else []
    negative_words = [add_noun_suffix(word) for word in negative_words] if negative_words else []
    target_pair = [add_noun_suffix(word) for word in target] if target else []

    # Расширенный список похожих слов (с запасом для фильтрации POS)
    similar = model.most_similar(positive=positive_words, negative=negative_words, topn=100)

    # Только существительные
    noun_results = []
    for word, score in similar:
        if is_noun(word):
            noun_results.append((word, score))
        if len(noun_results) == topn:
            break

    print(f"Топ-{topn} существительных для комбинации:")
    for i, (w, s) in enumerate(noun_results, 1):
        print(f"{i}. {w} (score: {s:.4f})")

    # Проверка целевой пары
    print("\nПроверка целевой пары:")
    for target in target_pair:
        found = any(target in w for w in noun_results)
        status = "ПОПАЛА" if found else "НЕ ПОПАЛА"
        print(f"- Слово '{target}': {status} в топ-{topn}")

# слово 1
positive_words = ['мебель', 'огонь']
negative_words = []
target = ['камин']

solve_vector_task(positive_words, negative_words, target)

print()

# слово 2
positive_words = ['сладость', 'какао']
negative_words = ['жидкость']
target = ['шоколад']

solve_vector_task(positive_words, negative_words, target)