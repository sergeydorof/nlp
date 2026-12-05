import nltk
import pymorphy3

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

morph = pymorphy3.MorphAnalyzer()

with open('text.txt', 'r', encoding='utf-8') as f:
    text = f.read()

sentences = nltk.sent_tokenize(text)
valids = {'NOUN', 'ADJF', 'ADJS'}
matched_pairs = []

for sent in sentences:
    words = nltk.word_tokenize(sent)

    if len(words) < 2:
        continue

    for i in range(len(words) - 1):
        word1, word2 = words[i], words[i + 1]
        p1 = morph.parse(word1)[0]
        p2 = morph.parse(word2)[0]

        if p1.tag.POS not in valids and p2.tag.POS not in valids:
            continue

        num1, num2 = p1.tag.number, p2.tag.number
        case1, case2 = p1.tag.case, p2.tag.case

        if not num1 or not num2 or num1 != num2:
            continue
        if not case1 or not case2 or case1 != case2:
            continue

        if num1 == 'sing':
            g1, g2 = p1.tag.gender, p2.tag.gender

        if not g1 or not g2 or g1 != g2:
            continue

        matched_pairs.append((p1.normal_form, p2.normal_form))

print(matched_pairs)