import torch
from transformers import BertTokenizer, BertForMaskedLM

tokenizer = BertTokenizer.from_pretrained('ai-forever/ruBert-base')
model = BertForMaskedLM.from_pretrained('ai-forever/ruBert-base')
model.eval()

def predict_top_words(sentence: str, k: int = 10) -> list[str]:
    """Возвращает топ-k предсказаний для маски в предложении."""
    inputs = tokenizer(sentence, return_tensors="pt")

    # Находим индекс токена [MASK]
    mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    mask_logits = logits[0, mask_token_index, :]
    top_k_weights, top_k_indices = torch.topk(mask_logits, k, dim=-1)

    predictions = []
    for token_id in top_k_indices[0]:
        word = tokenizer.decode([token_id]).strip()
        predictions.append(word)

    return predictions

# Пример проверки для слова "домом"
target_word = "домом"
sentence = f"Перед [MASK] с треугольной крышей красивый парк."

top_10 = predict_top_words(sentence, k=10)
print(f"Предсказания: {top_10}")

if target_word in top_10:
    print(f"Успех! Слово '{target_word}' на позиции {top_10.index(target_word) + 1}")
else:
    print("Целевое слово не вошло в топ-10, требуется скорректировать контекст.")