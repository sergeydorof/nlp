#!/usr/bin/env bash
# Проверка поднятого vLLM простым запросом через curl.
set -euo pipefail

BASE="${VLLM_URL:-http://localhost:8000/v1}"
MODEL="${MODEL:-qwen}"  # имя из --served-model-name

echo "== Список моделей =="
curl -s "$BASE/models" | jq .

echo
echo "== Пробный запрос =="
curl -s "$BASE/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [
      {"role": "user", "content": "Write a funny story about stupid language models"}
    ],
    "max_tokens": 200
  }' | jq .
