# Локальный vLLM + LangChain-агент с тулом fetchURL

Схема: **Агент = LLM + Harness**

```
┌─ Docker ──────────────────┐       OpenAI API       ┌─ Python-процесс ──────────┐
│  vLLM в контейнере        │  <──────────────────>  │  LangChain (agent.py)     │
│   └─ Qwen                 │   localhost:8000/v1    │   └─ тул fetchURL         │
└───────────────────────────┘                        └───────────────────────────┘
      docker-compose.yml                                       agent.py
```

Файлы: `docker-compose.yml` поднимает vLLM, `agent.py` — LangChain-агент,
`test_curl.sh` проверяет сервер запросом через curl.

## 1. Запуск vLLM

CPU (модель в int8):

    docker compose --profile cpu up -d

CUDA (нужен NVIDIA Container Toolkit):

    docker compose --profile gpu up -d

Логи: `docker logs -f vllm`. Остановка: `docker compose --profile cpu down`
(или `--profile gpu`).

Первый старт долгий: скачиваются веса. Готов, когда `curl -s localhost:8000/health` отвечает 200
(в `docker ps` статус `healthy`).

В CPU-режиме модель идёт в **INT8 (W8A8)**: `RedHatAI/Qwen2.5-7B-Instruct-quantized.w8a8`
(формат compressed-tensors, веса и активации в int8; vLLM на x86 CPU подхватывает квантование
из `config.json` модели, флаг `--quantization` не нужен). В CUDA-режиме остаётся обычная
`Qwen/Qwen2.5-7B-Instruct`.

Модель в API всегда называется `qwen` (`--served-model-name`), поэтому `agent.py` и `test_curl.sh`
работают с любой моделью без правок.

Для слабой машины возьмите модель поменьше, тоже в int8:
`MODEL=RedHatAI/Qwen2.5-1.5B-quantized.w8a8 docker compose --profile cpu up -d`
(это базовая, не instruct-модель, tool calling на ней работает плохо; для агента лучше 7B).

## 2. Проверка curl

    sudo apt install jq   # если jq ещё нет
    ./test_curl.sh

## 3. Агент

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python agent.py "Зайди на https://example.com и расскажи, что там написано"

Проверка бинарного ответа:

    python agent.py "Скачай https://www.python.org/static/img/python-logo.png и опиши"

Тул вернёт модели сообщение «подумать ещё раз хорошенько», и модель сама решит, что делать дальше.

## Заметки

- Windows: запускайте всё из WSL (Ubuntu) с Docker Desktop (включить WSL Integration для дистрибутива);
  проект держите внутри Ubuntu (`~/vllm-lab`), а не в `/mnt/c/...`.
- `--enable-auto-tool-choice --tool-call-parser hermes` обязательны: без них vLLM не вернёт `tool_calls` для Qwen.
- Контекст ограничен 4096 токенами, поэтому `fetchURL` режет страницу до 6000 символов (`FETCH_MAX_CHARS`).
- В CPU-режиме `--gpu-memory-utilization` не используется; память под KV-кэш задаёт `VLLM_CPU_KVCACHE_SPACE` (ГБ).
- 7B в int8 занимает на CPU примерно 8–9 ГБ под веса (вдвое меньше bf16) плюс 4 ГБ KV-кэша; отвечает всё равно небыстро.
  В WSL2 по умолчанию доступна около половины ОЗУ: лимит поднимается в `%UserProfile%\.wslconfig`
  (`[wsl2]`, `memory=14GB`, затем `wsl --shutdown`).
- `--dtype bfloat16` в CPU-режиме рекомендован документацией vLLM: float16 в torch на CPU нестабилен.
- Если при старте образ `vllm/vllm-openai-cpu:latest` не находится, используйте тег `latest-x86_64` (так указано в документации vLLM).
