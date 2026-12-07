"""
Агент = LLM + Harness.

LLM  — Qwen в контейнере vLLM (OpenAI API на localhost:8000).
Harness — этот скрипт: цикл «запрос к модели → вызов тула → результат обратно в модель».

Запуск:
    pip install -r requirements.txt
    python agent.py "Зайди на https://example.com и перескажи, что там написано"
"""

import os
import re
import sys
from html.parser import HTMLParser

import httpx
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000/v1")
MODEL = os.getenv("MODEL", "qwen")  # имя из --served-model-name

# У модели контекст 4096 токенов, поэтому страницу режем.
MAX_CHARS = int(os.getenv("FETCH_MAX_CHARS", "6000"))
MAX_STEPS = 6

# Content-Type, которые считаем текстовыми. Всё остальное — бинарное.
TEXT_TYPES = {
    "application/json",
    "application/xml",
    "application/xhtml+xml",
    "application/javascript",
    "application/x-javascript",
    "application/ecmascript",
    "application/yaml",
    "application/x-yaml",
    "application/rss+xml",
    "application/atom+xml",
}


def is_text_content_type(content_type: str) -> bool:
    """True, если Content-Type текстовый (или не указан — тогда пробуем как текст)."""
    mime = content_type.split(";")[0].strip().lower()
    if not mime:
        return True
    return (
        mime.startswith("text/")
        or mime in TEXT_TYPES
        or mime.endswith("+json")
        or mime.endswith("+xml")
    )


class _TextExtractor(HTMLParser):
    """Достаёт видимый текст из HTML, выбрасывая script/style."""

    SKIP = {"script", "style", "noscript", "template"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(parser.parts))


@tool("fetchURL")
def fetch_url(url: str) -> str:
    """Скачивает веб-страницу по адресу и возвращает её содержимое как текст.

    Args:
        url: полный адрес страницы, например https://example.com/page
    """
    try:
        with httpx.Client(follow_redirects=True, timeout=20.0) as client:
            # stream: сначала смотрим заголовки, тело качаем только если оно текстовое
            with client.stream("GET", url, headers={"User-Agent": "fetchURL-agent/1.0"}) as resp:
                content_type = resp.headers.get("content-type", "")

                if not is_text_content_type(content_type):
                    return (
                        f"Ошибка: ресурс отдаёт бинарные данные (Content-Type: {content_type}), "
                        "прочитать их как текст нельзя. Подумай ещё раз хорошенько: "
                        "возможно, нужна другая страница или другой адрес."
                    )

                resp.read()
                text = resp.text

        if "html" in content_type.lower():
            text = html_to_text(text)

        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS] + f"\n...[обрезано, показано {MAX_CHARS} символов]"
        return f"HTTP {resp.status_code}\n{text}"

    except httpx.HTTPError as e:
        return f"Ошибка запроса к {url}: {e}"


TOOLS = {fetch_url.name: fetch_url}

llm = ChatOpenAI(
    base_url=VLLM_URL,
    api_key="dummy",  # vLLM запущен без ключа, но клиент требует непустое значение
    model=MODEL,
    temperature=0.2,
).bind_tools(list(TOOLS.values()))


def run_agent(question: str) -> str:
    messages = [
        SystemMessage(
            content=(
                "Ты помощник с доступом к интернету через инструмент fetchURL. "
                "Если для ответа нужно содержимое страницы — вызови fetchURL. "
                "Отвечай на языке пользователя."
            )
        ),
        HumanMessage(content=question),
    ]

    for _ in range(MAX_STEPS):
        ai = llm.invoke(messages)
        messages.append(ai)

        if not ai.tool_calls:
            return ai.content

        for call in ai.tool_calls:
            print(f"[tool] {call['name']}({call['args']})", file=sys.stderr)
            t = TOOLS.get(call["name"])
            result = t.invoke(call["args"]) if t else f"Неизвестный инструмент {call['name']}"
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    return "Достигнут лимит шагов агента."


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Что написано на странице https://example.com ?"
    print(run_agent(question))
