from __future__ import annotations

from collections.abc import Callable

QUERY_PREFIX = "search_query: "
DOCUMENT_PREFIX = "search_document: "


def adapt_socraticode(text: str, task: str) -> str:
    if text.startswith(QUERY_PREFIX):
        return f"Instruct: {task}\nQuery:{text[len(QUERY_PREFIX) :]}"
    if text.startswith(DOCUMENT_PREFIX):
        return text[len(DOCUMENT_PREFIX) :]
    return text


def adapter_for(driver: str | None, query_task: str | None) -> Callable[[str], str] | None:
    if driver != "socraticode":
        return None

    def adapt(text: str) -> str:
        return adapt_socraticode(text, query_task or "")

    return adapt
