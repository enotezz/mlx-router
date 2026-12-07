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
    if driver is None:
        return None
    if driver != "socraticode":
        raise ValueError(f"unknown driver: {driver!r}")
    if query_task is None or not query_task.strip():
        raise ValueError("query_task must be non-empty")
    task = query_task

    def adapt(text: str) -> str:
        return adapt_socraticode(text, task)

    return adapt
