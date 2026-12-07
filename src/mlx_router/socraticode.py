QUERY_PREFIX = "search_query: "
DOCUMENT_PREFIX = "search_document: "


def adapt_socraticode(text: str, task: str) -> str:
    if text.startswith(QUERY_PREFIX):
        return f"Instruct: {task}\nQuery:{text[len(QUERY_PREFIX) :]}"
    if text.startswith(DOCUMENT_PREFIX):
        return text[len(DOCUMENT_PREFIX) :]
    return text
