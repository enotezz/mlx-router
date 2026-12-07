from mlx_router.socraticode import adapt_socraticode

TASK = "Given a code search query, retrieve relevant code snippets that answer the query"


def test_query_becomes_instruct_line():
    assert adapt_socraticode("search_query: how does the queue split", TASK) == (
        f"Instruct: {TASK}\nQuery:how does the queue split"
    )
    assert adapt_socraticode("search_query: line1\nline2", TASK) == (
        f"Instruct: {TASK}\nQuery:line1\nline2"
    )
    assert adapt_socraticode("search_query: ", TASK) == f"Instruct: {TASK}\nQuery:"


def test_document_keeps_path_and_chunk():
    assert adapt_socraticode("search_document: src/mlx_router/queue.py\ndef split", TASK) == (
        "src/mlx_router/queue.py\ndef split"
    )
    assert adapt_socraticode("search_document: ", TASK) == ""


def test_other_strings_pass_through():
    raw = "def split"
    assert adapt_socraticode(raw, TASK) == raw
    assert adapt_socraticode("search_query:foo", TASK) == "search_query:foo"
    assert adapt_socraticode("search_document:foo", TASK) == "search_document:foo"
    assert adapt_socraticode("search_query: search_document: kept", TASK) == (
        f"Instruct: {TASK}\nQuery:search_document: kept"
    )


def test_adapter_for_is_off_without_a_driver():
    from mlx_router.socraticode import adapter_for

    assert adapter_for(None, None) is None
    adapt = adapter_for("socraticode", TASK)
    assert adapt is not None
    assert adapt("search_query: split") == f"Instruct: {TASK}\nQuery:split"
