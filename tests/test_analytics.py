import json

from mlx_router.analytics import append_jsonl, classify_input, embed_stderr, package_dir


def test_package_dir_matches_the_shared_slug(tmp_path):
    found = package_dir("/tmp/foo/../proj", "mlx-community/Qwen3-Embedding-4B-4bit-DWQ", tmp_path)
    assert found == tmp_path / "proj-29ccbcbc" / "mlx-community__Qwen3-Embedding-4B-4bit-DWQ"


def test_package_dir_stays_under_root_for_the_filesystem_root(tmp_path):
    assert package_dir("/", "org/model", tmp_path) == tmp_path / "root-8a5edab2" / "org__model"


def test_classify_query_document_context_and_other():
    assert classify_input("search_query: how does lock work") == ("query", None)
    assert classify_input("search_document: src/a.kt\nfun a()") == ("document", "src/a.kt")
    assert classify_input("search_document: src\\a.kt\nfun a()") == ("document", "src/a.kt")
    assert classify_input("search_document: context:schema:db.sql\nCREATE") == (
        "context",
        "context:schema:db.sql",
    )
    assert classify_input("search_document: fun a()") == ("document", None)
    assert classify_input("search_query:foo") == ("other", None)
    assert classify_input("plain") == ("other", None)


def test_append_jsonl_keeps_earlier_lines(tmp_path):
    path = tmp_path / "embeddings.jsonl"
    append_jsonl(path, {"n": 1})
    append_jsonl(path, {"n": 2})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [{"n": 1}, {"n": 2}]


def test_embed_stderr_uses_dash_for_missing_numbers():
    assert (
        embed_stderr("document", 2, 40, 3, 11, 200)
        == "embed kind=document inputs=2 tokens=40 queue_wait_ms=3 forward_ms=11 status=200"
    )
    assert (
        embed_stderr("other", None, None, None, None, 400)
        == "embed kind=other inputs=- tokens=- queue_wait_ms=- forward_ms=- status=400"
    )
