from mlx_router.buckets import bucket_length
from mlx_router.errors import InputTooLong
from mlx_router.pack import Pack, align64, pack_rows


def test_align64_is_the_next_multiple_at_or_below_max_length():
    assert align64(1, 2048) == 64
    assert align64(64, 2048) == 64
    assert align64(65, 2048) == 128
    assert align64(1000, 2048) == 1024
    assert align64(2048, 2048) == 2048
    assert align64(2049, 2048) == 2049
    assert align64(70, 100) == 100


def test_short_and_long_rows_pack_when_the_rectangle_shrinks():
    rows = [list(range(100)), list(range(100, 1000))]
    packs = pack_rows(rows, max_length=2048)
    assert packs == [
        Pack(ids=rows[0] + rows[1], ends=[100, 1000], sources=[0, 1]),
    ]
    assert align64(1000, 2048) < bucket_length(100, 2048) + bucket_length(900, 2048)


def test_equal_300_rows_stay_separate():
    rows = [[1] * 300, [2] * 300]
    packs = pack_rows(rows, max_length=2048)
    assert [pack.sources for pack in packs] == [[0], [1]]
    assert [pack.ends for pack in packs] == [[300], [300]]
    assert align64(600, 2048) == bucket_length(300, 2048) * 2


def test_third_row_stays_its_own_pack():
    rows = [[1] * 32, [2] * 96, [3] * 32]
    packs = pack_rows(rows, max_length=2048)
    assert [pack.sources for pack in packs] == [[0, 1], [2]]
    assert packs[0].ends == [32, 128]
    assert packs[1].ends == [32]
    assert packs[1].ids == rows[2]


def test_overlong_row_is_not_packed_or_truncated():
    long = list(range(2049))
    packs = pack_rows([[1] * 10, long, [2] * 10], max_length=2048)
    assert [pack.sources for pack in packs] == [[0], [1], [2]]
    assert packs[1].ids == long
    assert packs[1].ends == [2049]


def test_embed_rejects_overlong_before_packing(monkeypatch):
    import mlx.core as mx

    from mlx_router.schemes.qwen3 import Qwen3Embedder

    def fail_pack(*_args, **_kwargs):
        raise AssertionError("pack_rows must not run")

    monkeypatch.setattr("mlx_router.schemes.qwen3.pack_rows", fail_pack)

    class _Tokenizer:
        pad_token_id = 0

    embedder = Qwen3Embedder(object(), _Tokenizer(), mx, width=4, max_length=8, vocab_size=32)
    try:
        embedder.embed([[1] * 9])
    except InputTooLong:
        return
    raise AssertionError("expected InputTooLong")
