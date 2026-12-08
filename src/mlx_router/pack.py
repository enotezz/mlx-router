from __future__ import annotations

from dataclasses import dataclass

from mlx_router.buckets import bucket_length


@dataclass(frozen=True)
class Pack:
    ids: list[int]
    ends: list[int]
    sources: list[int]


def align64(length: int, max_length: int) -> int:
    if length > max_length:
        return length
    need = max(length, 1)
    aligned = ((need + 63) // 64) * 64
    if aligned > max_length:
        return max_length
    return aligned


def pack_rows(rows: list[list[int]], *, max_length: int) -> list[Pack]:
    packs: list[Pack] = []
    ids: list[int] = []
    ends: list[int] = []
    sources: list[int] = []
    separate = 0

    def flush() -> None:
        nonlocal ids, ends, sources, separate
        if sources:
            packs.append(Pack(ids=ids, ends=ends, sources=sources))
        ids = []
        ends = []
        sources = []
        separate = 0

    for source, row in enumerate(rows):
        length = len(row)
        if length > max_length:
            flush()
            packs.append(Pack(ids=list(row), ends=[length], sources=[source]))
            continue
        new_sum = len(ids) + length
        if sources and (
            len(sources) >= 32
            or new_sum > 4096
            or align64(new_sum, max_length) >= separate + bucket_length(length, max_length)
        ):
            flush()
        if not sources:
            ids = list(row)
            ends = [length]
            sources = [source]
            separate = bucket_length(length, max_length)
            continue
        ids.extend(row)
        ends.append(len(ids))
        sources.append(source)
        separate += bucket_length(length, max_length)
    flush()
    return packs
