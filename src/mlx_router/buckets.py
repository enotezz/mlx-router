def _bucket_edges() -> tuple[int, ...]:
    # 32 and 64, then a step of 32 through 640 and a step of 64 through 2048.
    # 96 and 672 are outside those runs.
    edges = [32, 64]
    edges.extend(range(128, 641, 32))
    edges.extend(range(704, 2049, 64))
    return tuple(edges)


_BUCKET_EDGES = _bucket_edges()


def bucket_length(length: int, max_length: int) -> int:
    edges = [edge for edge in _BUCKET_EDGES if edge <= max_length]
    power = 4096
    while power <= max_length:
        edges.append(power)
        power *= 2
    if not edges or edges[-1] != max_length:
        edges.append(max_length)
    for edge in edges:
        if length <= edge:
            return edge
    return edges[-1]
