_BUCKET_EDGES = (
    32,
    64,
    128,
    160,
    192,
    224,
    256,
    288,
    320,
    352,
    384,
    416,
    448,
    480,
    512,
    544,
    576,
    608,
    640,
    704,
    768,
    832,
    896,
    960,
    1024,
    1088,
    1152,
    1216,
    1280,
    1344,
    1408,
    1472,
    1536,
    1600,
    1664,
    1728,
    1792,
    1856,
    1920,
    1984,
    2048,
)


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
