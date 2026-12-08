_BUCKET_EDGES = (32, 64, 128, 256, 320, 384, 448, 512, 576, 640, 768, 896, 1024, 2048)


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
