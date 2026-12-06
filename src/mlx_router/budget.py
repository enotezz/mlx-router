from pathlib import Path


CACHE_LIMIT_BYTES = 256 * 1024 * 1024


class WeightsTooLarge(RuntimeError):
    def __init__(self, nbytes: int, limit_bytes: int) -> None:
        self.nbytes = nbytes
        self.limit_bytes = limit_bytes
        super().__init__(
            f"weights exceed memory budget: {nbytes} bytes > {limit_bytes} bytes"
        )


def safetensors_nbytes(snapshot_dir: Path) -> int:
    return sum(path.stat().st_size for path in Path(snapshot_dir).rglob("*.safetensors"))


def assert_weights_fit(snapshot_dir: Path, max_memory_gb: float) -> None:
    nbytes = safetensors_nbytes(snapshot_dir)
    limit_bytes = int(max_memory_gb * 1024**3)
    if nbytes > limit_bytes:
        raise WeightsTooLarge(nbytes, limit_bytes)


def apply_memory_limits(max_memory_gb: float, mx_module: object) -> None:
    mx_module.set_memory_limit(int(max_memory_gb * 1024**3))
    mx_module.set_cache_limit(CACHE_LIMIT_BYTES)
