from pathlib import Path

from core.utils import batched, ensure_rng_seed, timestamped_file


def test_ensure_rng_seed_is_deterministic():
    seed = ensure_rng_seed(1234)
    assert seed == 1234
    seed2 = ensure_rng_seed()
    assert isinstance(seed2, int)


def test_timestamped_file(tmp_path):
    path = timestamped_file(tmp_path, prefix="sample", suffix=".txt")
    assert path.parent == tmp_path
    assert path.name.startswith("sample-")
    assert path.suffix == ".txt"


def test_batched():
    items = list(range(10))
    batches = list(batched(items, 3))
    assert batches[0] == [0, 1, 2]
    assert batches[-1] == [9]
