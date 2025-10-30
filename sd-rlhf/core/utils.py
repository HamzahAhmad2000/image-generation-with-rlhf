"""Miscellaneous helpers shared across the codebase."""

from __future__ import annotations

import random
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Sequence, TypeVar

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


T = TypeVar("T")


def ensure_rng_seed(seed: int | None = None) -> int:
    """Return a deterministic seed, generating one if necessary."""
    if seed is None:
        seed = int.from_bytes(random.randbytes(4), "little") if hasattr(random, "randbytes") else random.randint(0, 2**31 - 1)
    random.seed(seed)
    if np is not None:
        np.random.seed(seed % (2**32 - 1))
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    return seed


def set_torch_seed(seed: int) -> None:
    """Alias for ensure_rng_seed for readability."""
    ensure_rng_seed(seed)


def timestamped_file(base_dir: Path, *, prefix: str, suffix: str) -> Path:
    """Create lazily-named file paths with timestamp precision."""
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / f"{prefix}-{ts}{suffix}"


def batched(iterable: Sequence[T], n: int) -> Iterator[Sequence[T]]:
    """Yield slices of size `n` from a sequence or list."""
    if n <= 0:
        raise ValueError("batch size must be > 0")
    for idx in range(0, len(iterable), n):
        yield iterable[idx : idx + n]


def timing_ms() -> int:
    """Return current time in milliseconds since epoch."""
    return int(time.time() * 1000)


__all__ = [
    "ensure_rng_seed",
    "set_torch_seed",
    "timestamped_file",
    "batched",
    "timing_ms",
]
