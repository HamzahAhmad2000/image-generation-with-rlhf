"""Centralised filesystem path helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import load_config


@dataclass(frozen=True)
class Paths:
    """Convenience accessors for runtime directories."""

    data: Path
    images: Path
    ckpts: Path
    reward_ckpt: Path
    lora: Path

    @classmethod
    def default(cls) -> "Paths":
        cfg = load_config()
        return cls(
            data=cfg.data_dir,
            images=cfg.images_dir,
            ckpts=cfg.ckpt_dir,
            reward_ckpt=cfg.reward_ckpt_path,
            lora=cfg.lora_dir,
        )

    def relative_to_data(self, path: Path) -> Path:
        return path.resolve().relative_to(self.data.resolve())


__all__ = ["Paths"]
