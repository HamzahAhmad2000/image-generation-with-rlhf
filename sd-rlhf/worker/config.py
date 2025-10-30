"""Worker-specific configuration wrappers."""

from __future__ import annotations

from dataclasses import dataclass

from core.config import AppConfig, load_config


@dataclass(frozen=True)
class WorkerConfig:
    base: AppConfig

    @property
    def scheduler(self) -> str:
        return self.base.default_scheduler

    @property
    def device(self) -> str:
        return self.base.device

    @property
    def guidance_scale(self) -> float:
        return self.base.default_guidance_scale

    @property
    def steps(self) -> int:
        return self.base.default_inference_steps


def get_config() -> WorkerConfig:
    return WorkerConfig(load_config())


__all__ = ["WorkerConfig", "get_config"]
