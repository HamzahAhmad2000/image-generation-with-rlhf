"""API-specific configuration wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from core.config import AppConfig, load_config


@dataclass(frozen=True)
class ApiConfig:
    base: AppConfig

    @property
    def allowed_origins(self) -> List[str]:
        return self.base.allowed_origins

    @property
    def celery_broker_url(self) -> str:
        return self.base.celery_broker_url

    @property
    def celery_backend_url(self) -> str:
        return self.base.celery_backend_url


def get_config() -> ApiConfig:
    return ApiConfig(load_config())


__all__ = ["ApiConfig", "get_config"]
