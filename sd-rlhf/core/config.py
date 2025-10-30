"""Environment configuration helpers shared across services."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional


def _split_env_list(value: Optional[str]) -> List[str]:
    if not value:
        return []
    if value.strip().startswith("["):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except json.JSONDecodeError:
            pass
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class AppConfig:
    """Typed configuration object for 12-factor style components."""

    app_name: str
    env: str
    database_url: str
    celery_broker_url: str
    celery_backend_url: str
    api_host: str
    api_port: int
    allowed_origins: List[str]
    data_dir: Path
    images_dir: Path
    ckpt_dir: Path
    reward_ckpt_path: Path
    lora_dir: Path
    model_id: str
    device: str
    default_scheduler: str
    default_guidance_scale: float
    default_inference_steps: int
    enable_reward_rerank: bool

    @property
    def sqlalchemy_engine_kwargs(self) -> Dict[str, Any]:
        return {"pool_pre_ping": True, "future": True}

    @property
    def redis_url(self) -> str:
        return self.celery_broker_url

    def ensure_directories(self) -> None:
        """Create required directories idempotently."""
        for path in (self.data_dir, self.images_dir, self.ckpt_dir, self.lora_dir):
            path.mkdir(parents=True, exist_ok=True)


def _resolve_path(value: Optional[str], fallback: Path) -> Path:
    if value:
        return Path(value).expanduser().resolve()
    return fallback


@lru_cache(maxsize=1)
def load_config() -> AppConfig:
    """Load configuration from environment with sensible defaults."""

    data_root = _resolve_path(os.getenv("DATA_DIR"), Path("/workspace/data"))
    images_dir = _resolve_path(os.getenv("IMAGES_DIR"), data_root / "images")
    ckpt_dir = _resolve_path(os.getenv("CKPT_DIR"), data_root / "ckpts")
    lora_dir = _resolve_path(os.getenv("LORA_DIR"), ckpt_dir / "lora")

    enable_reward_rerank = (
        os.getenv("ENABLE_REWARD_RERANK", "true").lower() in {"true", "1", "yes"}
    )

    cfg = AppConfig(
        app_name=os.getenv("APP_NAME", "sd-rlhf"),
        env=os.getenv("ENVIRONMENT", "development"),
        database_url=os.getenv(
            "DATABASE_URL", "postgresql://postgres:postgres@db:5432/postgres"
        ),
        celery_broker_url=os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0"),
        celery_backend_url=os.getenv("CELERY_BACKEND_URL", "redis://redis:6379/0"),
        api_host=os.getenv("API_HOST", "0.0.0.0"),
        api_port=int(os.getenv("API_PORT", "8000")),
        allowed_origins=_split_env_list(os.getenv("ALLOWED_ORIGINS")) or ["*"],
        data_dir=data_root,
        images_dir=images_dir,
        ckpt_dir=ckpt_dir,
        reward_ckpt_path=_resolve_path(
            os.getenv("REWARD_CKPT_PATH"), ckpt_dir / "reward.pt"
        ),
        lora_dir=lora_dir,
        model_id=os.getenv("MODEL_ID", "stabilityai/stable-diffusion-2-1-base"),
        device=os.getenv("DEVICE", "cuda"),
        default_scheduler=os.getenv("DEFAULT_SCHEDULER", "ddim"),
        default_guidance_scale=float(os.getenv("GUIDANCE_SCALE", "5.0")),
        default_inference_steps=int(os.getenv("INFERENCE_STEPS", "30")),
        enable_reward_rerank=enable_reward_rerank,
    )
    cfg.ensure_directories()
    return cfg


__all__ = ["AppConfig", "load_config"]
