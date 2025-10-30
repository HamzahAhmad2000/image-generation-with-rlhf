"""Celery integration layer for the FastAPI service."""

from __future__ import annotations

from typing import Any, Dict

from celery import Celery

from core.logger import get_logger
from .config import get_config

_LOG = get_logger(__name__)
_CFG = get_config()

celery_app = Celery(
    "sd_rlhf.api",
    broker=_CFG.celery_broker_url,
    backend=_CFG.celery_backend_url,
)

celery_app.conf.update(task_default_queue="sd_rlhf")

_GENERATE_TASK_NAME = "sd_rlhf.generate_variants"


def enqueue_generation(payload: Dict[str, Any]):
    """Dispatch image generation task and return AsyncResult."""
    _LOG.debug("Dispatching generate task", extra={"payload": payload})
    return celery_app.send_task(_GENERATE_TASK_NAME, kwargs=payload)


__all__ = ["celery_app", "enqueue_generation"]
