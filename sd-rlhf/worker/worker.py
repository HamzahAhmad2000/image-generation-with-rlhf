"""Celery worker entrypoint."""

from __future__ import annotations

from celery import Celery

from core.logger import get_logger
from .config import get_config
from .pipeline import generate_variants

_LOG = get_logger(__name__)
_CFG = get_config()

celery_app = Celery(
    "sd_rlhf.worker",
    broker=_CFG.base.celery_broker_url,
    backend=_CFG.base.celery_backend_url,
)
celery_app.conf.update(task_default_queue="sd_rlhf")


@celery_app.task(name="sd_rlhf.generate_variants")
def generate_variants_task(**kwargs):
    _LOG.info("Worker received generation task", extra={"kwargs": kwargs})
    return generate_variants(**kwargs)


__all__ = ["celery_app"]
