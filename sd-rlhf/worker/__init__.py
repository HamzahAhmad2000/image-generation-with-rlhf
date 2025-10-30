"""Celery worker package for SD-RLHF."""

from .worker import celery_app

__all__ = ["celery_app"]
