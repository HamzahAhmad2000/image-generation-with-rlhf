"""Database session management for the API service."""

from __future__ import annotations

from typing import Generator

from sqlalchemy.orm import Session

from core.db import create_session_factory, run_migrations
from . import models

SessionLocal = create_session_factory()


def init_db() -> None:
    run_migrations(models.Base.metadata.create_all)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


__all__ = ["SessionLocal", "init_db", "get_db"]
