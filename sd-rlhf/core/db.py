"""Database utilities consumed by API, workers, and training jobs."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator, Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from .config import load_config
from .logger import get_logger

_LOG = get_logger(__name__)

_ENGINE_CACHE: Optional[Engine] = None
_SESSION_FACTORY: Optional[sessionmaker] = None


def get_engine() -> Engine:
    """Create (or return cached) SQLAlchemy engine based on shared config."""
    global _ENGINE_CACHE
    if _ENGINE_CACHE is None:
        cfg = load_config()
        _LOG.debug("Creating SQLAlchemy engine", extra={"url": cfg.database_url})
        _ENGINE_CACHE = create_engine(cfg.database_url, **cfg.sqlalchemy_engine_kwargs)
    return _ENGINE_CACHE


def create_session_factory() -> sessionmaker:
    """Return a sessionmaker bound to the shared engine."""
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        _SESSION_FACTORY = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False)
    return _SESSION_FACTORY


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional scope around a series of operations."""
    session = create_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def run_migrations(init_models: Callable[[Engine], None]) -> None:
    """Helper to ensure tables exist without Alembic for MVP deployments."""
    engine = get_engine()
    _LOG.info("Ensuring database schema is initialised")
    init_models(engine)


__all__ = ["get_engine", "create_session_factory", "session_scope", "run_migrations"]
