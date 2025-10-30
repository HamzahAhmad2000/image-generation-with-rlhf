"""Data access helpers for preference-based training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.models import Image, Preference, Prompt
from core.db import session_scope
from core.logger import get_logger

_LOG = get_logger(__name__)


@dataclass
class PreferenceRow:
    prompt_text: str
    winner_path: str
    loser_path: str


def load_preference_rows(session: Session) -> List[PreferenceRow]:
    """Load all preference rows from the database."""
    stmt = (
        select(Prompt.text, Image.file_path, Image.id, Preference.loser_image_id)
        .join(Preference, Preference.prompt_id == Prompt.id)
        .join(Image, Image.id == Preference.winner_image_id)
    )
    rows: List[PreferenceRow] = []
    for prompt_text, winner_path, _, loser_image_id in session.execute(stmt):
        loser_path = session.scalar(select(Image.file_path).where(Image.id == loser_image_id))
        if loser_path is None:
            _LOG.warning("Missing loser image", extra={"image_id": loser_image_id})
            continue
        rows.append(
            PreferenceRow(
                prompt_text=prompt_text,
                winner_path=winner_path,
                loser_path=loser_path,
            )
        )
    return rows


class PreferenceTripletDataset:
    """Simple wrapper that exposes preference triplets for training loops."""

    def __init__(self, rows: Sequence[PreferenceRow]):
        if not rows:
            raise ValueError("Preference dataset is empty")
        self._rows = list(rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> PreferenceRow:
        return self._rows[idx]

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump([row.__dict__ for row in self._rows], f, indent=2)

    @classmethod
    def from_json(cls, path: Path) -> "PreferenceTripletDataset":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        rows = [PreferenceRow(**row) for row in data]
        return cls(rows)

    @classmethod
    def from_database(cls) -> "PreferenceTripletDataset":
        with session_scope() as session:
            rows = load_preference_rows(session)
        if not rows:
            raise RuntimeError("No preference data found in database")
        return cls(rows)


def export_preferences_to_json(path: Path) -> Path:
    dataset = PreferenceTripletDataset.from_database()
    dataset.to_json(path)
    _LOG.info("Exported preferences", extra={"path": str(path), "count": len(dataset)})
    return path


__all__ = [
    "PreferenceRow",
    "PreferenceTripletDataset",
    "load_preference_rows",
    "export_preferences_to_json",
]
