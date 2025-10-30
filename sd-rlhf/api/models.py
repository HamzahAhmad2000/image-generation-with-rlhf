"""SQLAlchemy models reflecting the SD-RLHF database schema."""

from __future__ import annotations

from sqlalchemy import BigInteger, Column, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Prompt(Base):
    __tablename__ = "prompts"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    images: Mapped[list["Image"]] = relationship("Image", back_populates="prompt")
    preferences: Mapped[list["Preference"]] = relationship(
        "Preference", back_populates="prompt", cascade="all, delete-orphan"
    )


class Image(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    prompt_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("prompts.id", ondelete="CASCADE"), nullable=False
    )
    variant_index: Mapped[int] = mapped_column(Integer, nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    seed: Mapped[int] = mapped_column(BigInteger, nullable=False)
    cfg_scale: Mapped[float] = mapped_column(Float, nullable=False)
    steps: Mapped[int] = mapped_column(Integer, nullable=False)
    scheduler: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[str] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    prompt: Mapped[Prompt] = relationship("Prompt", back_populates="images")
    winner_preferences: Mapped[list["Preference"]] = relationship(
        "Preference",
        foreign_keys="Preference.winner_image_id",
        back_populates="winner_image",
        cascade="all, delete-orphan",
    )
    loser_preferences: Mapped[list["Preference"]] = relationship(
        "Preference",
        foreign_keys="Preference.loser_image_id",
        back_populates="loser_image",
        cascade="all, delete-orphan",
    )


class Preference(Base):
    __tablename__ = "preferences"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    prompt_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("prompts.id", ondelete="CASCADE"), nullable=False
    )
    winner_image_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("images.id", ondelete="CASCADE"), nullable=False
    )
    loser_image_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("images.id", ondelete="CASCADE"), nullable=False
    )
    created_at: Mapped[str] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    prompt: Mapped[Prompt] = relationship("Prompt", back_populates="preferences")
    winner_image: Mapped[Image] = relationship(
        "Image", foreign_keys=[winner_image_id], back_populates="winner_preferences"
    )
    loser_image: Mapped[Image] = relationship(
        "Image", foreign_keys=[loser_image_id], back_populates="loser_preferences"
    )


__all__ = ["Base", "Prompt", "Image", "Preference"]
