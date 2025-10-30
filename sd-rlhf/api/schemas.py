"""Pydantic request/response schemas for the API endpoints."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    num_images: int = Field(default=4, ge=1, le=12)
    scheduler: str | None = Field(default=None, description="Override generation scheduler")
    guidance_scale: float | None = Field(
        default=None, ge=0.0, description="Classifier-free guidance scale"
    )
    steps: int | None = Field(default=None, ge=1, le=120)


class GeneratedImage(BaseModel):
    image_id: int
    file_path: str
    variant_index: int
    seed: int
    cfg_scale: float
    steps: int
    scheduler: str


class GenerateResponse(BaseModel):
    prompt_id: int
    images: List[GeneratedImage]


class FeedbackRequest(BaseModel):
    prompt_id: int
    winner_image_id: int
    loser_image_ids: List[int] = Field(..., min_items=1)


class FeedbackResponse(BaseModel):
    preferences_added: int


class HealthResponse(BaseModel):
    status: str = "ok"
