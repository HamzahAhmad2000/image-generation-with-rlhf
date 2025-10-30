"""FastAPI application exposing generation and feedback endpoints."""

from __future__ import annotations

from typing import List

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.orm import Session

from core.logger import get_logger
from core.paths import Paths
from .config import get_config
from .db import get_db, init_db
from .models import Image, Preference, Prompt
from .schemas import (
    FeedbackRequest,
    FeedbackResponse,
    GenerateRequest,
    GenerateResponse,
    GeneratedImage,
    HealthResponse,
)
from .tasks import enqueue_generation

_LOG = get_logger(__name__)
_CFG = get_config()
_PATHS = Paths.default()


def create_app() -> FastAPI:
    app = FastAPI(title="SD-RLHF", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_CFG.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def _startup() -> None:
        _LOG.info("Initialising database and directories")
        init_db()
        _PATHS.data.mkdir(parents=True, exist_ok=True)

    @app.post("/generate", response_model=GenerateResponse)
    def create_generation(
        payload: GenerateRequest, db: Session = Depends(get_db)
    ) -> GenerateResponse:
        prompt = Prompt(text=payload.prompt)
        db.add(prompt)
        db.flush()

        task_kwargs = {
            "prompt_id": prompt.id,
            "prompt": payload.prompt,
            "num_images": payload.num_images,
            "scheduler": payload.scheduler or _CFG.base.default_scheduler,
            "guidance_scale": payload.guidance_scale or _CFG.base.default_guidance_scale,
            "steps": payload.steps or _CFG.base.default_inference_steps,
        }

        async_result = enqueue_generation(task_kwargs)

        try:
            images_meta: List[dict] = async_result.get(timeout=900)
            if not images_meta:
                raise RuntimeError("empty results from generator")
        except Exception as exc:  # pragma: no cover - defensive
            db.rollback()
            _LOG.exception("Generation task failed", exc_info=exc)
            raise HTTPException(status_code=502, detail="generation failed") from exc

        generated: List[GeneratedImage] = []
        for meta in images_meta:
            image = Image(
                prompt_id=prompt.id,
                variant_index=meta["variant_index"],
                file_path=meta["file_path"],
                seed=meta["seed"],
                cfg_scale=meta["cfg_scale"],
                steps=meta["steps"],
                scheduler=meta["scheduler"],
            )
            db.add(image)
            db.flush()
            generated.append(
                GeneratedImage(
                    image_id=image.id,
                    file_path=image.file_path,
                    variant_index=image.variant_index,
                    seed=image.seed,
                    cfg_scale=image.cfg_scale,
                    steps=image.steps,
                    scheduler=image.scheduler,
                )
            )

        db.commit()
        return GenerateResponse(prompt_id=prompt.id, images=generated)

    @app.post("/feedback", response_model=FeedbackResponse)
    def submit_feedback(
        payload: FeedbackRequest, db: Session = Depends(get_db)
    ) -> FeedbackResponse:
        prompt = db.get(Prompt, payload.prompt_id)
        if prompt is None:
            raise HTTPException(status_code=404, detail="prompt not found")

        winner = db.get(Image, payload.winner_image_id)
        if winner is None:
            raise HTTPException(status_code=404, detail="winner image not found")

        loser_ids = set(payload.loser_image_ids)
        if winner.id in loser_ids:
            raise HTTPException(status_code=400, detail="winner cannot be loser")

        losers = db.execute(
            select(Image).where(Image.id.in_(list(loser_ids)))
        ).scalars().all()
        if len(losers) != len(loser_ids):
            raise HTTPException(status_code=400, detail="one or more loser images missing")

        for loser in losers:
            preference = Preference(
                prompt_id=prompt.id,
                winner_image_id=winner.id,
                loser_image_id=loser.id,
            )
            db.add(preference)

        db.commit()
        return FeedbackResponse(preferences_added=len(losers))

    @app.get("/health", response_model=HealthResponse)
    def healthcheck() -> HealthResponse:
        return HealthResponse()

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=_CFG.base.api_host,
        port=_CFG.base.api_port,
        reload=False,
    )
