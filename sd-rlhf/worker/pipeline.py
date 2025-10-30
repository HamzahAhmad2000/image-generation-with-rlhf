"""Stable Diffusion inference pipeline used by Celery workers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
)

from core.logger import get_logger
from core.paths import Paths
from core.utils import ensure_rng_seed
from .config import get_config
from .reward import RewardScorer

_LOG = get_logger(__name__)
_CFG = get_config()
_PATHS = Paths.default()

_PIPELINE: StableDiffusionPipeline | None = None
_SCORER: RewardScorer | None = None


def _build_scheduler(pipe: StableDiffusionPipeline, name: str) -> None:
    sched_name = name.lower()
    if sched_name in {"ddim", "ddimscheduler"}:
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    elif sched_name in {"dpm++", "dpmpp", "dpm", "dpmsolver"}:
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    else:
        _LOG.warning("Unknown scheduler '%s', defaulting to DDIM", name)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)


def _load_pipeline() -> StableDiffusionPipeline:
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    model_id = _CFG.base.model_id
    device = _CFG.device
    torch_dtype = torch.float16 if device.startswith("cuda") else torch.float32

    _LOG.info("Loading Stable Diffusion pipeline", extra={"model_id": model_id, "device": device})
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        safety_checker=None,
    )

    if device.startswith("cuda") and torch.cuda.is_available():
        pipe = pipe.to(device)
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:  # pragma: no cover - optional optimisation
            _LOG.warning("xformers attention could not be enabled")
    else:
        pipe = pipe.to(device)

    lora_dir = _PATHS.lora
    if lora_dir.exists() and any(lora_dir.iterdir()):
        _LOG.info("Loading LoRA weights", extra={"path": str(lora_dir)})
        pipe.load_lora_weights(lora_dir)
        try:
            pipe.fuse_lora()
        except AttributeError:
            _LOG.debug("Diffusers version without fuse_lora; continuing")

    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    _PIPELINE = pipe
    return pipe


def _load_reward() -> RewardScorer | None:
    global _SCORER
    if _SCORER is None and _CFG.base.enable_reward_rerank:
        _SCORER = RewardScorer.load(_PATHS.reward_ckpt, _CFG.device)
        if _SCORER:
            _LOG.info("Reward reranker initialised")
        else:
            _LOG.info("Reward reranker unavailable; continuing without it")
    return _SCORER


def _save_image(prompt_id: int, variant_index: int, image, seed: int) -> str:
    _PATHS.images.mkdir(parents=True, exist_ok=True)
    file_name = f"prompt{prompt_id:08d}_v{variant_index}_s{seed}.png"
    file_path = _PATHS.images / file_name
    image.save(file_path)
    return str(file_path.resolve())


@torch.inference_mode()
def generate_variants(
    *,
    prompt_id: int,
    prompt: str,
    num_images: int,
    scheduler: str,
    guidance_scale: float,
    steps: int,
    seed: int | None = None,
) -> List[Dict[str, object]]:
    """Generate diffusion images and return metadata for persistence."""

    pipe = _load_pipeline()
    _build_scheduler(pipe, scheduler)
    scorer = _load_reward()

    base_seed = ensure_rng_seed(seed)
    seeds = [base_seed + idx for idx in range(num_images)]
    results: List[Dict[str, object]] = []
    candidate_paths: List[str] = []

    for variant_index, seed_value in enumerate(seeds):
        generator = torch.Generator(device=_CFG.device)
        generator.manual_seed(seed_value)
        output = pipe(
            prompt=prompt,
            guidance_scale=guidance_scale,
            num_inference_steps=steps,
            generator=generator,
        )
        image = output.images[0]
        file_path = _save_image(prompt_id, variant_index, image, seed_value)
        candidate_paths.append(file_path)
        results.append(
            {
                "variant_index": variant_index,
                "file_path": file_path,
                "seed": seed_value,
                "cfg_scale": guidance_scale,
                "steps": steps,
                "scheduler": scheduler,
            }
        )

    if scorer is not None:
        scores = scorer.score(prompt, candidate_paths)
        order = sorted(range(len(results)), key=lambda idx: scores[idx], reverse=True)
        results = [results[idx] for idx in order]

    return results


__all__ = ["generate_variants"]
