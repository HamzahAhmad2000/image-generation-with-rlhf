"""Reward model scoring for reranking generated images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import torch
import open_clip
from PIL import Image

from core.logger import get_logger

_LOG = get_logger(__name__)


@dataclass
class RewardScorer:
    model: torch.nn.Module
    preprocess: torch.nn.Module
    tokenizer
    head: torch.nn.Module | None
    device: torch.device

    @classmethod
    def load(cls, checkpoint: Path, device: str) -> "RewardScorer | None":
        torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="openai"
            )
            tokenizer = open_clip.get_tokenizer("ViT-B-32")
        except Exception as exc:  # pragma: no cover - defensive
            _LOG.error("Failed to load CLIP backbone", exc_info=exc)
            return None

        model = model.to(torch_device)
        model.eval()

        head = None
        if checkpoint.exists():
            _LOG.info("Loading reward head", extra={"checkpoint": str(checkpoint)})
            state = torch.load(checkpoint, map_location=torch_device)
            reward_state = state.get("reward_state_dict")
            if reward_state:
                dim = model.visual.output_dim + model.text_projection.shape[1]
                head = torch.nn.Sequential(
                    torch.nn.Linear(dim, 512),
                    torch.nn.GELU(),
                    torch.nn.Linear(512, 1),
                ).to(torch_device)
                head.load_state_dict(reward_state, strict=False)
                head.eval()
        else:
            _LOG.warning("Reward checkpoint not found", extra={"path": str(checkpoint)})

        return cls(model=model, preprocess=preprocess, tokenizer=tokenizer, head=head, device=torch_device)

    @torch.inference_mode()
    def score(self, prompt: str, image_paths: Iterable[Path | str]) -> List[float]:
        tokens = self.tokenizer([prompt]).to(self.device)
        text_features = self.model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        scores: List[float] = []
        for path in image_paths:
            img = Image.open(path).convert("RGB")
            tensor = self.preprocess(img).unsqueeze(0).to(self.device)
            image_features = self.model.encode_image(tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            if self.head is not None:
                concat = torch.cat([image_features, text_features], dim=-1)
                reward = self.head(concat).squeeze().float().item()
                scores.append(reward)
            else:
                sim = (image_features @ text_features.T).squeeze().float().item()
                scores.append(sim)
        return scores


__all__ = ["RewardScorer"]
