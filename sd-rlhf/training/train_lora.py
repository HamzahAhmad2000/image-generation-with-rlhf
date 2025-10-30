"""Reward-weighted LoRA fine-tuning for Stable Diffusion."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from diffusers import DDPMScheduler, StableDiffusionPipeline
from peft import LoraConfig, get_peft_model

from core.config import load_config
from core.logger import get_logger
from core.paths import Paths
from training.dataset import PreferenceTripletDataset
from worker.reward import RewardScorer

_LOG = get_logger(__name__)
_CFG = load_config()
_PATHS = Paths.default()


class RewardWeightedDataset(Dataset):
    def __init__(
        self,
        triplets: PreferenceTripletDataset,
        scorer: RewardScorer | None,
        winner_weight: float = 2.0,
    ) -> None:
        self.transform = transforms.Compose(
            [
                transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        self.examples: List[Tuple[str, Path, float]] = []
        for row in triplets:
            if scorer:
                scores = scorer.score(row.prompt_text, [row.winner_path, row.loser_path])
                winner_score, loser_score = scores[0], scores[1]
            else:
                winner_score, loser_score = 1.0, 0.5
            self.examples.append(
                (row.prompt_text, Path(row.winner_path), max(winner_score, 0.1) * winner_weight)
            )
            self.examples.append(
                (row.prompt_text, Path(row.loser_path), max(loser_score, 0.1))
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        prompt, path, weight = self.examples[idx]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        return prompt, tensor, torch.tensor(weight, dtype=torch.float32)


def build_dataloader(dataset: RewardWeightedDataset, batch_size: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=device.type == "cuda",
    )


def prepare_pipeline(device: torch.device, rank: int, dropout: float) -> StableDiffusionPipeline:
    pipe = StableDiffusionPipeline.from_pretrained(
        _CFG.model_id,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        safety_checker=None,
    )
    pipe.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    if device.type == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:  # pragma: no cover - optimisation best effort
            _LOG.warning("xformers memory efficient attention unavailable")

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=dropout,
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    pipe.unet = get_peft_model(pipe.unet, lora_config)
    return pipe


def train_lora(
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    rank: int,
    dropout: float,
    device: str,
    triplets: PreferenceTripletDataset,
    export_dir: Path,
) -> None:
    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
    scorer = RewardScorer.load(_PATHS.reward_ckpt, device)
    dataset = RewardWeightedDataset(triplets, scorer)
    dataloader = build_dataloader(dataset, batch_size, torch_device)

    pipe = prepare_pipeline(torch_device, rank, dropout)
    unet = pipe.unet
    vae = pipe.vae
    text_encoder = pipe.text_encoder
    tokenizer = pipe.tokenizer

    optimiser = torch.optim.AdamW(unet.parameters(), lr=lr)
    scaler = GradScaler(enabled=torch_device.type == "cuda")
    scheduler = pipe.scheduler

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    for epoch in range(epochs):
        epoch_loss = 0.0
        for prompts, images, weights in dataloader:
            images = images.to(torch_device, dtype=torch.float16 if torch_device.type == "cuda" else torch.float32)
            weights = weights.to(torch_device)

            with torch.no_grad():
                latents = vae.encode(images).latent_dist.sample() * 0.18215
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=torch_device,
                dtype=torch.long,
            )
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            tokenised = tokenizer(
                list(prompts),
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            encoder_hidden_states = text_encoder(tokenised.input_ids.to(torch_device))[0]

            with autocast(device_type=torch_device.type, enabled=torch_device.type == "cuda"):
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample
                loss_per_sample = ((model_pred - noise) ** 2).mean(dim=(1, 2, 3))
                weighted_loss = (loss_per_sample * weights).mean()

            optimiser.zero_grad()
            scaler.scale(weighted_loss).backward()
            scaler.step(optimiser)
            scaler.update()

            epoch_loss += weighted_loss.item() * images.size(0)

        avg_loss = epoch_loss / len(dataset)
        _LOG.info(
            "LoRA epoch complete",
            extra={"epoch": epoch + 1, "loss": avg_loss, "batches": len(dataloader)},
        )

    export_dir.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(export_dir)
    _LOG.info("LoRA weights saved", extra={"path": str(export_dir)})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reward-weighted LoRA fine-tuning")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--input-json",
        type=Path,
        help="Optional path to preference JSON export instead of database.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PATHS.lora,
        help="Directory to store LoRA checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_json:
        triplets = PreferenceTripletDataset.from_json(args.input_json)
    else:
        triplets = PreferenceTripletDataset.from_database()

    train_lora(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        rank=args.rank,
        dropout=args.dropout,
        device=args.device,
        triplets=triplets,
        export_dir=args.output_dir,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
