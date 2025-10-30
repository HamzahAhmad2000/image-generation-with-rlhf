"""Train the reward model using CLIP features and Bradley-Terry loss."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import open_clip

from core.logger import get_logger
from core.paths import Paths
from training.dataset import PreferenceTripletDataset

_LOG = get_logger(__name__)
_PATHS = Paths.default()


class BradleyTerryLoss(nn.Module):
    def forward(self, winner_scores: torch.Tensor, loser_scores: torch.Tensor) -> torch.Tensor:
        logits = winner_scores - loser_scores
        target = torch.ones_like(logits)
        return nn.functional.binary_cross_entropy_with_logits(logits, target)


class PreferencePairDataset(Dataset):
    """Lazily loads images on the fly to avoid memory blow-up."""

    def __init__(self, triplets: PreferenceTripletDataset):
        self.triplets = triplets

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, idx: int):
        row = self.triplets[idx]
        return row.prompt_text, Path(row.winner_path), Path(row.loser_path)


def collate_batch(
    batch, preprocess, tokenizer, device
):  # type: ignore[override]
    prompts, winner_paths, loser_paths = zip(*batch)
    winners = torch.stack([preprocess(Image.open(path).convert("RGB")) for path in winner_paths])
    losers = torch.stack([preprocess(Image.open(path).convert("RGB")) for path in loser_paths])
    tokens = tokenizer(list(prompts))
    return (
        tokens.to(device),
        winners.to(device),
        losers.to(device),
    )


class RewardHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.Linear(512, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def _build_dataloaders(triplets: PreferenceTripletDataset, preprocess, tokenizer, device, batch_size: int):
    dataset = PreferencePairDataset(triplets)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=device.startswith("cuda"),
        collate_fn=lambda batch: collate_batch(batch, preprocess, tokenizer, device),
    )


def train_reward_model(
    *,
    batch_size: int,
    epochs: int,
    lr: float,
    finetune_clip: bool,
    triplets: PreferenceTripletDataset,
    device: str,
) -> dict:
    device_type = torch.device(device if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    model = model.to(device_type)
    if not finetune_clip:
        for param in model.parameters():
            param.requires_grad_(False)

    reward_head = RewardHead(model.visual.output_dim + model.text_projection.shape[1]).to(device_type)
    optim_params = list(reward_head.parameters()) + (
        list(model.parameters()) if finetune_clip else []
    )
    optimiser = torch.optim.AdamW(optim_params, lr=lr, weight_decay=0.01)
    loss_fn = BradleyTerryLoss()

    dataloader = _build_dataloaders(triplets, preprocess, tokenizer, str(device_type), batch_size)

    model.train(mode=finetune_clip)
    reward_head.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        for tokens, winners, losers in dataloader:
            with torch.set_grad_enabled(finetune_clip):
                text_features = model.encode_text(tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            winner_features = model.encode_image(winners)
            winner_features = winner_features / winner_features.norm(dim=-1, keepdim=True)
            loser_features = model.encode_image(losers)
            loser_features = loser_features / loser_features.norm(dim=-1, keepdim=True)

            winner_concat = torch.cat([winner_features, text_features], dim=-1)
            loser_concat = torch.cat([loser_features, text_features], dim=-1)

            winner_scores = reward_head(winner_concat)
            loser_scores = reward_head(loser_concat)
            loss = loss_fn(winner_scores, loser_scores)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            epoch_loss += loss.item() * tokens.shape[0]

        avg_loss = epoch_loss / len(triplets)
        _LOG.info("Reward epoch complete", extra={"epoch": epoch + 1, "loss": avg_loss})

    model.eval()
    reward_head.eval()
    return {
        "reward_state_dict": reward_head.state_dict(),
        "clip_state_dict": model.state_dict() if finetune_clip else None,
        "finetune_clip": finetune_clip,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the reward model from preference data")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--finetune-clip", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--input-json",
        type=Path,
        help="Optional path to a JSON export of preferences. Overrides database loading.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_PATHS.reward_ckpt,
        help="Path to store the trained reward checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.input_json:
        triplets = PreferenceTripletDataset.from_json(args.input_json)
    else:
        triplets = PreferenceTripletDataset.from_database()

    artefact = train_reward_model(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        finetune_clip=args.finetune_clip,
        triplets=triplets,
        device=args.device,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artefact, args.output)
    _LOG.info("Reward checkpoint saved", extra={"path": str(args.output)})


if __name__ == "__main__":  # pragma: no cover
    main()
