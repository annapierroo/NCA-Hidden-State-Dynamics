from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from latent_nca.data.device import get_device, seed_everything
from latent_nca.data.images import load_distill_target
from latent_nca.models import GrowingNCA
from latent_nca.training.growing import (
    TrainingConfig,
    save_training_metadata,
    train_growing,
    train_persistent,
)

MORPHOLOGIES = ("gecko", "butterfly", "spider", "planaria")
OUTPUT_FILES = ("model.pt", "loss.txt", "training_metadata.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one Growing NCA per morphology.")
    parser.add_argument("--config", default="configs/growing.yaml")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--output-dir", help="Checkpoint folder (default: checkpoints/<mode>, from the config)."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=f"Replace existing output files ({', '.join(OUTPUT_FILES)}).",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--morphologies",
        nargs="+",
        choices=MORPHOLOGIES,
        default=MORPHOLOGIES,
        help="Morphologies to train (default: all).",
    )
    args = parser.parse_args()

    settings = yaml.safe_load(Path(args.config).read_text())
    device = get_device(args.device)
    seed_everything(args.seed)
    config = TrainingConfig(
        **{key: settings[key] for key in TrainingConfig.__dataclass_fields__ if key in settings}
    )
    output_dir = Path(args.output_dir or f"checkpoints/{config.mode}")
    destinations = [
        output_dir / morphology / name for morphology in args.morphologies for name in OUTPUT_FILES
    ]
    existing = [path for path in destinations if path.exists()]
    if existing and not args.overwrite:
        parser.error(
            "these files already exist; pass --overwrite to replace them:\n"
            + "\n".join(f"  {path}" for path in existing)
        )

    channels = settings.get("channels", 16)
    hidden_size = settings.get("hidden_size", 128)
    target_size = settings.get("target_size", 40)
    padding = settings.get("target_padding", 16)
    for morphology in args.morphologies:
        target_path = Path(args.data_dir) / f"{morphology}.png"
        target = load_distill_target(target_path, size=target_size, padding=padding, device=device)
        model = GrowingNCA(
            channels=channels,
            hidden_size=hidden_size,
            fire_rate=settings.get("update_probability", 0.5),
        ).to(device)
        trainer = train_persistent if config.mode == "persistent" else train_growing
        checkpoint_path = output_dir / morphology / "model.pt"
        # An interrupted training must not leave metadata that describe other weights.
        checkpoint_path.with_name("training_metadata.json").unlink(missing_ok=True)
        trainer(model, target, config, checkpoint_path, checkpoint_path.with_name("loss.txt"))
        save_training_metadata(
            checkpoint_path,
            config,
            seed=args.seed,
            device=device,
            target_path=target_path,
            channels=channels,
            hidden_size=hidden_size,
            target_size=target_size,
            padding=padding,
        )
        print(f"finished {morphology} on {device}")


if __name__ == "__main__":
    main()
