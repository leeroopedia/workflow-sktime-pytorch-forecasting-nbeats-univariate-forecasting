#!/usr/bin/env python3
"""
Evaluate a trained N-BEATS model on validation data.

Loads the best checkpoint from a training run and generates
predictions on the validation set. Prints summary metrics.

Usage:
    python scripts/evaluate.py --checkpoint lightning_logs/version_0/checkpoints/best.ckpt
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pytorch_forecasting import NBeats

from src.data.dataset import build_datasets, create_dataloaders
from src.data.generate import generate_synthetic_data
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a trained model checkpoint (.ckpt file)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config_path = args.config or str(
        Path(__file__).resolve().parent.parent / "config" / "default.yaml"
    )
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    dataset_cfg = cfg["dataset"]

    logger.info("Loading model from checkpoint: %s", args.checkpoint)
    model = NBeats.load_from_checkpoint(args.checkpoint)

    logger.info("Regenerating data with the same seed for evaluation...")
    data = generate_synthetic_data(
        n_series=data_cfg["n_series"],
        timesteps=data_cfg["timesteps"],
        seasonality=data_cfg["seasonality"],
        noise=data_cfg["noise"],
        seed=data_cfg["seed"],
    )

    _, validation_ds, _ = build_datasets(
        data,
        context_length=dataset_cfg["context_length"],
        prediction_length=dataset_cfg["prediction_length"],
    )

    _, val_dl = create_dataloaders(
        validation_ds,
        validation_ds,
        batch_size=dataset_cfg["batch_size"],
        num_workers=dataset_cfg["num_workers"],
    )

    logger.info("Running predictions on validation set...")
    predictions = model.predict(
        val_dl,
        return_y=True,
        trainer_kwargs=dict(accelerator="auto"),
    )

    logger.info("Predictions shape: %s", predictions.output.shape)
    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
