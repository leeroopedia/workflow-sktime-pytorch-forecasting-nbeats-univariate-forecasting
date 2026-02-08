#!/usr/bin/env python3
"""
Train an N-BEATS model for univariate time series forecasting.

This is the main entry point for the workflow. It generates (or loads)
synthetic autoregressive data, constructs TimeSeriesDataSets, builds
an N-BEATS model with trend/seasonal decomposition, and trains it
using PyTorch Lightning.

Usage:
    python scripts/train.py
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --epochs 50 --lr 0.01
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import build_datasets, create_dataloaders
from src.data.generate import generate_synthetic_data
from src.models.nbeats import build_nbeats_model
from src.training.trainer import build_trainer, train_model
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
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override max training epochs from config",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate from config",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size from config",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        default=None,
        choices=["auto", "cpu", "gpu", "tpu"],
        help="Override accelerator from config",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="Override encoder/context length from config",
    )
    parser.add_argument(
        "--prediction-length",
        type=int,
        default=None,
        help="Override forecast horizon from config",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # --- Load configuration ---
    config_path = args.config or str(
        Path(__file__).resolve().parent.parent / "config" / "default.yaml"
    )
    cfg = load_config(config_path)

    # Apply CLI overrides
    data_cfg = cfg["data"]
    dataset_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    trainer_cfg = cfg["trainer"]
    es_cfg = cfg["early_stopping"]

    if args.epochs is not None:
        trainer_cfg["max_epochs"] = args.epochs
    if args.lr is not None:
        model_cfg["learning_rate"] = args.lr
    if args.batch_size is not None:
        dataset_cfg["batch_size"] = args.batch_size
    if args.accelerator is not None:
        trainer_cfg["accelerator"] = args.accelerator
    if args.context_length is not None:
        dataset_cfg["context_length"] = args.context_length
    if args.prediction_length is not None:
        dataset_cfg["prediction_length"] = args.prediction_length

    logger.info("=" * 60)
    logger.info("N-BEATS Univariate Forecasting")
    logger.info("=" * 60)

    # --- Step 1: Data Preparation ---
    logger.info("Step 1/5: Generating synthetic data...")
    data = generate_synthetic_data(
        n_series=data_cfg["n_series"],
        timesteps=data_cfg["timesteps"],
        seasonality=data_cfg["seasonality"],
        noise=data_cfg["noise"],
        seed=data_cfg["seed"],
    )

    # --- Step 2: Dataset Construction ---
    logger.info("Step 2/5: Building TimeSeriesDataSets...")
    training_ds, validation_ds, cutoff = build_datasets(
        data,
        context_length=dataset_cfg["context_length"],
        prediction_length=dataset_cfg["prediction_length"],
    )

    # --- Step 3: DataLoader Creation ---
    logger.info("Step 3/5: Creating DataLoaders...")
    train_dl, val_dl = create_dataloaders(
        training_ds,
        validation_ds,
        batch_size=dataset_cfg["batch_size"],
        num_workers=dataset_cfg["num_workers"],
    )

    # --- Step 4: Model & Trainer Configuration ---
    logger.info("Step 4/5: Configuring model and trainer...")
    model = build_nbeats_model(
        training_ds,
        learning_rate=model_cfg["learning_rate"],
        weight_decay=model_cfg["weight_decay"],
        dropout=model_cfg["dropout"],
        stack_types=model_cfg.get("stack_types"),
        backcast_loss_ratio=model_cfg["backcast_loss_ratio"],
    )

    trainer = build_trainer(
        max_epochs=trainer_cfg["max_epochs"],
        gradient_clip_val=trainer_cfg["gradient_clip_val"],
        limit_train_batches=trainer_cfg["limit_train_batches"],
        accelerator=trainer_cfg["accelerator"],
        early_stopping_monitor=es_cfg["monitor"],
        early_stopping_patience=es_cfg["patience"],
        early_stopping_min_delta=es_cfg["min_delta"],
        early_stopping_mode=es_cfg["mode"],
    )

    # --- Step 5: Training ---
    logger.info("Step 5/5: Training the model...")
    train_model(trainer, model, train_dl, val_dl)

    logger.info("=" * 60)
    logger.info("Workflow complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
