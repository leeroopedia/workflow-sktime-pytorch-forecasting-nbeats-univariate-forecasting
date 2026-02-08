"""
PyTorch Lightning Trainer configuration and training loop.

Configures the Trainer with early stopping, gradient clipping, and
automatic accelerator selection, then runs the training loop.
"""

import logging

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from pytorch_forecasting import NBeats
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def build_trainer(
    max_epochs: int = 100,
    gradient_clip_val: float = 0.1,
    limit_train_batches: int = 15,
    accelerator: str = "auto",
    early_stopping_monitor: str = "val_loss",
    early_stopping_patience: int = 10,
    early_stopping_min_delta: float = 1e-4,
    early_stopping_mode: str = "min",
) -> pl.Trainer:
    """Build a configured PyTorch Lightning Trainer.

    Args:
        max_epochs: Maximum number of training epochs.
        gradient_clip_val: Gradient norm clipping threshold.
        limit_train_batches: Number of training batches per epoch.
            Useful for fast iteration on large datasets.
        accelerator: Device accelerator ("auto", "cpu", "gpu", "tpu").
        early_stopping_monitor: Metric to monitor for early stopping.
        early_stopping_patience: Epochs without improvement before stopping.
        early_stopping_min_delta: Minimum change to qualify as improvement.
        early_stopping_mode: "min" for loss, "max" for accuracy-like metrics.

    Returns:
        Configured ``pl.Trainer`` instance.
    """
    early_stop_callback = EarlyStopping(
        monitor=early_stopping_monitor,
        min_delta=early_stopping_min_delta,
        patience=early_stopping_patience,
        verbose=False,
        mode=early_stopping_mode,
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        gradient_clip_val=gradient_clip_val,
        callbacks=[early_stop_callback],
        limit_train_batches=limit_train_batches,
    )

    logger.info(
        "Trainer configured: max_epochs=%d, accelerator=%s, grad_clip=%.2f",
        max_epochs,
        accelerator,
        gradient_clip_val,
    )
    return trainer


def train_model(
    trainer: pl.Trainer,
    model: NBeats,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
) -> None:
    """Run the N-BEATS training loop.

    Args:
        trainer: Configured PyTorch Lightning Trainer.
        model: N-BEATS model instance.
        train_dataloader: Training data loader.
        val_dataloader: Validation data loader.
    """
    logger.info("Starting training...")
    trainer.fit(
        model,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )
    logger.info("Training completed. Best model score: %s", trainer.callback_metrics.get("val_loss"))
