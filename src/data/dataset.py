"""
TimeSeriesDataSet construction for N-BEATS.

Builds minimal datasets suited for N-BEATS: univariate target only,
fixed encoder/decoder lengths, no covariates.
"""

import logging
from typing import Tuple

import pandas as pd
from torch.utils.data import DataLoader

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import NaNLabelEncoder

logger = logging.getLogger(__name__)


def build_datasets(
    data: pd.DataFrame,
    context_length: int = 150,
    prediction_length: int = 20,
) -> Tuple[TimeSeriesDataSet, TimeSeriesDataSet, int]:
    """Build training and validation TimeSeriesDataSets for N-BEATS.

    Splits data by a time cutoff (last ``prediction_length`` steps are
    reserved for validation) and constructs datasets with fixed-length
    windows and no covariate features.

    Args:
        data: DataFrame with columns ``series``, ``time_idx``, ``value``.
        context_length: Number of past timesteps the model conditions on
            (lookback / encoder length).
        prediction_length: Number of future timesteps to forecast
            (decoder length / forecast horizon).

    Returns:
        A tuple of (training_dataset, validation_dataset, training_cutoff).

    Example:
        >>> train_ds, val_ds, cutoff = build_datasets(data, 150, 20)
    """
    training_cutoff = data["time_idx"].max() - prediction_length
    logger.info(
        "Building datasets: context=%d, horizon=%d, cutoff=%d",
        context_length,
        prediction_length,
        training_cutoff,
    )

    training = TimeSeriesDataSet(
        data[lambda x: x.time_idx < training_cutoff],
        time_idx="time_idx",
        target="value",
        categorical_encoders={"series": NaNLabelEncoder().fit(data.series)},
        group_ids=["series"],
        min_encoder_length=context_length,
        max_encoder_length=context_length,
        max_prediction_length=prediction_length,
        min_prediction_length=prediction_length,
        time_varying_unknown_reals=["value"],
        randomize_length=None,
        add_relative_time_idx=False,
        add_target_scales=False,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training, data, min_prediction_idx=training_cutoff
    )

    logger.info(
        "Training dataset: %d samples, Validation dataset: %d samples",
        len(training),
        len(validation),
    )
    return training, validation, training_cutoff


def create_dataloaders(
    training: TimeSeriesDataSet,
    validation: TimeSeriesDataSet,
    batch_size: int = 128,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """Create DataLoaders from training and validation datasets.

    Args:
        training: Training TimeSeriesDataSet.
        validation: Validation TimeSeriesDataSet.
        batch_size: Number of samples per batch.
        num_workers: Number of parallel data loading workers.

    Returns:
        A tuple of (train_dataloader, val_dataloader).
    """
    train_dataloader = training.to_dataloader(
        train=True, batch_size=batch_size, num_workers=num_workers
    )
    val_dataloader = validation.to_dataloader(
        train=False, batch_size=batch_size, num_workers=num_workers
    )

    logger.info("DataLoaders created with batch_size=%d, num_workers=%d", batch_size, num_workers)
    return train_dataloader, val_dataloader
