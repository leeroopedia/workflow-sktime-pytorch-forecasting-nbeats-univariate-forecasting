"""
N-BEATS model construction.

Wraps the pytorch_forecasting NBeats class with configuration-driven
instantiation via ``from_dataset``.
"""

import logging
from typing import List, Optional

from pytorch_forecasting import NBeats, TimeSeriesDataSet

logger = logging.getLogger(__name__)


def build_nbeats_model(
    dataset: TimeSeriesDataSet,
    learning_rate: float = 3e-2,
    weight_decay: float = 1e-2,
    dropout: float = 0.1,
    stack_types: Optional[List[str]] = None,
    backcast_loss_ratio: float = 0.0,
) -> NBeats:
    """Build an N-BEATS model from a training dataset.

    Uses ``NBeats.from_dataset`` to automatically derive the context
    length and prediction length from the dataset configuration.

    Args:
        dataset: Training TimeSeriesDataSet with fixed encoder/decoder
            lengths and univariate target.
        learning_rate: Optimizer learning rate.
        weight_decay: L2 regularization coefficient.
        dropout: Dropout probability in fully-connected layers.
        stack_types: List of stack types. Defaults to
            ``["trend", "seasonality"]`` (interpretable mode).
        backcast_loss_ratio: Weight of backcast loss relative to
            forecast loss. 0.0 disables backcast loss.

    Returns:
        Configured NBeats model instance.

    Example:
        >>> model = build_nbeats_model(training_dataset, learning_rate=0.03)
        >>> print(f"Parameters: {model.size()/1e3:.1f}k")
    """
    kwargs = dict(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        dropout=dropout,
        backcast_loss_ratio=backcast_loss_ratio,
        log_interval=10,
        log_val_interval=1,
        log_gradient_flow=False,
    )
    if stack_types is not None:
        kwargs["stack_types"] = stack_types

    model = NBeats.from_dataset(dataset, **kwargs)

    logger.info(
        "N-BEATS model built: %.1fk parameters, stacks=%s",
        model.size() / 1e3,
        model.hparams.stack_types,
    )
    return model
