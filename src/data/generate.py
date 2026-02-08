"""
Synthetic data generation for N-BEATS experimentation.

Generates autoregressive time series with trend and seasonal components
using pytorch_forecasting's built-in data generator.
"""

import logging

import pandas as pd
from pytorch_forecasting.data.examples import generate_ar_data

logger = logging.getLogger(__name__)


def generate_synthetic_data(
    n_series: int = 100,
    timesteps: int = 400,
    seasonality: float = 10.0,
    noise: float = 0.1,
    seed: int = 213,
) -> pd.DataFrame:
    """Generate synthetic autoregressive time series data.

    Creates multiple independent time series with configurable trend,
    seasonality, and noise properties. Adds a static feature column
    and a date column for reference.

    Args:
        n_series: Number of independent time series to generate.
        timesteps: Length of each series in discrete time steps.
        seasonality: Normalized seasonal frequency. The actual frequency
            is ``seasonality / timesteps``.
        noise: Standard deviation of Gaussian noise added to each series.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: ``series``, ``time_idx``, ``value``,
        ``static``, ``date``.

    Example:
        >>> df = generate_synthetic_data(n_series=10, timesteps=200)
        >>> df.shape
        (2000, 5)
    """
    logger.info(
        "Generating synthetic AR data: %d series, %d timesteps, seasonality=%.1f",
        n_series,
        timesteps,
        seasonality,
    )

    data = generate_ar_data(
        seasonality=seasonality,
        timesteps=timesteps,
        n_series=n_series,
        noise=noise,
        seed=seed,
    )

    # Add a static feature (constant across time for each series)
    data["static"] = 2
    # Add a date column for human-readable reference
    data["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(data.time_idx, "D")

    logger.info("Generated data with shape %s", data.shape)
    return data
