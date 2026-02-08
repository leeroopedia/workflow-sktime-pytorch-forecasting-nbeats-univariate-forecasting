# N-BEATS Univariate Time Series Forecasting

> Train an N-BEATS deep learning model for univariate time series forecasting with interpretable trend-seasonal decomposition using PyTorch Forecasting.

## Overview

### What is this?

This workflow trains an [N-BEATS](https://arxiv.org/abs/1905.10437) (Neural Basis Expansion Analysis for Interpretable Time Series Forecasting) model for point forecasting on univariate time series. It takes a single variable over time and learns to predict future values by decomposing the signal into trend and seasonal components using structured basis functions.

### Why use this?

N-BEATS provides a strong deep learning baseline for univariate forecasting that is both accurate and interpretable. Unlike black-box models, the interpretable variant explicitly separates trend from seasonality, making it easier to understand what the model has learned. N-BEATS won the M4 competition (as an ensemble) and consistently ranks among the top methods for pure univariate forecasting — without requiring any external features or covariates.

### When to use this?

Use this workflow when:

- You have univariate time series data (a single target variable, no external features)
- You want a strong baseline model that outperforms classical methods
- Interpretability matters — you want to see the trend/seasonal decomposition
- You're benchmarking forecasting approaches or participating in competitions

**Example use cases:**

- Forecasting daily/weekly sales for a product based solely on historical sales
- Predicting energy demand from historical consumption patterns
- Benchmarking against statistical methods (ARIMA, ETS) on univariate datasets
- Generating point forecasts for inventory planning

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ (CPU or GPU)
- ~2 GB RAM for the default synthetic dataset

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-sktime-pytorch-forecasting-nbeats-univariate-forecasting.git
cd workflow-sktime-pytorch-forecasting-nbeats-univariate-forecasting
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with default configuration (synthetic data, 100 series, 400 timesteps)
python scripts/train.py

# Train with a custom config file
python scripts/train.py --config config/default.yaml

# Override specific parameters via CLI
python scripts/train.py --epochs 50 --lr 0.01 --batch-size 64
```

---

## Project Structure

```
workflow-sktime-pytorch-forecasting-nbeats-univariate-forecasting/
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── generate.py           # Synthetic AR data generation
│   │   └── dataset.py            # TimeSeriesDataSet construction
│   ├── models/
│   │   ├── __init__.py
│   │   └── nbeats.py             # N-BEATS model builder
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Trainer config and training loop
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML config loader
└── scripts/
    ├── train.py                  # Main training entry point
    └── evaluate.py               # Evaluation with a saved checkpoint
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: data handling, model definition, training orchestration, and utilities. The `scripts/` directory provides clear entry points, while `config/` externalizes hyperparameters for easy experimentation. Each module has a single concern, making it straightforward to swap out the data source or adjust model architecture independently.

---

## Configuration

All hyperparameters are defined in `config/default.yaml` and can be overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.n_series` | Number of synthetic time series | `100` |
| `data.timesteps` | Length of each time series | `400` |
| `data.seasonality` | Seasonal frequency (normalized) | `10.0` |
| `dataset.context_length` | Lookback window (encoder length) | `150` |
| `dataset.prediction_length` | Forecast horizon (decoder length) | `20` |
| `dataset.batch_size` | Samples per training batch | `128` |
| `model.learning_rate` | Optimizer learning rate | `0.03` |
| `model.weight_decay` | L2 regularization | `0.01` |
| `model.stack_types` | Block types: trend, seasonality, generic | `["trend", "seasonality"]` |
| `trainer.max_epochs` | Maximum training epochs | `100` |
| `trainer.gradient_clip_val` | Gradient clipping threshold | `0.1` |
| `early_stopping.patience` | Epochs before early stopping | `10` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow executes five steps in sequence:

1. **Data Preparation** — Generates synthetic autoregressive time series with trend and seasonal components using `pytorch_forecasting.data.examples.generate_ar_data`. Each series has configurable length, seasonality, and noise.

2. **TimeSeriesDataSet Construction** — Wraps the data in a `TimeSeriesDataSet` configured for N-BEATS: univariate target only, fixed encoder/decoder lengths, no covariates, no relative time index.

3. **DataLoader Creation** — Splits into training and validation sets by time cutoff (last `prediction_length` steps), creates PyTorch DataLoaders.

4. **Model & Trainer Configuration** — Instantiates the N-BEATS model via `NBeats.from_dataset()` (which auto-derives context/prediction lengths) and configures a PyTorch Lightning Trainer with early stopping and gradient clipping.

5. **Training** — Runs `trainer.fit()`. The model learns trend and seasonal basis expansion coefficients through residual stacking. Early stopping halts training when validation loss stops improving.

### Using Your Own Data

To use your own dataset instead of synthetic data, prepare a `pandas.DataFrame` with these columns:

| Column | Type | Description |
|--------|------|-------------|
| `series` | int/str | Identifier for each independent time series |
| `time_idx` | int | Integer time index (must be contiguous per series) |
| `value` | float | The target variable to forecast |

Then modify `scripts/train.py` to load your data instead of calling `generate_synthetic_data()`.

### CLI Flags

```
python scripts/train.py --help

Options:
  --config PATH          Path to YAML config file
  --epochs INT           Override max training epochs
  --lr FLOAT             Override learning rate
  --batch-size INT       Override batch size
  --accelerator STR      Device: auto, cpu, gpu, tpu
  --context-length INT   Override lookback window length
  --prediction-length INT Override forecast horizon
```

### Evaluating a Checkpoint

After training, evaluate the best checkpoint:

```bash
python scripts/evaluate.py --checkpoint lightning_logs/version_0/checkpoints/best.ckpt
```

---

## References

- **N-BEATS paper**: [Neural basis expansion analysis for interpretable time series forecasting](https://arxiv.org/abs/1905.10437) (Oreshkin et al., 2019)
- **PyTorch Forecasting**: [Documentation](https://pytorch-forecasting.readthedocs.io) | [GitHub](https://github.com/sktime/pytorch-forecasting)
- **M4 Competition**: [Results](https://www.sciencedirect.com/science/article/pii/S0169207019301128)

---

## License

This project is provided under the MIT License.
