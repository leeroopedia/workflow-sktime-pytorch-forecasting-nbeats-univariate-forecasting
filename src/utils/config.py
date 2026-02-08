"""
Configuration loading utilities.

Reads YAML config files and provides typed access to parameters.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to a YAML configuration file.

    Returns:
        Dictionary of configuration parameters.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file is not valid YAML.

    Example:
        >>> cfg = load_config("config/default.yaml")
        >>> cfg["model"]["learning_rate"]
        0.03
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded configuration from %s", config_path)
    return config
