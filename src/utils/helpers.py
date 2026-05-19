import logging
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv


def load_config(path: str = "config/config.yaml") -> dict:
    """
    Load YAML config and overlay any matching environment variables.
    Environment variables take precedence so that .env overrides work
    without touching the committed config file.
    """
    load_dotenv()

    with open(path) as f:
        cfg = yaml.safe_load(f)

    # Allow env overrides for the most commonly changed values
    if os.getenv("OLLAMA_BASE_URL"):
        cfg["ollama"]["base_url"] = os.environ["OLLAMA_BASE_URL"]
    if os.getenv("OLLAMA_MODEL"):
        cfg["ollama"]["model"] = os.environ["OLLAMA_MODEL"]
    if os.getenv("AUTOGEN_WORK_DIR"):
        cfg["analysis"]["work_dir"] = os.environ["AUTOGEN_WORK_DIR"]
    if os.getenv("OUTPUT_DIR"):
        cfg["analysis"]["output_dir"] = os.environ["OUTPUT_DIR"]

    return cfg


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_dirs(cfg: dict) -> None:
    """Create work_dir and output_dir if they do not already exist."""
    Path(cfg["analysis"]["work_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["analysis"]["output_dir"]).mkdir(parents=True, exist_ok=True)
