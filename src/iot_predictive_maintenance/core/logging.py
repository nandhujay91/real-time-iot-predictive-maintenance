"""Centralised logging configuration for the application."""

import logging
import logging.config
from pathlib import Path
from typing import Any

DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_LOG_DIRECTORY = Path("logs")


def setup_logging(
    log_level: str = DEFAULT_LOG_LEVEL,
    log_directory: Path = DEFAULT_LOG_DIRECTORY,
) -> None:
    """Configure console and rotating file logging."""

    log_directory.mkdir(parents=True, exist_ok=True)

    normalized_level = log_level.upper()

    if normalized_level not in logging.getLevelNamesMapping():
        raise ValueError(f"Invalid logging level: {log_level}")

    config: dict[str, Any] = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": ("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": normalized_level,
                "formatter": "standard",
                "stream": "ext://sys.stdout",
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": normalized_level,
                "formatter": "standard",
                "filename": str(log_directory / "application.log"),
                "maxBytes": 10 * 1024 * 1024,
                "backupCount": 5,
                "encoding": "utf-8",
            },
        },
        "root": {
            "level": normalized_level,
            "handlers": ["console", "file"],
        },
    }

    logging.config.dictConfig(config)


def get_logger(name: str) -> logging.Logger:
    """Return a named application logger."""
    return logging.getLogger(name)
