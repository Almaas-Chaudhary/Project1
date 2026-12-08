# logging.debug("This is a debug message")
# logging.info("This is an info message")
# logging.warning("This is a warning message")
# logging.error("This is an error message")
# logging.critical("This is a critical message")

import logging
import sys

from backend.app.core.config import get_settings


def setup_logging() -> None:
    """
    Configure application-wide logging using settings.
    """

    settings = get_settings()

    # Resolve and validate log level
    log_level_name = settings.LOG_LEVEL.upper()
    log_level = getattr(logging, log_level_name, None)

    if not isinstance(log_level, int):
        raise ValueError(f"Invalid logging level: {settings.LOG_LEVEL}")

    # Define log format
    log_format = (
        "%(asctime)s | %(levelname)-8s | "
        "%(name)s:%(lineno)d | %(message)s"
    )

    date_format = "%Y-%m-%d %H:%M:%S"

    formatter = logging.Formatter(
        fmt=log_format,
        datefmt=date_format
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Prevent duplicate handlers
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)

    # Configure Uvicorn loggers
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(logger_name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.setLevel(log_level)
        uvicorn_logger.propagate = True
