"""
Centralized logging configuration using Loguru.
"""
import sys
from loguru import logger


def setup_logging(debug: bool = False):
    logger.remove()

    level = "DEBUG" if debug else "INFO"
    fmt = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )

    logger.add(sys.stderr, format=fmt, level=level, colorize=True)
    logger.add(
        "logs/rag_chatbot.log",
        format=fmt,
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        compression="gz",
    )

    return logger
