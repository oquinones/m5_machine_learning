import logging

from src.logging_config import setup_logging


def main() -> None:
    setup_logging()
    logging.getLogger(__name__).info("Hello from m5-machine-learning!")
