"""Configuración del logging del proyecto.

Se llama una sola vez, al arrancar (`main()` o la primera celda de un
notebook). Los demás módulos solo necesitan `logging.getLogger(__name__)`: sus
mensajes salen por consola y se guardan en `LOG_FILE`.
"""

import logging
from logging.handlers import RotatingFileHandler

from src.config import (
    LOG_BACKUP_COUNT,
    LOG_DATE_FORMAT,
    LOG_FILE,
    LOG_FORMAT,
    LOG_LEVEL,
    LOG_MAX_BYTES,
)


def setup_logging(level: str | int = LOG_LEVEL) -> None:
    """Envía los logs a la consola y a un archivo rotativo en `logs/`.

    Se puede llamar más de una vez (por ejemplo, al re-ejecutar una celda de
    un notebook) sin duplicar los mensajes: `force=True` sustituye los
    handlers anteriores.

    Args:
        level: Nivel mínimo de los mensajes ("DEBUG", "INFO", "WARNING"...).
    """
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )

    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(), file_handler],
        force=True,
    )
