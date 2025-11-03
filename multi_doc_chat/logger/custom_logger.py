import os
import logging
from datetime import datetime
from typing import Any


class CustomLogger:
    def __init__(self, log_dir: str = "logs") -> None:
        self.logs_dir = os.path.join(os.getcwd(), log_dir)
        os.makedirs(self.logs_dir, exist_ok=True)
        log_file = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"
        self.log_file_path = os.path.join(self.logs_dir, log_file)

        # Lazy detect structlog availability; avoid raising ImportError at import time
        try:
            import structlog  # type: ignore

            self._has_structlog = True
            self._structlog = structlog
        except Exception:
            self._has_structlog = False
            self._structlog = None

    def _configure_stdlib(self) -> None:
        """Configure Python stdlib logging to write JSON-like messages if structlog isn't available."""
        file_handler = logging.FileHandler(self.log_file_path)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter("%(message)s"))

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter("%(message)s"))

        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
            handlers=[console_handler, file_handler],
        )

    def _configure_structlog(self) -> None:
        """Configure structlog if available."""
        structlog = self._structlog
        # Configure stdlib logging too so structlog can use it
        self._configure_stdlib()

        structlog.configure(
            processors=[
                structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
                structlog.processors.add_log_level,
                structlog.processors.EventRenamer(to="event"),
                structlog.processors.JSONRenderer(),
            ],
            logger_factory=structlog.stdlib.LoggerFactory(),
            cache_logger_on_first_use=True,
        )

    def get_logger(self, name: Any = __file__):
        """Return a structlog logger if available, otherwise a stdlib logger."""
        logger_name = os.path.basename(str(name))

        if self._has_structlog and self._structlog is not None:
            try:
                self._configure_structlog()
                return self._structlog.get_logger(logger_name)
            except Exception:
                # Fall back to stdlib logger on any structlog configuration error
                self._configure_stdlib()
                return _StdlibAdapter(logging.getLogger(logger_name))

        # No structlog: return a standard logger configured to write to file + console
        self._configure_stdlib()
        return _StdlibAdapter(logging.getLogger(logger_name))


class _StdlibAdapter:
    """Adapter around stdlib logging.Logger to accept arbitrary kwargs
    and mimic structlog-style calls like logger.info(msg, key=val).
    """

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _format_kwargs(self, kwargs: dict) -> str:
        if not kwargs:
            return ""
        try:
            return " | " + str(kwargs)
        except Exception:
            return ""

    def info(self, msg: str, *args, **kwargs):
        suffix = self._format_kwargs(kwargs)
        return self._logger.info(f"{msg}{suffix}", *args)

    def error(self, msg: str, *args, **kwargs):
        suffix = self._format_kwargs(kwargs)
        return self._logger.error(f"{msg}{suffix}", *args)

    def warning(self, msg: str, *args, **kwargs):
        suffix = self._format_kwargs(kwargs)
        return self._logger.warning(f"{msg}{suffix}", *args)

    def debug(self, msg: str, *args, **kwargs):
        suffix = self._format_kwargs(kwargs)
        return self._logger.debug(f"{msg}{suffix}", *args)

    def exception(self, msg: str, *args, **kwargs):
        suffix = self._format_kwargs(kwargs)
        return self._logger.exception(f"{msg}{suffix}", *args)