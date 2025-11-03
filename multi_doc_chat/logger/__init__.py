from .custom_logger import CustomLogger

# Create a module-level GLOBAL_LOGGER so other modules can import it as
# `from multi_doc_chat.logger import GLOBAL_LOGGER` or `from multi_doc_chat.logger import GLOBAL_LOGGER as log`.
try:
	_default_logger = CustomLogger()
	_raw_logger = _default_logger.get_logger(__file__)
except Exception:
	# Fallback to a minimal logger if structlog or file handlers fail
	import logging

	logging.basicConfig(level=logging.INFO)
	_raw_logger = logging.getLogger("multi_doc_chat")


class LoggerAdapter:
	"""Adapter that provides a uniform `.info/.error/.warning/.debug/.exception` API
	which accepts arbitrary kwargs (like structlog) and degrades gracefully to
	stdlib logging by appending kwargs to the message when necessary.
	"""

	def __init__(self, logger):
		self._logger = logger
		# structlog BoundLogger typically exposes `bind`; use that to detect it
		self._is_structlog = hasattr(logger, "bind")

	def _format_kwargs(self, kwargs: dict) -> str:
		if not kwargs:
			return ""
		try:
			return " | " + str(kwargs)
		except Exception:
			return ""

	def info(self, msg: str, *args, **kwargs):
		if self._is_structlog:
			return self._logger.info(msg, **kwargs)
		suffix = self._format_kwargs(kwargs)
		return self._logger.info(f"{msg}{suffix}", *args)

	def error(self, msg: str, *args, **kwargs):
		if self._is_structlog:
			return self._logger.error(msg, **kwargs)
		suffix = self._format_kwargs(kwargs)
		return self._logger.error(f"{msg}{suffix}", *args)

	def warning(self, msg: str, *args, **kwargs):
		if self._is_structlog:
			return self._logger.warning(msg, **kwargs)
		suffix = self._format_kwargs(kwargs)
		return self._logger.warning(f"{msg}{suffix}", *args)

	def debug(self, msg: str, *args, **kwargs):
		if self._is_structlog:
			return self._logger.debug(msg, **kwargs)
		suffix = self._format_kwargs(kwargs)
		return self._logger.debug(f"{msg}{suffix}", *args)

	def exception(self, msg: str, *args, **kwargs):
		# exception should include the traceback
		if self._is_structlog:
			return self._logger.exception(msg, **kwargs)
		suffix = self._format_kwargs(kwargs)
		return self._logger.exception(f"{msg}{suffix}", *args)


GLOBAL_LOGGER = LoggerAdapter(_raw_logger)

__all__ = ["GLOBAL_LOGGER"]

