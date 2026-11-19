import json
import logging
import sys
from datetime import UTC, datetime

_RECORD_FIELDS = vars(logging.LogRecord("", logging.INFO, "", 0, "", (), None))


class _JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data: dict = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        for key, val in record.__dict__.items():
            if (
                key not in _RECORD_FIELDS
                and key not in {"message", "asctime"}
                and not key.startswith("_")
            ):
                data[key] = val
        return json.dumps(data, default=str)


def setup_logging(level: str | None = None) -> None:
    from memorymesh.core.config import settings

    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JSONFormatter())
    root.addHandler(handler)
    effective = level or settings.log_level
    root.setLevel(getattr(logging, effective.upper(), logging.INFO))


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
