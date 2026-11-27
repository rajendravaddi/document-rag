"""Bound retries around an operation, never around an already-emitting stream."""
import time
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
import httpx


def transient(error):
    current = error
    while current:
        code = getattr(current, 'code', None) or getattr(current, 'status_code', None)
        if code in (429, 500, 502, 503, 504) or isinstance(current, (httpx.TimeoutException, httpx.NetworkError)):
            return True
        current = current.__cause__
    return False


def retry_delay(error, attempt):
    current = error
    while current:
        response = getattr(current, 'response', None)
        headers = getattr(response, 'headers', {})
        raw = headers.get('retry-after') if headers else None
        if raw:
            try:
                return max(0, float(raw))
            except ValueError:
                try:
                    return max(0, (parsedate_to_datetime(raw) - datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError):
                    pass
        current = current.__cause__
    return 2 ** attempt


def with_retry(operation):
    for attempt in range(3):
        try:
            return operation()
        except Exception as exc:
            if attempt == 2 or not transient(exc):
                raise
            delay = retry_delay(exc, attempt)
            # A long provider delay should be surfaced instead of blocking the UI.
            if delay > 30:
                raise
            time.sleep(delay)
