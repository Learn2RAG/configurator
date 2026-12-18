"""Login state of a user at a data source, shared by the user UI and the authorization filters."""
from typing import Any
import logging
import time

logger = logging.getLogger(__name__)


def is_logged_in(user_auth: Any, now: float | None = None) -> bool:
    """Return whether ``user_auth`` (the ``user_auths`` session entry of one data source) is a valid login.

    A login is valid if the entry exists and, if it has an ``expires_at`` (Unix time in seconds),
    that time has not passed yet. Entries without ``expires_at`` (Drupal) never expire.
    """
    if not user_auth:
        return False
    if not isinstance(user_auth, dict):
        return False
    expires_at = user_auth.get('expires_at')
    if expires_at is None:
        return True
    if now is None:
        now = time.time()
    try:
        return float(expires_at) > now
    except (TypeError, ValueError):
        logger.warning('Ignoring login with invalid expires_at %r, treating it as not logged in', expires_at)
        return False


def seconds_until_expiry(user_auth: Any, now: float | None = None) -> int | None:
    """Return the seconds until the login expires, ``None`` if it never expires, 0 if it is not valid."""
    if not is_logged_in(user_auth, now):
        return 0
    expires_at = user_auth.get('expires_at')
    if expires_at is None:
        return None
    if now is None:
        now = time.time()
    return max(0, int(float(expires_at) - now))
