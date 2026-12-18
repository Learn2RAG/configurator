"""Shape of the ``user_auths`` session entries, one per data source and OAuth provider."""
from typing import Any, TypedDict


class MicrosoftUserAuth(TypedDict):
    """SharePoint entry: Object ID of the user and expiry of the ID token (Unix time in seconds)."""
    oid: str
    expires_at: int


# Other providers (Drupal) store their own, untyped entry
UserAuth = MicrosoftUserAuth | dict[str, Any]
