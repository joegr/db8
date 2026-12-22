"""Passkeys (WebAuthn), as Scythe's. They need the `webauthn` package; until it's installed, the page offers only
email + password (GET /api/auth/config says which)."""


def available() -> bool:
    try:
        import webauthn  # noqa: F401
    except ImportError:
        return False
    return True
