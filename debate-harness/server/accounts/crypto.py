"""Field protection for the few identifiers an account holds, as Scythe's.

- `digest`: HMAC-SHA256 under a key derived from SECRET_KEY, per purpose. Deterministic, so it works for lookups
  (an email at sign-in), but a database dump alone doesn't reveal the value.
- `encrypt`/`decrypt`: Fernet (AES-128-CBC + HMAC) for values that must be read back (the email).
  DEBATE_FIELD_KEY sets the key; otherwise it is derived from SECRET_KEY.
"""
import base64
import hashlib
import hmac
from functools import lru_cache

from cryptography.fernet import Fernet
from django.conf import settings


def _derive(purpose: str) -> bytes:
    return hashlib.sha256(f"debate:{purpose}:{settings.SECRET_KEY}".encode()).digest()


def digest(purpose: str, value: str) -> str:
    return hmac.new(_derive(f"digest:{purpose}"), value.encode(), hashlib.sha256).hexdigest()


@lru_cache
def _fernet(key: str, secret: str) -> Fernet:
    return Fernet(key.encode() if key else base64.urlsafe_b64encode(_derive("fernet")))


def encrypt(value: str) -> bytes:
    return _fernet(settings.FIELD_KEY, settings.SECRET_KEY).encrypt(value.encode())


def decrypt(value: bytes) -> str:
    return _fernet(settings.FIELD_KEY, settings.SECRET_KEY).decrypt(value).decode()
