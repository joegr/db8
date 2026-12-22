"""The primitives everything else is built from. Mirrored in web/js/crypto.js, which must agree byte for byte.

  canonical   one JSON text per value: sorted keys, no spaces, UTF-8, whole numbers only
  digest      SHA-256 over a purpose label and the canonical text, so a hash made for one use can't pass for another
  signatures  Ed25519, also over a purpose label
  Merkle      RFC 6962 style: leaves and inner nodes are hashed differently, so neither can stand in for the other
  at rest     AES-256-GCM, a fresh key per debate, itself wrapped by the server's key
"""
import base64
import hashlib
import json
import os
import secrets
from pathlib import Path

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ZERO = "0" * 64


class Tampered(ValueError):
    """Stored bytes are not what was written."""


def _plain(v) -> None:
    if isinstance(v, float):
        raise ValueError("numbers must be whole")
    if isinstance(v, dict):
        if not all(isinstance(k, str) and k.isascii() for k in v):
            raise ValueError("keys must be ASCII strings")
        for x in v.values():
            _plain(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _plain(x)
    elif isinstance(v, str):
        v.encode("utf-8")               # a lone surrogate raises (a ValueError)
    elif isinstance(v, int) and not isinstance(v, bool) and abs(v) > 2**53 - 1:
        raise ValueError("number too large")


def canonical(value) -> bytes:
    _plain(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(label: str, value) -> str:
    return hashlib.sha256(f"arena/{label}\n".encode() + canonical(value)).hexdigest()


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


# ------------------------------------------------------------------ signatures


def message(label: str, value) -> bytes:
    return f"arena/{label}\n".encode() + canonical(value)


def sign(key: Ed25519PrivateKey, label: str, value) -> str:
    return b64(key.sign(message(label, value)))


def verify(public: str, label: str, value, signature: str) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(unb64(public)).verify(unb64(signature), message(label, value))
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def public_of(key: Ed25519PrivateKey) -> str:
    return b64(key.public_key().public_bytes_raw())


# ------------------------------------------------------------------ Merkle tree


def _leaf(tx) -> bytes:
    return hashlib.sha256(b"\x00" + canonical(tx)).digest()


def _node(a: bytes, b: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + a + b).digest()


def _levels(txs: list) -> list[list[bytes]]:
    levels = [[_leaf(t) for t in txs]]
    while len(levels[-1]) > 1:
        row = levels[-1]
        # An odd node moves up as it is. Pairing it with itself would let two different lists share a root.
        levels.append([_node(row[i], row[i + 1]) if i + 1 < len(row) else row[i] for i in range(0, len(row), 2)])
    return levels


def merkle_root(txs: list) -> str:
    return _levels(txs)[-1][0].hex() if txs else hashlib.sha256(b"").hexdigest()


def merkle_path(txs: list, index: int) -> list[dict]:
    path = []
    for row in _levels(txs)[:-1]:
        other = index ^ 1
        if other < len(row):
            path.append({"side": "left" if other < index else "right", "hash": row[other].hex()})
        index //= 2
    return path


def merkle_check(tx, path: list[dict], root: str) -> bool:
    h = _leaf(tx)
    for step in path:
        other = bytes.fromhex(step["hash"])
        h = _node(other, h) if step["side"] == "left" else _node(h, other)
    return h.hex() == root


# ------------------------------------------------------------------ encryption at rest


def seal(key: bytes, value, context: str) -> bytes:
    """Encrypt. `context` is authenticated too, so a row can't be moved to another debate or another place in it."""
    nonce = secrets.token_bytes(12)
    return nonce + AESGCM(key).encrypt(nonce, canonical(value), context.encode())


def unseal(key: bytes, blob: bytes, context: str):
    try:
        return json.loads(AESGCM(key).decrypt(blob[:12], blob[12:], context.encode()))
    except (InvalidTag, ValueError, TypeError):         # changed, cut short or missing
        raise Tampered(f"{context} was changed or belongs elsewhere") from None


class Keys:
    """The server's two secrets: the signing key that seals blocks, and the key that wraps each debate's key.
    Kept beside the database, not in it: a stolen database alone reads no debate."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.authority = Ed25519PrivateKey.from_private_bytes(self._load(folder / "authority.key"))
        self.public = public_of(self.authority)
        self._wrap = self._load(folder / "wrap.key")

    @staticmethod
    def _load(path: Path) -> bytes:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return path.read_bytes()
        with os.fdopen(fd, "wb") as f:
            f.write(data := secrets.token_bytes(32))
        return data

    def new_log_key(self, log: str) -> tuple[bytes, bytes]:
        key = secrets.token_bytes(32)
        return key, seal(self._wrap, b64(key), f"key/{log}")

    def open_log_key(self, log: str, wrapped: bytes) -> bytes:
        return unb64(unseal(self._wrap, wrapped, f"key/{log}"))
