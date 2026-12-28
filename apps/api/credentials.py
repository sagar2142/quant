"""Proving a password without storing one — MASTER_PLAN §21.

Pure functions over bytes: no database, no request, no framework. That is the
point of keeping them here rather than beside the routes — a hash and a
comparison can be reasoned about and tested on their own, and nothing in this
module can be made to leak by a caller passing the wrong object.

**scrypt, with the cost parameters written down.** They are constants rather
than defaults because raising them later is a decision with a migration
attached: every stored hash carries the parameters it was made with, and a
change here must not silently invalidate them.

**Comparison is constant-time.** A byte-by-byte `==` on a digest leaks how much
of a guess was right through how long the answer took, which is enough to walk
a password one character at a time.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

__all__ = [
    "MIN_PASSWORD_LENGTH",
    "SCRYPT_DKLEN",
    "SCRYPT_N",
    "SCRYPT_P",
    "SCRYPT_R",
    "StoredPassword",
    "hash_password",
    "token_hash",
    "verify_password",
]


MIN_PASSWORD_LENGTH = 12

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


def hash_password(password: str, salt: bytes | None = None) -> tuple[bytes, bytes]:
    """Hash a password with scrypt. Returns (digest, salt)."""
    chosen = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=chosen,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
        maxmem=64 * 1024 * 1024,
    )
    return digest, chosen


@dataclass(frozen=True)
class StoredPassword:
    """A password as the database holds it, parameters included.

    The work factors travel with the digest rather than being read from the
    current constants, so raising them later re-hashes new passwords without
    locking out every existing one.
    """

    digest: bytes
    salt: bytes
    n: int
    r: int
    p: int


def verify_password(password: str, stored: StoredPassword) -> bool:
    """Constant-time check against a stored digest."""
    candidate = hashlib.scrypt(
        password.encode("utf-8"),
        salt=stored.salt,
        n=stored.n,
        r=stored.r,
        p=stored.p,
        dklen=len(stored.digest),
        maxmem=64 * 1024 * 1024,
    )
    return hmac.compare_digest(candidate, stored.digest)


def token_hash(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()
