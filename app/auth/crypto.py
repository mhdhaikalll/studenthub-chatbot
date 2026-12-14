"""AES-GCM helper for the token at rest (spec §8.3).

`enc_token` lands in Redis in P4; the primitive exists now so P4 is a wiring
change. The key never leaves the process environment.
"""

from __future__ import annotations

import base64
import os
from typing import Final

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

NONCE_BYTES: Final = 12


class TokenCipher:
    def __init__(self, key: bytes) -> None:
        if len(key) != 32:
            raise ValueError("token cipher key must be 32 bytes")
        self._aead = AESGCM(key)

    @classmethod
    def from_base64(cls, encoded: str) -> TokenCipher:
        return cls(base64.b64decode(encoded, validate=True))

    def encrypt(self, token: str) -> str:
        nonce = os.urandom(NONCE_BYTES)
        sealed = self._aead.encrypt(nonce, token.encode(), None)
        return base64.b64encode(nonce + sealed).decode()

    def decrypt(self, blob: str) -> str:
        raw = base64.b64decode(blob, validate=True)
        nonce, sealed = raw[:NONCE_BYTES], raw[NONCE_BYTES:]
        plaintext: bytes = self._aead.decrypt(nonce, sealed, None)
        return plaintext.decode()

    def __repr__(self) -> str:
        return "TokenCipher(key=<redacted>)"
