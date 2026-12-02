"""Authenticated encryption for a single finite research worker; private keys stay on their hosts."""

import base64
import os

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


def b64(data):
    return base64.urlsafe_b64encode(data).decode()


def unb64(value):
    return base64.b64decode(value, altchars=b"-_", validate=True)


def public(key):
    return b64(key.public_key().public_bytes_raw())


def cipher(key, peer, session):
    """Derive a per-session AEAD key from the two pinned ephemeral identities."""
    shared = key.exchange(X25519PublicKey.from_public_bytes(unb64(peer)))
    secret = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=session.encode(),
        info=b"TCIN finite inference relay v1",
    ).derive(shared)
    return AESGCM(secret)


def seal(aead, data, aad):
    nonce = os.urandom(12)
    return b64(nonce + aead.encrypt(nonce, data, aad))


def open_packet(aead, packet, aad):
    blob = unb64(packet)
    return aead.decrypt(blob[:12], blob[12:], aad)


def new_key():
    return X25519PrivateKey.generate()
