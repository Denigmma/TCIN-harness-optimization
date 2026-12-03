"""Sign one immutable artifact per private Kaggle version."""

import base64
import hashlib

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .remote_advisor import canonical

FILE_TRANSPORT = "kaggle-private-files-v1"


def digest(value):
    """Hash the stable JSON wire format."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sign_packet(payload):
    """Bind every output and the input manifest to an ephemeral public verification key."""
    key = Ed25519PrivateKey.generate()
    data = {
        **payload,
        "worker_public": base64.b64encode(key.public_key().public_bytes_raw()).decode(),
    }
    return {
        **data,
        "signature": base64.b64encode(key.sign(canonical(data).encode())).decode(),
    }


def verify_packet(packet):
    """Check integrity after retrieval over Kaggle's authenticated, version-pinned API."""
    data = dict(packet)
    signature = base64.b64decode(data.pop("signature"), validate=True)
    key = Ed25519PublicKey.from_public_bytes(
        base64.b64decode(data["worker_public"], validate=True)
    )
    try:
        key.verify(signature, canonical(data).encode())
    except InvalidSignature as error:
        raise ValueError("Invalid signed private Kaggle output") from error
