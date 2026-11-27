from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os

MAP_FORMAT = "text-anonymiser-pseudonym-map"
MAP_VERSION = 1


# SECURITY: The random salt means the same password never reuses a keystream
# across files, and the MAC is verified (hmac.compare_digest) before any
# decryption, so tampering and wrong passwords are both detected.
# SECURITY: This is obfuscation-grade, not a hardened vault. It protects the map
# against casual reading, not against a determined attacker who holds the
# file and can guess passwords offline.
_MAGIC = b"TAPM1"
_ENCRYPTED_FORMAT = "text-anonymiser-pseudonym-map-encrypted"
_SALT_LEN = 16
_TAG_LEN = 32
_SCRYPT_N = 1 << 14
_SCRYPT_R = 8
_SCRYPT_P = 1
_DKLEN = 64
_SCRYPT_MAXMEM = 64 * 1024 * 1024


def _derive_keys(password: str, salt: bytes) -> tuple[bytes, bytes]:
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_DKLEN,
        maxmem=_SCRYPT_MAXMEM,
    )
    return dk[:32], dk[32:]


def _keystream(key: bytes, length: int) -> bytes:
    blocks = [
        hmac.new(key, counter.to_bytes(8, "big"), hashlib.sha256).digest()
        for counter in range((length + 31) // 32)
    ]
    return b"".join(blocks)[:length]


def _xor(data: bytes, keystream: bytes) -> bytes:
    return bytes(a ^ b for a, b in zip(data, keystream))


def encrypt_map_bytes(payload: bytes, password: str) -> bytes:
    salt = os.urandom(_SALT_LEN)
    stream_key, mac_key = _derive_keys(password, salt)
    ciphertext = _xor(payload, _keystream(stream_key, len(payload)))
    tag = hmac.new(mac_key, _MAGIC + salt + ciphertext, hashlib.sha256).digest()
    envelope = {
        "format": _ENCRYPTED_FORMAT,
        "version": MAP_VERSION,
        "kdf": {
            "name": "scrypt",
            "n": _SCRYPT_N,
            "r": _SCRYPT_R,
            "p": _SCRYPT_P,
            "salt": base64.b64encode(salt).decode("ascii"),
        },
        "cipher": "xor with HMAC-SHA256-CTR keystream, HMAC-SHA256 tag "
                  "(encrypt-then-MAC)",
        "warning": "Obfuscation-grade, not a hardened vault.",
        "data": base64.b64encode(_MAGIC + salt + tag + ciphertext).decode("ascii"),
    }
    return json.dumps(envelope, indent=2).encode("utf-8")


def decrypt_map_bytes(envelope_bytes: bytes, password: str) -> bytes:
    try:
        envelope = json.loads(envelope_bytes.decode("utf-8"))
        blob = base64.b64decode(envelope["data"], validate=True)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError,
            ValueError) as exc:
        raise ValueError("not a valid encrypted pseudonym map") from exc
    if envelope.get("format") != _ENCRYPTED_FORMAT:
        raise ValueError("not an encrypted pseudonym map")
    if len(blob) < len(_MAGIC) + _SALT_LEN + _TAG_LEN:
        raise ValueError("encrypted pseudonym map is truncated")
    if blob[: len(_MAGIC)] != _MAGIC:
        raise ValueError("unsupported encrypted pseudonym map version")
    salt = blob[len(_MAGIC) : len(_MAGIC) + _SALT_LEN]
    tag = blob[len(_MAGIC) + _SALT_LEN : len(_MAGIC) + _SALT_LEN + _TAG_LEN]
    ciphertext = blob[len(_MAGIC) + _SALT_LEN + _TAG_LEN :]

    stream_key, mac_key = _derive_keys(password, salt)
    expected = hmac.new(mac_key, _MAGIC + salt + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError(
            "map authentication failed (wrong password or tampered file)"
        )
    return _xor(ciphertext, _keystream(stream_key, len(ciphertext)))


def save_pseudonym_map(
    path: str | os.PathLike,
    document: dict,
    password: str | None = None,
) -> None:
    payload = json.dumps(document, indent=2, ensure_ascii=False).encode("utf-8")
    data = encrypt_map_bytes(payload, password) if password is not None else payload
    fd = os.open(os.fspath(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        os.fchmod(fh.fileno(), 0o600)
        fh.write(data)


def load_pseudonym_map(
    path: str | os.PathLike, password: str | None = None
) -> dict:
    with open(path, "rb") as fh:
        data = fh.read()

    if not data.lstrip().startswith(b"{"):
        raise ValueError("not a pseudonym map file")
    document = json.loads(data.decode("utf-8"))
    if document.get("format") == _ENCRYPTED_FORMAT:
        if password is None:
            raise ValueError("map is password-encrypted; pass the password")
        document = json.loads(decrypt_map_bytes(data, password))
    elif password is not None:
        raise ValueError("map file is plaintext; do not pass a password")
    if document.get("format") != MAP_FORMAT:
        raise ValueError("not a pseudonym map document")
    return document
