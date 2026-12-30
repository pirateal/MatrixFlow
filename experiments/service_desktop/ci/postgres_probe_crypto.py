#!/usr/bin/env python3
"""Encrypt short-lived PostgreSQL credentials to a single runner's ephemeral key.

Private X25519 keys remain in the controller runner's local scratch directory.
Only public keys and AES-GCM ciphertexts are uploaded as workflow artifacts.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii")


def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value.encode("ascii"))


def _derive_key(shared: bytes, run_id: str, slot: str) -> bytes:
    salt = hashlib.sha256(("MatrixFlow:" + run_id).encode("utf-8")).digest()
    info = ("matrixflow-postgres-probe:" + slot + ":v1").encode("utf-8")
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info).derive(shared)


def _aad(run_id: str, slot: str) -> bytes:
    return ("MatrixFlowPostgresProbe:v1:" + run_id + ":" + slot).encode("utf-8")


def create_keypair(private_path: str | Path, public_path: str | Path, run_id: str, slot: str) -> None:
    if not run_id or slot not in ("controller-a", "controller-b"):
        raise ValueError("valid run_id and controller slot are required")
    private = X25519PrivateKey.generate()
    private_raw = private.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_raw = private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    private_file = Path(private_path)
    private_file.parent.mkdir(parents=True, exist_ok=True)
    private_file.write_text(_b64(private_raw) + "\n", encoding="ascii")
    os.chmod(private_file, 0o600)
    public_file = Path(public_path)
    public_file.parent.mkdir(parents=True, exist_ok=True)
    public_file.write_text(
        json.dumps({"version": 1, "run_id": run_id, "slot": slot, "public_key": _b64(public_raw)}),
        encoding="utf-8",
    )
    os.chmod(public_file, 0o644)


def encrypt_payload(
    public_key_path: str | Path,
    payload_path: str | Path,
    output_path: str | Path,
    run_id: str,
    slot: str,
) -> None:
    public_doc = json.loads(Path(public_key_path).read_text(encoding="utf-8"))
    if public_doc.get("version") != 1 or public_doc.get("run_id") != run_id or public_doc.get("slot") != slot:
        raise ValueError("public key does not match this workflow run and controller slot")
    recipient = X25519PublicKey.from_public_bytes(_unb64(public_doc["public_key"]))
    ephemeral = X25519PrivateKey.generate()
    shared = ephemeral.exchange(recipient)
    key = _derive_key(shared, run_id, slot)
    nonce = os.urandom(12)
    payload = Path(payload_path).read_bytes()
    ciphertext = AESGCM(key).encrypt(nonce, payload, _aad(run_id, slot))
    ephemeral_public = ephemeral.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    envelope = {
        "version": 1,
        "run_id": run_id,
        "slot": slot,
        "ephemeral_public_key": _b64(ephemeral_public),
        "nonce": _b64(nonce),
        "ciphertext": _b64(ciphertext),
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(envelope), encoding="utf-8")
    os.chmod(target, 0o600)


def decrypt_payload(
    private_key_path: str | Path,
    envelope_path: str | Path,
    output_path: str | Path,
    run_id: str,
    slot: str,
) -> None:
    private_raw = _unb64(Path(private_key_path).read_text(encoding="ascii").strip())
    private = X25519PrivateKey.from_private_bytes(private_raw)
    envelope = json.loads(Path(envelope_path).read_text(encoding="utf-8"))
    if envelope.get("version") != 1 or envelope.get("run_id") != run_id or envelope.get("slot") != slot:
        raise ValueError("encrypted credential artifact has the wrong run or slot")
    ephemeral = X25519PublicKey.from_public_bytes(_unb64(envelope["ephemeral_public_key"]))
    shared = private.exchange(ephemeral)
    key = _derive_key(shared, run_id, slot)
    plaintext = AESGCM(key).decrypt(
        _unb64(envelope["nonce"]),
        _unb64(envelope["ciphertext"]),
        _aad(run_id, slot),
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(plaintext)
    os.chmod(target, 0o600)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create-key")
    create.add_argument("--private", required=True)
    create.add_argument("--public", required=True)
    create.add_argument("--run-id", required=True)
    create.add_argument("--slot", required=True)
    encrypt = sub.add_parser("encrypt")
    encrypt.add_argument("--public-key", required=True)
    encrypt.add_argument("--payload", required=True)
    encrypt.add_argument("--output", required=True)
    encrypt.add_argument("--run-id", required=True)
    encrypt.add_argument("--slot", required=True)
    decrypt = sub.add_parser("decrypt")
    decrypt.add_argument("--private", required=True)
    decrypt.add_argument("--envelope", required=True)
    decrypt.add_argument("--output", required=True)
    decrypt.add_argument("--run-id", required=True)
    decrypt.add_argument("--slot", required=True)
    args = parser.parse_args()
    if args.command == "create-key":
        create_keypair(args.private, args.public, args.run_id, args.slot)
    elif args.command == "encrypt":
        encrypt_payload(args.public_key, args.payload, args.output, args.run_id, args.slot)
    else:
        decrypt_payload(args.private, args.envelope, args.output, args.run_id, args.slot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
