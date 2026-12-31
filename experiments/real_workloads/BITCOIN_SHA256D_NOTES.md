# Bitcoin SHA256d experiment notes

The benchmark's genesis known-answer digest is the raw SHA256d byte sequence:
`6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000`.

The conventional display form reverses those bytes:
`000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f`.

The fixed 76-byte header prefix is decoded from the canonical genesis header serialization, then each lane receives its own little-endian nonce.
