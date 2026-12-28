# Live WSS hosted-runner experiment

The live WSS workflow runs its two network jobs only after the focused tests and
the artifact-based cross-runner baseline complete. This avoids occupying a
hosted-runner slot with a worker waiting for coordinator connection details
while the coordinator is still queued.

The coordinator job creates a one-time worker secret and a Cloudflare Quick
Tunnel endpoint. It publishes only the endpoint and one-time secret in a
short-lived private Actions artifact. The worker job polls for that artifact,
connects outbound over WSS, receives a tile, computes it, and returns the
existing MFNF result envelope. The coordinator retains the SQLite database
and lease token locally and independently verifies the committed result.

This is a short-lived CI transport experiment. It does not establish a
permanent MatrixFlow public endpoint or production key-management scheme.
