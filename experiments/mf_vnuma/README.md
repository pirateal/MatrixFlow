# MF-vNUMA v0.2 — live page transport

Each GitHub runner owns one deterministic 4 KiB page. Every other runner requests
that page over MFC1, the owner returns the exact raw page bytes, and the receiver
checks the complete page contents before acknowledging the message.

This exercises real cross-runner page transfer through the existing authenticated
outbound HTTPS relay. It is not transparent shared RAM: the gateway relays messages,
and applications still issue explicit page requests. It does not make remote pages
usable as individual x86 load/store operations.

Acceptance: 8 authenticated workers, 56 directed page reads, 56 page replies,
112 acknowledged MFC1 messages, 229,376 transferred page bytes, exact byte checks.
