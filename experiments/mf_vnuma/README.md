# MF-vNUMA v0.3 — live versioned pages and invalidation

Eight independent GitHub-hosted x86-64 runner VMs participate through the authenticated
MFC1 outbound HTTPS relay. Each worker owns two 4 KiB pages (8 KiB authoritative data).

## Live protocol

1. Every worker requests both pages from each of the other seven owners.
2. Owners return version-0 page data. Readers verify all 4 KiB and cache the version.
3. Every owner sends invalidations for its pages to all seven peers.
4. Peers evict the cached page and return an application-level invalidation ACK.
5. Owners commit version 1 only after all seven peers acknowledge each invalidation.
6. Every worker requests every remote page again and verifies version-1 bytes and version.

Acceptance target: 8 authenticated workers, 112 initial remote page reads, 112 invalidations,
112 invalidation acknowledgements, 112 version-1 remote page reads, 672 acknowledged
MFC1 messages, and exact page/version validation.

The relay routes addressed messages through a gateway; this is not direct peer-to-peer IP.
This is explicit message-based page coherence, not hardware cache coherence, a Linux NUMA
node, or transparent x86 load/store access. The runners are ephemeral GitHub-hosted VMs;
their RAM is not physically pooled. Message latency is far above local DRAM latency.

The in-process reference model in `runtime.py` remains useful for deterministic tests.
The live experiment now checks a distributed invalidate-before-commit sequence over real
worker boundaries. It does not yet provide arbitrary concurrent writers, atomic operations,
memory ordering, fault recovery, or a production distributed executor.
