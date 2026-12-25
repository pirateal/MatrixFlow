# MF-vNUMA v0.3 — live page caching and single-writer invalidation

Eight independent GitHub-hosted x86-64 runner VMs communicate through the authenticated
MFC1 outbound HTTPS relay. Each worker owns two 4 KiB pages and fetches both pages from
each of the other seven workers. All remote page bytes and version-0 tags are checked.

## Single-writer coherence test

Worker 0 is the designated writer for its page 0. After all seven peers report that
their initial remote pages are cached, Worker 0 broadcasts GO and invalidates page 0
on every peer. Each peer evicts its cached copy and returns an application-level ACK.
Only after all seven ACKs does Worker 0 advance the page to version 1 and push the
updated 4 KiB page to all readers. Each reader checks the version and complete bytes,
then acknowledges the update.

Acceptance target: 8 authenticated workers, 112 initial remote page reads, 7 cache
invalidations, 7 invalidation ACKs, 7 verified version-1 page updates, and 266 total
acknowledged MFC1 messages.

The relay routes addressed messages through a gateway; this is not direct peer-to-peer
IP. This is explicit message-based coherence with one designated writer, not hardware
cache coherence, a Linux NUMA node, or transparent x86 load/store access. The runners
are ephemeral VMs; their RAM is not physically pooled. It does not yet support
concurrent writers, atomics, memory ordering, crash recovery, or arbitrary programs.
