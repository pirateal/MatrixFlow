# MFNF ingress stage evidence milestone

## Motivation

The four-runner overlay attempt in workflow 52774933607 failed in the
controller's ingress readiness gate with `INGRESS_NOT_READY`. Worker jobs
created and configured their local TUN devices, but timed out waiting for a
controller rendezvous record. The run produced no artifacts.

The controller log shows that the temporary hostname was extracted from the
cloudflared log, then neither system DNS nor the DoH fallback established a
TCP connection to port 443 within the readiness window. This is an ingress
readiness failure, not a TUN capability failure and not a direct TCP result.

## New offline classifier

`mfnf_ingress_stage_evidence.py` classifies six externally collected boolean
observations: tunnel process started, hostname published, system DNS resolved,
DoH resolved, TCP/443 reachable, and controller record published.

It identifies the earliest incomplete stage. It stores no raw hostname,
address, URL, credential, or error text.

The classifier does not perform network operations. Its output explicitly
keeps both `qualified_direct_connectivity` and `qualified_overlay` false,
even when the controller record is ready. Worker discovery and successful
overlay packet delivery must still be measured separately.

## Scope and limitations

- Offline unit tests only; no public endpoint, tunnel, listener, or service.
- No changes to MFNF tile framing, the relay implementation, direct-TCP code,
  desktop-session workflows, XFCE, DBus, VNC, or Cloudflare desktop access.
- The existing authenticated relay remains the fallback.
- This milestone does not establish direct TCP, overlay operation, or compute
  acceleration.

## Next step

Integrate the classifier into a separately approved ingress experiment's
sanitized structured report. Keep external tunnel creation and worker joining
approval-gated. Require authenticated bidirectional packet delivery and
integrity checks before qualifying the overlay.
