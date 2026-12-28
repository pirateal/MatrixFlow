# WSS endpoint diagnostics

The live WSS workflow records the ephemeral tunnel hostname and performs DNS
lookups from both coordinator and worker runners. The tunnel log is uploaded
as a short-lived diagnostic artifact. These diagnostics distinguish delayed
or unavailable public DNS from WebSocket handshake or origin-forwarding errors.
