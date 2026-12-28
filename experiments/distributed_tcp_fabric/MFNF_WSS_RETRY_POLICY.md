# WSS connection retry policy

The hosted-runner worker retries transient DNS, TCP, and TLS connection setup
errors for up to 40 seconds. Quick-tunnel hostnames are newly allocated for
each coordinator job, so the worker may observe the artifact before public DNS
has propagated. Authentication and task execution still happen only after the
WSS handshake succeeds.
