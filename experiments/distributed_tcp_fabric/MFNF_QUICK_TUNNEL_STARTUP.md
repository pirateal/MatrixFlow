# Quick Tunnel startup timing

Cloudflare Quick Tunnels may announce a hostname before its public DNS record
is resolvable everywhere. The coordinator workflow therefore waits briefly
after extracting the hostname before publishing the private connection
artifact. The worker also retries transient DNS and connection failures.
