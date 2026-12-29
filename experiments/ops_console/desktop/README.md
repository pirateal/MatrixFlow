# Optional Linux desktop

The main dashboard is intentionally read-only and can be published separately.
For an interactive Linux desktop, use LinuxServer Webtop behind Cloudflare Access.

Suggested service (add to the compose file only after setting secrets locally):

```yaml
  webtop:
    image: lscr.io/linuxserver/webtop:ubuntu-xfce
    container_name: matrixflow-webtop
    restart: unless-stopped
    security_opt:
      - no-new-privileges:true
    environment:
      PUID: 1000
      PGID: 1000
      TZ: Australia/Sydney
      CUSTOM_USER: ${WEBTOP_USER}
      PASSWORD: ${WEBTOP_PASSWORD}
      TITLE: MatrixFlow Linux Workspace
    volumes:
      - ./webtop-config:/config
    ports:
      - "127.0.0.1:3001:3000"
    shm_size: "1gb"
```

Do not add a public ingress to Webtop until Cloudflare Access is enabled for the
desktop hostname. Keep the Webtop password unique and secret. The browser
desktop is an administrative surface and is not suitable for unauthenticated
public access.
