# MatrixFlow KVM Desktop

This track builds and qualifies a reusable Ubuntu XFCE desktop guest for MatrixFlow's KVM hosts.

## Qualification baseline

- Guest OS: Ubuntu Server 24.04 LTS (Noble), AMD64 cloud image
- Hypervisor: QEMU/KVM with `accel=kvm`
- vCPUs: 4
- RAM: 4096 MiB
- Disk: 30 GiB qcow2
- Desktop: XFCE
- Remote desktop service: xrdp + xorgxrdp (TCP 3389)
- Guest integration: QEMU Guest Agent
- Multimedia packages: PipeWire, PulseAudio compatibility, pavucontrol, VLC, FFmpeg
- Network: Virtio NIC

## Security and lifecycle

The qualification workflow uses a random, short-lived password and an ephemeral SSH key only for its internal test. It masks the password, does not print it, locks the guest account, removes the test key, and cleans cloud-init before retaining the disk image.

The GitHub Actions runner is temporary. A successful workflow does **not** create a persistent public desktop service or a stable connection address. The uploaded qcow2 is a reusable guest disk, not a running server.

Do not expose RDP (3389) directly to the public internet. For a persistent deployment, place RDP behind an authenticated gateway (for example, a named Cloudflare Tunnel protected by Cloudflare Access) or the MatrixFlow authenticated network. The gateway must use user-managed secrets; never commit tunnel tokens or desktop passwords.

## Next qualification stages

1. Verify the guest boot, XFCE installation, xrdp service and RDP TCP listener on an actual KVM runner.
2. Test a real RDP login and audio redirection with an RDP client.
3. Test local SPICE access and remote browser access through an authenticated gateway.
4. Deploy the image to a persistent host and confirm reconnect/reboot persistence.
5. Produce a corresponding ARM64 guest image and test ARM KVM separately.

## Important limitation

The first workflow verifies installation and the RDP listener. It does not claim that audio redirection, browser streaming, GPU acceleration, or persistent remote access are already qualified.
