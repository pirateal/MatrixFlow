#ifndef MATRIXFLOW_NATIVE_VSWITCH_H
#define MATRIXFLOW_NATIVE_VSWITCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define MF_VSWITCH_MAX_PORTS 16u
#define MF_VSWITCH_FDB_CAPACITY 256u
#define MF_VSWITCH_MAX_FRAME 65535u
#define MF_VSWITCH_FDB_TTL_MS UINT64_C(300000)

struct mf_vswitch_entry {
    uint8_t mac[6];
    uint64_t last_seen_ms;
    uint16_t port;
    bool active;
};

struct mf_vswitch {
    struct mf_vswitch_entry fdb[MF_VSWITCH_FDB_CAPACITY];
    uint16_t active_ports;
};

void mf_vswitch_init(struct mf_vswitch *sw, uint16_t active_ports);
bool mf_vswitch_mac_is_unicast(const uint8_t mac[6]);
int mf_vswitch_learn(struct mf_vswitch *sw, const uint8_t mac[6],
                     uint16_t ingress_port, uint64_t now_ms);
int mf_vswitch_lookup(struct mf_vswitch *sw, const uint8_t mac[6],
                      uint64_t now_ms);
int mf_vswitch_forward_mask(struct mf_vswitch *sw, uint16_t ingress_port,
                            const uint8_t *frame, size_t frame_len,
                            uint64_t now_ms, uint16_t *egress_mask);

#endif
