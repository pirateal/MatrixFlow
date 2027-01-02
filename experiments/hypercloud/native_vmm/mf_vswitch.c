#include "mf_vswitch.h"

#include <errno.h>
#include <string.h>

static bool port_is_active(const struct mf_vswitch *sw, uint16_t port) {
    return port < MF_VSWITCH_MAX_PORTS &&
           (sw->active_ports & (uint16_t)(1u << port)) != 0;
}

void mf_vswitch_init(struct mf_vswitch *sw, uint16_t active_ports) {
    if (sw == NULL) return;
    memset(sw, 0, sizeof(*sw));
    sw->active_ports = active_ports;
}

bool mf_vswitch_mac_is_unicast(const uint8_t mac[6]) {
    static const uint8_t zero[6] = {0};
    return mac != NULL && (mac[0] & 1u) == 0 &&
           memcmp(mac, zero, sizeof(zero)) != 0;
}

static void expire_entries(struct mf_vswitch *sw, uint64_t now_ms) {
    for (size_t i = 0; i < MF_VSWITCH_FDB_CAPACITY; ++i) {
        struct mf_vswitch_entry *entry = &sw->fdb[i];
        if (entry->active && now_ms >= entry->last_seen_ms &&
            now_ms - entry->last_seen_ms >= MF_VSWITCH_FDB_TTL_MS) {
            memset(entry, 0, sizeof(*entry));
        }
    }
}

int mf_vswitch_learn(struct mf_vswitch *sw, const uint8_t mac[6],
                     uint16_t ingress_port, uint64_t now_ms) {
    if (sw == NULL || !mf_vswitch_mac_is_unicast(mac) ||
        !port_is_active(sw, ingress_port)) return -EINVAL;
    expire_entries(sw, now_ms);
    size_t free_index = MF_VSWITCH_FDB_CAPACITY;
    size_t oldest_index = 0;
    uint64_t oldest_time = UINT64_MAX;
    for (size_t i = 0; i < MF_VSWITCH_FDB_CAPACITY; ++i) {
        struct mf_vswitch_entry *entry = &sw->fdb[i];
        if (entry->active && memcmp(entry->mac, mac, 6) == 0) {
            entry->port = ingress_port;
            entry->last_seen_ms = now_ms;
            return 0;
        }
        if (!entry->active && free_index == MF_VSWITCH_FDB_CAPACITY)
            free_index = i;
        if (entry->active && entry->last_seen_ms < oldest_time) {
            oldest_time = entry->last_seen_ms;
            oldest_index = i;
        }
    }
    size_t target = free_index != MF_VSWITCH_FDB_CAPACITY
                        ? free_index : oldest_index;
    memcpy(sw->fdb[target].mac, mac, 6);
    sw->fdb[target].port = ingress_port;
    sw->fdb[target].last_seen_ms = now_ms;
    sw->fdb[target].active = true;
    return 0;
}

int mf_vswitch_lookup(struct mf_vswitch *sw, const uint8_t mac[6],
                      uint64_t now_ms) {
    if (sw == NULL || !mf_vswitch_mac_is_unicast(mac)) return -EINVAL;
    expire_entries(sw, now_ms);
    for (size_t i = 0; i < MF_VSWITCH_FDB_CAPACITY; ++i) {
        const struct mf_vswitch_entry *entry = &sw->fdb[i];
        if (entry->active && memcmp(entry->mac, mac, 6) == 0)
            return (int)entry->port;
    }
    return -ENOENT;
}

int mf_vswitch_forward_mask(struct mf_vswitch *sw, uint16_t ingress_port,
                            const uint8_t *frame, size_t frame_len,
                            uint64_t now_ms, uint16_t *egress_mask) {
    if (sw == NULL || frame == NULL || egress_mask == NULL ||
        frame_len < 14u || frame_len > MF_VSWITCH_MAX_FRAME ||
        !port_is_active(sw, ingress_port)) return -EINVAL;
    const uint8_t *destination = frame;
    const uint8_t *source = frame + 6;
    (void)mf_vswitch_learn(sw, source, ingress_port, now_ms);

    uint16_t others = (uint16_t)(sw->active_ports &
                                 (uint16_t)~(uint16_t)(1u << ingress_port));
    if (!mf_vswitch_mac_is_unicast(destination)) {
        *egress_mask = others;
        return 0;
    }
    int destination_port = mf_vswitch_lookup(sw, destination, now_ms);
    if (destination_port < 0) {
        *egress_mask = others;
    } else if ((uint16_t)destination_port == ingress_port) {
        *egress_mask = 0;
    } else {
        *egress_mask = (uint16_t)(1u << (uint16_t)destination_port);
    }
    return 0;
}
