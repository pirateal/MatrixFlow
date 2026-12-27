// Query actual userspace GID metadata through libibverbs.
// Raw GID values and IP addresses are intentionally never printed.
#include <infiniband/verbs.h>
#include <net/if.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int gid_is_zero(const union ibv_gid *gid) {
    for (size_t i = 0; i < sizeof(gid->raw); ++i) {
        if (gid->raw[i] != 0) return 0;
    }
    return 1;
}

static const char *gid_type_name(uint32_t type) {
    switch (type) {
        case IBV_GID_TYPE_ROCE_V1: return "RoCE v1";
        case IBV_GID_TYPE_ROCE_V2: return "RoCE v2";
        case IBV_GID_TYPE_IB: return "InfiniBand";
        default: return "unknown";
    }
}

int main(void) {
    int count = 0;
    struct ibv_device **devices = ibv_get_device_list(&count);
    if (!devices) {
        fprintf(stderr, "ibv_get_device_list failed\n");
        return 2;
    }

    printf("{\"devices\":[");
    int first_device = 1;
    for (int i = 0; i < count; ++i) {
        const char *name = ibv_get_device_name(devices[i]);
        if (!name) continue;
        struct ibv_context *ctx = ibv_open_device(devices[i]);
        if (!ctx) continue;

        struct ibv_device_attr dev_attr;
        if (ibv_query_device(ctx, &dev_attr) != 0) {
            ibv_close_device(ctx);
            continue;
        }

        if (!first_device) printf(",");
        first_device = 0;
        printf("{\"name\":\"%s\",\"gids\":[", name);
        int first_gid = 1;
        for (uint8_t port = 1; port <= dev_attr.phys_port_cnt; ++port) {
            struct ibv_port_attr port_attr;
            if (ibv_query_port(ctx, port, &port_attr) != 0) continue;

            for (uint32_t index = 0; index < (uint32_t)port_attr.gid_tbl_len; ++index) {
                struct ibv_gid_entry entry;
                memset(&entry, 0, sizeof(entry));
                if (ibv_query_gid_ex(ctx, port, index, &entry, 0) != 0) continue;
                if (gid_is_zero(&entry.gid)) continue;

                char ifname[IF_NAMESIZE] = {0};
                const char *netdev = NULL;
                if (entry.ndev_ifindex != 0 &&
                    if_indextoname(entry.ndev_ifindex, ifname) != NULL) {
                    netdev = ifname;
                }

                if (!first_gid) printf(",");
                first_gid = 0;
                printf("{\"port\":%u,\"index\":%u,\"type\":\"%s\","
                       "\"netdev\":",
                       entry.port_num, entry.gid_index, gid_type_name(entry.gid_type));
                if (netdev) printf("\"%s\"", netdev);
                else printf("null");
                printf(",\"ifindex\":%u}", entry.ndev_ifindex);
            }
        }
        printf("]}");
        ibv_close_device(ctx);
    }
    printf("]}\n");

    ibv_free_device_list(devices);
    return 0;
}
