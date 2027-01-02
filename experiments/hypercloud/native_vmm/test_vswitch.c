#include "mf_vswitch.h"

#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void make_frame(uint8_t frame[64], const uint8_t dst[6],
                       const uint8_t src[6]) {
    memset(frame, 0, 64);
    memcpy(frame, dst, 6);
    memcpy(frame + 6, src, 6);
    frame[12] = 0x08;
    frame[13] = 0x00;
}

int main(void) {
    struct mf_vswitch sw;
    const uint8_t a[6] = {0x02,0,0,0,0,0x0a};
    const uint8_t b[6] = {0x02,0,0,0,0,0x0b};
    const uint8_t c[6] = {0x02,0,0,0,0,0x0c};
    const uint8_t broadcast[6] = {0xff,0xff,0xff,0xff,0xff,0xff};
    uint8_t frame[64];
    uint16_t mask = 0;

    mf_vswitch_init(&sw, 0x0007u);
    make_frame(frame, broadcast, a);
    assert(mf_vswitch_forward_mask(&sw, 0, frame, sizeof(frame), 100, &mask) == 0);
    assert(mask == 0x0006u);
    assert(mf_vswitch_lookup(&sw, a, 100) == 0);

    make_frame(frame, a, b);
    assert(mf_vswitch_forward_mask(&sw, 1, frame, sizeof(frame), 200, &mask) == 0);
    assert(mask == 0x0001u);

    make_frame(frame, c, b);
    assert(mf_vswitch_forward_mask(&sw, 1, frame, sizeof(frame), 300, &mask) == 0);
    assert(mask == 0x0005u); /* unknown unicast floods, never reflects */

    make_frame(frame, a, b);
    assert(mf_vswitch_forward_mask(&sw, 1, frame, sizeof(frame),
                                    100 + MF_VSWITCH_FDB_TTL_MS, &mask) == 0);
    assert(mask == 0x0005u); /* aged destination is unknown */

    assert(mf_vswitch_forward_mask(&sw, 0, frame, 13, 500, &mask) == -EINVAL);
    assert(mf_vswitch_forward_mask(&sw, 7, frame, sizeof(frame), 500, &mask) == -EINVAL);
    assert(mf_vswitch_learn(&sw, broadcast, 0, 500) == -EINVAL);
    assert(!mf_vswitch_mac_is_unicast(broadcast));

    puts("MATRIXFLOW_NATIVE_VSWITCH_TEST_PASS learning=flood=unicast=aging=validated");
    return 0;
}
