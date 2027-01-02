#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#define ROUNDS 4000000u
#define WORDS 256u

int main(void)
{
    uint64_t state = UINT64_C(0x9e3779b97f4a7c15);
    uint64_t data[WORDS];
    uint64_t checksum = 0;
    unsigned int i, round;

    for (i = 0; i < WORDS; ++i) {
        data[i] = (uint64_t)i * UINT64_C(0x100000001b3);
    }
    for (round = 0; round < ROUNDS; ++round) {
        unsigned int index;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        index = (unsigned int)(state & (WORDS - 1u));
        data[index] += state ^ (uint64_t)round;
        checksum += data[(index + 17u) & (WORDS - 1u)] ^ state;
    }
    printf("MATRIXFLOW_GUEST_OK rounds=%u checksum=%" PRIu64 "\n",
           ROUNDS, checksum);
    return checksum == 0 ? 2 : 0;
}
