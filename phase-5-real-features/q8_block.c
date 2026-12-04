/* Decode GGML Q8_0 blocks and dot them with FP32 activations. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

enum { WIDTH = 32, BLOCK_BYTES = 34 };

static float block_scale(const uint8_t *block) {
    unsigned bits = block[0] | (unsigned)block[1] << 8;
    unsigned exponent = (bits >> 10) & 31;
    unsigned fraction = bits & 1023;
    float value;
    if (exponent == 0)
        value = ldexpf((float)fraction, -24);
    else if (exponent == 31)
        value = fraction ? NAN : INFINITY;
    else
        value = ldexpf((float)(1024 + fraction), (int)exponent - 25);
    return bits & 0x8000 ? -value : value;
}

static int signed_weight(uint8_t byte) {
    return byte < 128 ? byte : (int)byte - 256;
}

static void decode_q8_0(const uint8_t *block, float *out) {
    float scale = block_scale(block);
    for (int i = 0; i < WIDTH; ++i)
        out[i] = scale * signed_weight(block[2 + i]);
}

static float dot_q8_0(const uint8_t *block, const float *x) {
    float sum = 0;
    for (int i = 0; i < WIDTH; ++i)
        sum += x[i] * signed_weight(block[2 + i]);
    return block_scale(block) * sum;
}

/* The fixture input is a sequence of packed blocks. Repeat the deterministic
   FP32 activation vector for each block and print one complete row dot. */
int main(void) {
#ifdef _WIN32
    if (_setmode(0, _O_BINARY) == -1) return 1;
#endif
    uint8_t block[BLOCK_BYTES];
    float x[WIDTH], decoded[WIDTH], dot = 0;
    for (int i = 0; i < WIDTH; ++i)
        x[i] = (float)(i % 13 - 6) / 8;
    size_t n;
    while ((n = fread(block, 1, sizeof block, stdin)) == sizeof block) {
        decode_q8_0(block, decoded);
        for (int i = 0; i < WIDTH; ++i)
            printf("%.9g ", decoded[i]);
        putchar('\n');
        dot += dot_q8_0(block, x);
    }
    if (n || ferror(stdin)) {
        fputs("could not read a complete Q8_0 block\n", stderr);
        return 1;
    }
    printf("%.9g\n", dot);
    return 0;
}
