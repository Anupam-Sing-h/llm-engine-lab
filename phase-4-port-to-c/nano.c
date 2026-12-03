#if !defined(_WIN32)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#endif

#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { HEADER_BYTES = 28, FP32_BYTES = 4 };

typedef struct {
    int32_t dim, hidden_dim, n_layers, n_heads, n_kv_heads;
    uint32_t vocab_size;
    int32_t seq_len;
} Config;

typedef enum {
    EMB, RMS_ATT, WQ, WK, WV, WO, RMS_FFN, W1, W2, W3, RMS_FINAL,
    ROPE_RE, ROPE_IM, WCLS, TENSOR_COUNT
} Weight;

typedef struct {
    const char *name;
    size_t count;
    const float *values;
} Tensor;

typedef struct {
    Config config;
    float *payload;
    Tensor weights[TENSOR_COUNT];
} Checkpoint;

typedef struct {
    const char *name;
    size_t shape[3];
} TensorSpec;

static uint32_t little_endian_u32(const unsigned char *bytes)
{
    return (uint32_t)bytes[0] | (uint32_t)bytes[1] << 8 |
           (uint32_t)bytes[2] << 16 | (uint32_t)bytes[3] << 24;
}

static int32_t little_endian_i32(const unsigned char *bytes)
{
    uint32_t bits = little_endian_u32(bytes);
    if (bits <= INT32_MAX) {
        return (int32_t)bits;
    }
    return -1 - (int32_t)(UINT32_MAX - bits);
}

static int supports_checkpoint_floats(void)
{
    const float one = 1.0f;
    const unsigned char little_endian_one[FP32_BYTES] = {0, 0, 0x80, 0x3f};
    return CHAR_BIT == 8 && sizeof(float) == FP32_BYTES &&
           FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
           FLT_MIN_EXP == -125 && FLT_MAX_EXP == 128 &&
           memcmp(&one, little_endian_one, sizeof(little_endian_one)) == 0;
}

static int checkpoint_size(FILE *file, uintmax_t *bytes)
{
#ifdef _WIN32
    struct _stati64 info;
    int result = _fstati64(_fileno(file), &info);
#else
    struct stat info;
    int result = fstat(fileno(file), &info);
#endif
    if (result != 0 || info.st_size < 0) {
        return 0;
    }
    *bytes = (uintmax_t)info.st_size;
    return 1;
}

static const char *read_checkpoint(FILE *file, Checkpoint *checkpoint)
{
    if (!supports_checkpoint_floats()) {
        return "checkpoint requires a little-endian IEEE 754 binary32 host";
    }

    unsigned char header[HEADER_BYTES];
    if (fread(header, 1, sizeof(header), file) != sizeof(header)) {
        return ferror(file) ? "could not read checkpoint header" : "truncated checkpoint header";
    }

    int32_t signed_vocab = little_endian_i32(header + 20);
    Config config = {
        little_endian_i32(header),      little_endian_i32(header + 4),
        little_endian_i32(header + 8),  little_endian_i32(header + 12),
        little_endian_i32(header + 16), 0,
        little_endian_i32(header + 24)
    };
    if (config.dim <= 0 || config.hidden_dim <= 0 || config.n_layers <= 0 ||
        config.n_heads <= 0 || config.n_kv_heads <= 0 || signed_vocab == 0 ||
        config.seq_len <= 0) {
        return "invalid checkpoint dimensions";
    }
    if (config.dim % config.n_heads != 0 || config.n_heads % config.n_kv_heads != 0 ||
        (config.dim / config.n_heads) % 2 != 0) {
        return "invalid attention head dimensions";
    }

    int tied = signed_vocab > 0;
    config.vocab_size = (uint32_t)(tied ? signed_vocab : -(int64_t)signed_vocab);
    size_t dim = (size_t)config.dim;
    size_t hidden = (size_t)config.hidden_dim;
    size_t layers = (size_t)config.n_layers;
    size_t vocab = (size_t)config.vocab_size;
    size_t seq = (size_t)config.seq_len;
    size_t head_size = dim / (size_t)config.n_heads;
    size_t kv_dim = (size_t)config.n_kv_heads * head_size;
    const TensorSpec specs[TENSOR_COUNT] = {
        [EMB]       = {"emb",       {vocab, dim, 1}},
        [RMS_ATT]   = {"rms_att",   {layers, dim, 1}},
        [WQ]        = {"wq",        {layers, dim, dim}},
        [WK]        = {"wk",        {layers, kv_dim, dim}},
        [WV]        = {"wv",        {layers, kv_dim, dim}},
        [WO]        = {"wo",        {layers, dim, dim}},
        [RMS_FFN]   = {"rms_ffn",   {layers, dim, 1}},
        [W1]        = {"w1",        {layers, hidden, dim}},
        [W2]        = {"w2",        {layers, dim, hidden}},
        [W3]        = {"w3",        {layers, hidden, dim}},
        [RMS_FINAL] = {"rms_final", {dim, 1, 1}},
        [ROPE_RE]   = {"rope_re",   {seq, head_size / 2, 1}},
        [ROPE_IM]   = {"rope_im",   {seq, head_size / 2, 1}},
        [WCLS]      = {"wcls",      {vocab, dim, 1}},
    };

    size_t stored_tensors = tied ? WCLS : TENSOR_COUNT;
    size_t total = 0;
    const size_t max_floats = (SIZE_MAX - HEADER_BYTES) / FP32_BYTES;
    for (size_t i = 0; i < stored_tensors; ++i) {
        size_t count = 1;
        for (size_t axis = 0; axis < 3; ++axis) {
            size_t length = specs[i].shape[axis];
            if (count > max_floats / length) {
                return "checkpoint tensor sizes exceed addressable memory";
            }
            count *= length;
        }
        if (count > max_floats - total) {
            return "checkpoint payload size exceeds addressable memory";
        }
        checkpoint->weights[i].name = specs[i].name;
        checkpoint->weights[i].count = count;
        total += count;
    }

    uintmax_t actual_bytes;
    size_t expected_bytes = HEADER_BYTES + FP32_BYTES * total;
    if (!checkpoint_size(file, &actual_bytes)) {
        return "could not determine checkpoint size";
    }
    if (actual_bytes < expected_bytes) {
        return "truncated checkpoint payload";
    }
    if (actual_bytes > expected_bytes) {
        return "trailing checkpoint data";
    }

    checkpoint->payload = malloc(total * sizeof(*checkpoint->payload));
    if (checkpoint->payload == NULL) {
        return "could not allocate checkpoint payload";
    }
    if (fread(checkpoint->payload, sizeof(*checkpoint->payload), total, file) != total) {
        return ferror(file) ? "could not read checkpoint payload" : "truncated checkpoint payload";
    }
    if (fgetc(file) != EOF) {
        return "trailing checkpoint data";
    }
    if (ferror(file)) {
        return "could not read checkpoint payload";
    }

    const float *cursor = checkpoint->payload;
    for (size_t i = 0; i < stored_tensors; ++i) {
        checkpoint->weights[i].values = cursor;
        cursor += checkpoint->weights[i].count;
    }
    if (tied) {
        checkpoint->weights[WCLS] = checkpoint->weights[EMB];
        checkpoint->weights[WCLS].name = specs[WCLS].name;
    }
    checkpoint->config = config;
    return NULL;
}

static void print_checkpoint(const Checkpoint *checkpoint)
{
    const Config *config = &checkpoint->config;
    printf("header_bytes %d\n", HEADER_BYTES);
    printf("config %" PRId32 " %" PRId32 " %" PRId32 " %" PRId32 " %" PRId32
           " %" PRIu32 " %" PRId32 "\n",
           config->dim, config->hidden_dim, config->n_layers, config->n_heads,
           config->n_kv_heads, config->vocab_size, config->seq_len);
    printf("classifier %s\n", checkpoint->weights[EMB].values == checkpoint->weights[WCLS].values
                              ? "tied" : "untied");
    for (size_t i = 0; i < TENSOR_COUNT; ++i) {
        const Tensor *tensor = &checkpoint->weights[i];
        size_t offset = HEADER_BYTES + FP32_BYTES * (size_t)(tensor->values - checkpoint->payload);
        uint32_t first = little_endian_u32((const unsigned char *)tensor->values);
        uint32_t last = little_endian_u32((const unsigned char *)(tensor->values + tensor->count - 1));
        printf("tensor %s %" PRIuMAX " %" PRIuMAX " %08" PRIx32 " %08" PRIx32 "\n",
               tensor->name, (uintmax_t)offset, (uintmax_t)tensor->count, first, last);
    }
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s CHECKPOINT\n", argv[0]);
        return EXIT_FAILURE;
    }
    FILE *file = fopen(argv[1], "rb");
    if (file == NULL) {
        perror(argv[1]);
        return EXIT_FAILURE;
    }

    Checkpoint checkpoint = {0};
    const char *error = read_checkpoint(file, &checkpoint);
    fclose(file);
    if (error == NULL) {
        print_checkpoint(&checkpoint);
    } else {
        fprintf(stderr, "%s: %s\n", argv[1], error);
    }
    free(checkpoint.payload);
    return error == NULL ? EXIT_SUCCESS : EXIT_FAILURE;
}
