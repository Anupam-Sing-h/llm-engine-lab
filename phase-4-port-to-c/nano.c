#if !defined(_WIN32)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#endif

#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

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

typedef struct {
    float *storage;
    float *x, *normalized, *projected, *query, *scores;
    float *gate, *up, *rotation, *logits;
    float *keys, *values;
    size_t position;
} RunState;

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

static int allocate_run_state(RunState *state, const Config *config)
{
    size_t dim = (size_t)config->dim;
    size_t head_size = dim / (size_t)config->n_heads;
    size_t kv_dim = head_size * (size_t)config->n_kv_heads;
    size_t seq = (size_t)config->seq_len;
    size_t layers = (size_t)config->n_layers;
    const size_t max_floats = SIZE_MAX / sizeof(float);
    if (seq > max_floats / kv_dim || layers > max_floats / (seq * kv_dim)) {
        return 0;
    }
    size_t cache_count = layers * seq * kv_dim;
    const struct {
        float **destination;
        size_t count;
    } buffers[] = {
        {&state->x, dim}, {&state->normalized, dim}, {&state->projected, dim},
        {&state->query, dim}, {&state->scores, seq},
        {&state->gate, (size_t)config->hidden_dim}, {&state->up, (size_t)config->hidden_dim},
        {&state->rotation, head_size}, {&state->logits, (size_t)config->vocab_size},
        {&state->keys, cache_count}, {&state->values, cache_count},
    };
    const size_t buffer_count = sizeof(buffers) / sizeof(buffers[0]);
    size_t total = 0;
    for (size_t i = 0; i < buffer_count; ++i) {
        if (buffers[i].count > max_floats - total) {
            return 0;
        }
        total += buffers[i].count;
    }
    state->storage = malloc(total * sizeof(float));
    if (state->storage == NULL) {
        return 0;
    }
    float *cursor = state->storage;
    for (size_t i = 0; i < buffer_count; ++i) {
        *buffers[i].destination = cursor;
        cursor += buffers[i].count;
    }
    return 1;
}

static float dot_product(const float *a, const float *b, size_t count)
{
    float sum = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static void matvec(float *out, const float *weights, const float *in, size_t rows, size_t cols)
{
    for (size_t row = 0; row < rows; ++row) {
        out[row] = dot_product(weights + row * cols, in, cols);
    }
}

static void rmsnorm(float *out, const float *in, const float *weights, size_t count)
{
    float inv_rms = 1.0f / sqrtf(dot_product(in, in, count) / (float)count + 1.0e-5f);
    for (size_t i = 0; i < count; ++i) {
        out[i] = weights[i] * (in[i] * inv_rms);
    }
}

static void softmax(float *values, size_t count)
{
    float max = values[0];
    for (size_t i = 1; i < count; ++i) {
        if (values[i] > max) {
            max = values[i];
        }
    }
    float sum = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        values[i] = expf(values[i] - max);
        sum += values[i];
    }
    for (size_t i = 0; i < count; ++i) {
        values[i] /= sum;
    }
}

static float silu(float x)
{
    float exp_neg_abs = expf(-fabsf(x));
    float numerator = x < 0.0f ? exp_neg_abs : 1.0f;
    return x * (numerator / (1.0f + exp_neg_abs));
}

static void rope_rotation(float *rotation, size_t head_size, size_t pos)
{
    for (size_t i = 0; i < head_size; i += 2) {
        float freq = 1.0f / powf(10000.0f, (float)i / (float)head_size);
        float angle = (float)pos * freq;
        rotation[i] = cosf(angle);
        rotation[i + 1] = sinf(angle);
    }
}

static void rotate_heads(float *vectors, size_t width, size_t head_size, const float *rotation)
{
    for (size_t head = 0; head < width; head += head_size) {
        for (size_t i = 0; i < head_size; i += 2) {
            float a = vectors[head + i];
            float b = vectors[head + i + 1];
            float re = rotation[i];
            float im = rotation[i + 1];
            vectors[head + i] = a * re - b * im;
            vectors[head + i + 1] = a * im + b * re;
        }
    }
}

static void attention(RunState *state, const float *keys, const float *values,
                      size_t heads, size_t kv_heads, size_t head_size)
{
    size_t kv_dim = kv_heads * head_size;
    size_t heads_per_kv = heads / kv_heads;
    size_t prefix = state->position + 1;
    float scale = sqrtf((float)head_size);

    for (size_t head = 0; head < heads; ++head) {
        size_t kv_start = (head / heads_per_kv) * head_size;
        const float *query = state->query + head * head_size;
        for (size_t t = 0; t < prefix; ++t) {
            const float *key = keys + t * kv_dim + kv_start;
            state->scores[t] = dot_product(key, query, head_size) / scale;
        }
        softmax(state->scores, prefix);

        float *out = state->normalized + head * head_size;
        memset(out, 0, head_size * sizeof(*out));
        for (size_t t = 0; t < prefix; ++t) {
            const float *value = values + t * kv_dim + kv_start;
            for (size_t i = 0; i < head_size; ++i) {
                out[i] += state->scores[t] * value[i];
            }
        }
    }
}

static const float *forward(const Checkpoint *checkpoint, RunState *state, uint32_t token)
{
    const Config *config = &checkpoint->config;
    if (state->position >= (size_t)config->seq_len || token >= config->vocab_size) {
        return NULL;
    }

    const Tensor *w = checkpoint->weights;
    size_t dim = (size_t)config->dim;
    size_t hidden = (size_t)config->hidden_dim;
    size_t seq = (size_t)config->seq_len;
    size_t heads = (size_t)config->n_heads;
    size_t kv_heads = (size_t)config->n_kv_heads;
    size_t head_size = dim / heads;
    size_t kv_dim = kv_heads * head_size;
    size_t pos = state->position;
    float *x = state->x;
    float *normalized = state->normalized;
    memcpy(x, w[EMB].values + (size_t)token * dim, dim * sizeof(*x));
    rope_rotation(state->rotation, head_size, pos);

    for (size_t layer = 0; layer < (size_t)config->n_layers; ++layer) {
        float *keys = state->keys + layer * seq * kv_dim;
        float *values = state->values + layer * seq * kv_dim;
        float *key = keys + pos * kv_dim;
        float *value = values + pos * kv_dim;

        rmsnorm(normalized, x, w[RMS_ATT].values + layer * dim, dim);
        matvec(state->query, w[WQ].values + layer * dim * dim, normalized, dim, dim);
        matvec(key, w[WK].values + layer * kv_dim * dim, normalized, kv_dim, dim);
        matvec(value, w[WV].values + layer * kv_dim * dim, normalized, kv_dim, dim);
        rotate_heads(state->query, dim, head_size, state->rotation);
        rotate_heads(key, kv_dim, head_size, state->rotation);

        attention(state, keys, values, heads, kv_heads, head_size);
        matvec(state->projected, w[WO].values + layer * dim * dim, normalized, dim, dim);
        for (size_t i = 0; i < dim; ++i) {
            x[i] += state->projected[i];
        }

        rmsnorm(normalized, x, w[RMS_FFN].values + layer * dim, dim);
        matvec(state->gate, w[W1].values + layer * hidden * dim, normalized, hidden, dim);
        matvec(state->up, w[W3].values + layer * hidden * dim, normalized, hidden, dim);
        for (size_t i = 0; i < hidden; ++i) {
            state->gate[i] = silu(state->gate[i]) * state->up[i];
        }
        matvec(state->projected, w[W2].values + layer * dim * hidden, state->gate, dim, hidden);
        for (size_t i = 0; i < dim; ++i) {
            x[i] += state->projected[i];
        }
    }

    rmsnorm(normalized, x, w[RMS_FINAL].values, dim);
    matvec(state->logits, w[WCLS].values, normalized, (size_t)config->vocab_size, dim);
    ++state->position;
    return state->logits;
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

static int parse_token(const char *text, uint32_t vocab_size, uint32_t *token)
{
    if (*text == '\0') {
        return 0;
    }
    uint64_t value = 0;
    for (; *text != '\0'; ++text) {
        if (*text < '0' || *text > '9') {
            return 0;
        }
        value = 10 * value + (uint32_t)(*text - '0');
        if (value >= vocab_size) {
            return 0;
        }
    }
    *token = (uint32_t)value;
    return 1;
}

static FILE *open_replay_output(const char *path)
{
#ifdef _WIN32
    int fd = _open(path, _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd < 0) {
        return NULL;
    }
    FILE *output = _fdopen(fd, "wb");
    if (output == NULL) {
        int error = errno;
        _close(fd);
        errno = error;
    }
    return output;
#else
    return fopen(path, "wbx");
#endif
}

static int replay(const Checkpoint *checkpoint, const char *path, size_t count, char **args)
{
    const Config *config = &checkpoint->config;
    if (count > (size_t)config->seq_len) {
        fprintf(stderr, "position %" PRId32 " is outside the model context\n", config->seq_len);
        return EXIT_FAILURE;
    }
    uint32_t *tokens = count <= SIZE_MAX / sizeof(*tokens) ? malloc(count * sizeof(*tokens)) : NULL;
    if (tokens == NULL) {
        fprintf(stderr, "could not allocate replay tokens\n");
        return EXIT_FAILURE;
    }
    for (size_t pos = 0; pos < count; ++pos) {
        if (!parse_token(args[pos], config->vocab_size, &tokens[pos])) {
            fprintf(stderr, "invalid token ID at position %" PRIuMAX ": %s\n",
                    (uintmax_t)pos, args[pos]);
            free(tokens);
            return EXIT_FAILURE;
        }
    }

    RunState state = {0};
    if (!allocate_run_state(&state, config)) {
        fprintf(stderr, "could not allocate forward state\n");
        free(tokens);
        return EXIT_FAILURE;
    }
    FILE *output = open_replay_output(path);
    int ok = output != NULL;
    if (!ok) {
        perror(path);
    } else {
        size_t vocab_size = (size_t)config->vocab_size;
        for (size_t pos = 0; pos < count; ++pos) {
            const float *logits = forward(checkpoint, &state, tokens[pos]);
            if (logits == NULL) {
                fprintf(stderr, "could not run forward at position %" PRIuMAX "\n", (uintmax_t)pos);
                ok = 0;
                break;
            }
            if (fwrite(logits, sizeof(*logits), vocab_size, output) != vocab_size) {
                perror(path);
                ok = 0;
                break;
            }
        }
        if (fclose(output) != 0 && ok) {
            perror(path);
            ok = 0;
        }
    }
    free(state.storage);
    free(tokens);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv)
{
    int inspect = argc == 2;
    if (!inspect && (argc < 5 || strcmp(argv[2], "replay") != 0)) {
        fprintf(stderr, "usage: %s CHECKPOINT\n"
                        "       %s CHECKPOINT replay OUT ID [ID ...]\n", argv[0], argv[0]);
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
    int result = EXIT_SUCCESS;
    if (error != NULL) {
        fprintf(stderr, "%s: %s\n", argv[1], error);
        result = EXIT_FAILURE;
    } else if (inspect) {
        print_checkpoint(&checkpoint);
    } else {
        result = replay(&checkpoint, argv[3], (size_t)(argc - 4), argv + 4);
    }
    free(checkpoint.payload);
    return result;
}
