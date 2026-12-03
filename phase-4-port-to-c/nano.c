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
#include <windows.h>
#include <shellapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "shell32.lib")
#endif
#endif

enum { HEADER_BYTES = 28, FP32_BYTES = 4, BOS = 1, INT8_GROUP_SIZE = 32 };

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
    float scale;
    int8_t values[INT8_GROUP_SIZE];
} Int8Group;

typedef struct {
    const char *name;
    size_t count;
    const float *values;
    const Int8Group *groups;
} Tensor;

typedef struct {
    Config config;
    float *payload;
    Int8Group *int8_weights;
    Tensor weights[TENSOR_COUNT];
} Checkpoint;

typedef struct {
    const char *name;
    size_t shape[3];
} TensorSpec;

typedef struct {
    float *storage;
    Int8Group *int8_input;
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

static size_t int8_group_count(size_t width)
{
    return 1 + (width - 1) / INT8_GROUP_SIZE;
}

static int quantize_group(Int8Group *group, const float *values, size_t count)
{
    float max_abs = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        float magnitude = fabsf(values[i]);
        if (!isfinite(magnitude)) {
            return 0;
        }
        if (magnitude > max_abs) {
            max_abs = magnitude;
        }
    }

    memset(group->values, 0, sizeof(group->values));
    group->scale = 0.0f;
    if (max_abs == 0.0f) {
        return 1;
    }
    float scale = max_abs / 127.0f;
    if (scale < FLT_TRUE_MIN) {
        scale = FLT_TRUE_MIN;
    }
    group->scale = scale;
    for (size_t i = 0; i < count; ++i) {
        int rounded = (int)roundf(values[i] / scale);
        if (rounded > 127) {
            rounded = 127;
        } else if (rounded < -127) {
            rounded = -127;
        }
        group->values[i] = (int8_t)rounded;
    }
    return 1;
}

static int quantize_row(Int8Group *groups, const float *values, size_t width)
{
    for (size_t col = 0; col < width; col += INT8_GROUP_SIZE) {
        size_t count = width - col;
        if (count > INT8_GROUP_SIZE) {
            count = INT8_GROUP_SIZE;
        }
        if (!quantize_group(groups++, values + col, count)) {
            return 0;
        }
    }
    return 1;
}

static const char *pack_checkpoint(Checkpoint *checkpoint)
{
    size_t dim = (size_t)checkpoint->config.dim;
    const size_t widths[TENSOR_COUNT] = {
        [WQ] = dim, [WK] = dim, [WV] = dim, [WO] = dim,
        [W1] = dim, [W2] = (size_t)checkpoint->config.hidden_dim,
        [W3] = dim, [WCLS] = dim,
    };
    size_t total_groups = 0, retained_count = 0;
    for (size_t i = 0; i < TENSOR_COUNT; ++i) {
        size_t width = widths[i], count = checkpoint->weights[i].count;
        if (width != 0) {
            size_t row_groups = int8_group_count(width);
            size_t rows = count / width;
            if (rows > (SIZE_MAX / sizeof(Int8Group) - total_groups) / row_groups) {
                return "grouped int8 tensor sizes exceed addressable memory";
            }
            total_groups += rows * row_groups;
        } else if (i != ROPE_RE && i != ROPE_IM) {
            retained_count += count;
        }
    }

    Int8Group *packed = malloc(total_groups * sizeof(*packed));
    float *retained = malloc(retained_count * sizeof(*retained));
    if (packed == NULL || retained == NULL) {
        free(packed);
        free(retained);
        return "could not allocate grouped int8 weights";
    }

    Tensor tensors[TENSOR_COUNT];
    memcpy(tensors, checkpoint->weights, sizeof(tensors));
    Int8Group *group_cursor = packed;
    float *float_cursor = retained;
    for (size_t i = 0; i < TENSOR_COUNT; ++i) {
        Tensor *tensor = &tensors[i];
        size_t width = widths[i];
        if (width != 0) {
            tensor->groups = group_cursor;
            size_t row_groups = int8_group_count(width);
            for (size_t row = 0; row < tensor->count; row += width) {
                if (!quantize_row(group_cursor, tensor->values + row, width)) {
                    free(packed);
                    free(retained);
                    return "non-finite weights in grouped int8 projection";
                }
                group_cursor += row_groups;
            }
            tensor->values = NULL;
        } else if (i == ROPE_RE || i == ROPE_IM) {
            tensor->values = NULL;
        } else {
            memcpy(float_cursor, tensor->values, tensor->count * sizeof(float));
            tensor->values = float_cursor;
            float_cursor += tensor->count;
        }
    }

    free(checkpoint->payload);
    checkpoint->payload = retained;
    checkpoint->int8_weights = packed;
    memcpy(checkpoint->weights, tensors, sizeof(tensors));
    return NULL;
}

static void free_run_state(RunState *state)
{
    free(state->int8_input);
    free(state->storage);
}

static int allocate_run_state(RunState *state, const Checkpoint *checkpoint)
{
    const Config *config = &checkpoint->config;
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
    if (checkpoint->int8_weights != NULL) {
        size_t hidden = (size_t)config->hidden_dim;
        size_t groups = int8_group_count(hidden > dim ? hidden : dim);
        state->int8_input = malloc(groups * sizeof(*state->int8_input));
        if (state->int8_input == NULL) {
            free_run_state(state);
            return 0;
        }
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

static void matvec_int8(float *out, const Int8Group *weights, const Int8Group *input,
                        size_t rows, size_t groups)
{
    for (size_t row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (size_t group = 0; group < groups; ++group) {
            const Int8Group *weight_group = weights + row * groups + group;
            const Int8Group *input_group = input + group;
            int32_t dot = 0;
            for (size_t i = 0; i < INT8_GROUP_SIZE; ++i) {
                dot += (int32_t)weight_group->values[i] * (int32_t)input_group->values[i];
            }
            sum += (float)((double)dot * weight_group->scale * input_group->scale);
        }
        out[row] = sum;
    }
}

static int prepare_projection_input(RunState *state, const float *in, size_t cols)
{
    return state->int8_input == NULL || quantize_row(state->int8_input, in, cols);
}

static void project(float *out, const Tensor *weights, const float *in, const RunState *state,
                    size_t layer, size_t rows, size_t cols)
{
    size_t first_row = layer * rows;
    if (state->int8_input == NULL) {
        matvec(out, weights->values + first_row * cols, in, rows, cols);
    } else {
        size_t groups = int8_group_count(cols);
        matvec_int8(out, weights->groups + first_row * groups, state->int8_input, rows, groups);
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
        if (!prepare_projection_input(state, normalized, dim)) {
            return NULL;
        }
        project(state->query, &w[WQ], normalized, state, layer, dim, dim);
        project(key, &w[WK], normalized, state, layer, kv_dim, dim);
        project(value, &w[WV], normalized, state, layer, kv_dim, dim);
        rotate_heads(state->query, dim, head_size, state->rotation);
        rotate_heads(key, kv_dim, head_size, state->rotation);

        attention(state, keys, values, heads, kv_heads, head_size);
        if (!prepare_projection_input(state, normalized, dim)) {
            return NULL;
        }
        project(state->projected, &w[WO], normalized, state, layer, dim, dim);
        for (size_t i = 0; i < dim; ++i) {
            x[i] += state->projected[i];
        }

        rmsnorm(normalized, x, w[RMS_FFN].values + layer * dim, dim);
        if (!prepare_projection_input(state, normalized, dim)) {
            return NULL;
        }
        project(state->gate, &w[W1], normalized, state, layer, hidden, dim);
        project(state->up, &w[W3], normalized, state, layer, hidden, dim);
        for (size_t i = 0; i < hidden; ++i) {
            state->gate[i] = silu(state->gate[i]) * state->up[i];
        }
        if (!prepare_projection_input(state, state->gate, hidden)) {
            return NULL;
        }
        project(state->projected, &w[W2], state->gate, state, layer, dim, hidden);
        for (size_t i = 0; i < dim; ++i) {
            x[i] += state->projected[i];
        }
    }

    rmsnorm(normalized, x, w[RMS_FINAL].values, dim);
    if (!prepare_projection_input(state, normalized, dim)) {
        return NULL;
    }
    project(state->logits, &w[WCLS], normalized, state, 0, (size_t)config->vocab_size, dim);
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

#ifdef _WIN32
static wchar_t *wide_path(const char *path)
{
    int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (count == 0 || (size_t)count > SIZE_MAX / sizeof(wchar_t)) {
        errno = EINVAL;
        return NULL;
    }
    wchar_t *wide = malloc((size_t)count * sizeof(*wide));
    if (wide != NULL && MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1,
                                          wide, count) == 0) {
        free(wide);
        errno = EINVAL;
        return NULL;
    }
    return wide;
}
#endif

static FILE *open_input(const char *path)
{
#ifdef _WIN32
    wchar_t *wide = wide_path(path);
    if (wide == NULL) {
        return NULL;
    }
    FILE *input = _wfopen(wide, L"rb");
    int error = errno;
    free(wide);
    errno = error;
    return input;
#else
    return fopen(path, "rb");
#endif
}

static FILE *open_replay_output(const char *path)
{
#ifdef _WIN32
    wchar_t *wide = wide_path(path);
    if (wide == NULL) {
        return NULL;
    }
    int fd = _wopen(wide, _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
    int open_error = errno;
    free(wide);
    errno = open_error;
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
    if (!allocate_run_state(&state, checkpoint)) {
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
    free_run_state(&state);
    free(tokens);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

typedef struct {
    unsigned char *bytes;
    size_t length;
    float score;
} TokenPiece;

typedef struct {
    TokenPiece *pieces;
    const TokenPiece **lookup;
    size_t count;
    size_t max_length;
} Tokenizer;

typedef struct {
    unsigned char pending[4];
    size_t length;
} Decoder;

static void free_tokenizer(Tokenizer *tokenizer)
{
    for (size_t i = 0; i < tokenizer->count; ++i) {
        free(tokenizer->pieces[i].bytes);
    }
    free(tokenizer->lookup);
    free(tokenizer->pieces);
}

static int compare_piece_bytes(const unsigned char *left, size_t length, const TokenPiece *right)
{
    size_t shared = length < right->length ? length : right->length;
    int order = memcmp(left, right->bytes, shared);
    if (order != 0) {
        return order;
    }
    return (length > right->length) - (length < right->length);
}

static int compare_token_index(const void *left, const void *right)
{
    const TokenPiece *a = *(const TokenPiece *const *)left;
    const TokenPiece *b = *(const TokenPiece *const *)right;
    int order = compare_piece_bytes(a->bytes, a->length, b);
    return order != 0 ? order : (a < b) - (a > b);
}

static const char *read_tokenizer(FILE *file, uint32_t vocab_size, Tokenizer *tokenizer)
{
    unsigned char header[4];
    if (fread(header, 1, sizeof(header), file) != sizeof(header)) {
        return ferror(file) ? "could not read tokenizer header" : "truncated tokenizer header";
    }
    uint32_t declared_max = little_endian_u32(header);
    uintmax_t file_size;
    if (!checkpoint_size(file, &file_size)) {
        return "could not determine tokenizer size";
    }
    if (file_size < sizeof(header) + UINT64_C(8) * vocab_size) {
        return "truncated tokenizer records";
    }
    uintmax_t remaining = file_size - sizeof(header);
    size_t count = (size_t)vocab_size;
    if (count > SIZE_MAX / sizeof(*tokenizer->pieces) ||
        count > SIZE_MAX / sizeof(*tokenizer->lookup)) {
        return "tokenizer vocabulary is too large";
    }
    tokenizer->pieces = calloc(count, sizeof(*tokenizer->pieces));
    tokenizer->lookup = malloc(count * sizeof(*tokenizer->lookup));
    if (tokenizer->pieces == NULL || tokenizer->lookup == NULL) {
        return "could not allocate tokenizer vocabulary";
    }

    for (size_t i = 0; i < count; ++i) {
        unsigned char record[8];
        if (remaining < sizeof(record) || fread(record, 1, sizeof(record), file) != sizeof(record)) {
            return ferror(file) ? "could not read tokenizer record" : "truncated tokenizer record";
        }
        remaining -= sizeof(record);
        int32_t signed_length = little_endian_i32(record + 4);
        if (signed_length < 0 || (uint32_t)signed_length > declared_max) {
            return "invalid tokenizer piece length";
        }
        size_t length = (size_t)signed_length;
        if (length > remaining) {
            return "truncated tokenizer piece";
        }

        TokenPiece *piece = &tokenizer->pieces[i];
        piece->bytes = malloc(length + 1);
        if (piece->bytes == NULL) {
            return "could not allocate tokenizer piece";
        }
        ++tokenizer->count;
        if (fread(piece->bytes, 1, length, file) != length) {
            return ferror(file) ? "could not read tokenizer piece" : "truncated tokenizer piece";
        }
        remaining -= length;
        piece->bytes[length] = '\0';
        piece->length = length;
        uint32_t score_bits = little_endian_u32(record);
        memcpy(&piece->score, &score_bits, sizeof(piece->score));
        tokenizer->lookup[i] = piece;
        if (length > tokenizer->max_length) {
            tokenizer->max_length = length;
        }
    }
    if (remaining != 0 || fgetc(file) != EOF) {
        return "tokenizer has more entries than the checkpoint vocabulary";
    }
    if (ferror(file)) {
        return "could not finish reading tokenizer";
    }
    qsort(tokenizer->lookup, count, sizeof(*tokenizer->lookup), compare_token_index);
    return NULL;
}

static const TokenPiece *find_piece(const Tokenizer *tokenizer, const unsigned char *bytes,
                                    size_t length)
{
    size_t lo = 0;
    size_t hi = tokenizer->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (compare_piece_bytes(bytes, length, tokenizer->lookup[mid]) > 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < tokenizer->count && compare_piece_bytes(bytes, length, tokenizer->lookup[lo]) == 0) {
        return tokenizer->lookup[lo];
    }
    return NULL;
}

static size_t utf8_lead_width(unsigned char byte)
{
    if (byte <= 0x7f) {
        return 1;
    }
    if (byte >= 0xc2 && byte <= 0xdf) {
        return 2;
    }
    if (byte >= 0xe0 && byte <= 0xef) {
        return 3;
    }
    if (byte >= 0xf0 && byte <= 0xf4) {
        return 4;
    }
    return 0;
}

static int utf8_continuation(unsigned char first, size_t index, unsigned char byte)
{
    if (byte < 0x80 || byte > 0xbf) {
        return 0;
    }
    if (index != 1) {
        return 1;
    }
    return !(first == 0xe0 && byte < 0xa0) && !(first == 0xed && byte > 0x9f) &&
           !(first == 0xf0 && byte < 0x90) && !(first == 0xf4 && byte > 0x8f);
}

static size_t utf8_codepoint_width(const unsigned char *bytes, size_t remaining)
{
    size_t width = utf8_lead_width(bytes[0]);
    if (width > remaining) {
        return 0;
    }
    for (size_t i = 1; i < width; ++i) {
        if (!utf8_continuation(bytes[0], i, bytes[i])) {
            return 0;
        }
    }
    return width;
}

static const char *seed_prompt_ids(const Tokenizer *tokenizer, const unsigned char *bytes,
                                   size_t length, uint32_t *ids, size_t *count)
{
    ids[(*count)++] = BOS;
    if (length == 0) {
        return NULL;
    }
    const TokenPiece *space = find_piece(tokenizer, (const unsigned char *)" ", 1);
    if (space == NULL) {
        return "tokenizer has no space piece";
    }
    ids[(*count)++] = (uint32_t)(space - tokenizer->pieces);

    for (size_t offset = 0; offset < length;) {
        size_t width = utf8_codepoint_width(bytes + offset, length - offset);
        if (width == 0) {
            return "prompt is not valid UTF-8";
        }
        const TokenPiece *piece = find_piece(tokenizer, bytes + offset, width);
        if (piece != NULL) {
            ids[(*count)++] = (uint32_t)(piece - tokenizer->pieces);
        } else {
            for (size_t i = 0; i < width; ++i) {
                uint32_t token = (uint32_t)bytes[offset + i] + 3;
                if (token >= tokenizer->count) {
                    return "tokenizer is missing a byte fallback ID";
                }
                ids[(*count)++] = token;
            }
        }
        offset += width;
    }
    return NULL;
}

static void merge_prompt_ids(const Tokenizer *tokenizer, uint32_t *ids, size_t *count,
                             unsigned char *pair)
{
    for (;;) {
        float best_score = -1.0e10f;
        const TokenPiece *best = NULL;
        size_t best_index = 0;
        for (size_t i = 0; i + 1 < *count; ++i) {
            const TokenPiece *left = &tokenizer->pieces[ids[i]];
            const TokenPiece *right = &tokenizer->pieces[ids[i + 1]];
            if (right->length > tokenizer->max_length - left->length) {
                continue;
            }
            memcpy(pair, left->bytes, left->length);
            memcpy(pair + left->length, right->bytes, right->length);
            const TokenPiece *piece = find_piece(tokenizer, pair, left->length + right->length);
            if (piece != NULL && piece->score > best_score) {
                best = piece;
                best_score = piece->score;
                best_index = i;
            }
        }
        if (best == NULL) {
            return;
        }
        ids[best_index] = (uint32_t)(best - tokenizer->pieces);
        memmove(ids + best_index + 1, ids + best_index + 2,
                (*count - best_index - 2) * sizeof(*ids));
        --*count;
    }
}

static const char *encode_prompt(const Tokenizer *tokenizer, const char *utf8,
                                 uint32_t **ids, size_t *count)
{
    if (tokenizer->count <= BOS) {
        return "tokenizer is missing the BOS token";
    }
    size_t length = strlen(utf8);
    if (length > SIZE_MAX / sizeof(**ids) - 2) {
        return "prompt is too long";
    }
    uint32_t *tokens = malloc((length + 2) * sizeof(*tokens));
    if (tokens == NULL) {
        return "could not allocate prompt tokens";
    }
    size_t size = 0;
    const char *error = seed_prompt_ids(tokenizer, (const unsigned char *)utf8, length, tokens, &size);
    if (error == NULL && size > 1) {
        unsigned char *pair = malloc(tokenizer->max_length);
        if (pair == NULL) {
            error = "could not allocate tokenizer merge buffer";
        } else {
            merge_prompt_ids(tokenizer, tokens, &size, pair);
            free(pair);
        }
    }
    if (error != NULL) {
        free(tokens);
        return error;
    }
    *ids = tokens;
    *count = size;
    return NULL;
}

static int token_hex_digit(unsigned char byte)
{
    if (byte >= '0' && byte <= '9') {
        return byte - '0';
    }
    if (byte >= 'a' && byte <= 'f') {
        return byte - 'a' + 10;
    }
    if (byte >= 'A' && byte <= 'F') {
        return byte - 'A' + 10;
    }
    return -1;
}

static int write_decoded_utf8(Decoder *decoder, const unsigned char *bytes, size_t length,
                              FILE *out)
{
    static const unsigned char replacement[] = {0xef, 0xbf, 0xbd};
    for (size_t i = 0; i < length; ++i) {
        unsigned char byte = bytes[i];
        if (decoder->length != 0) {
            if (utf8_continuation(decoder->pending[0], decoder->length, byte)) {
                decoder->pending[decoder->length++] = byte;
                if (decoder->length == utf8_lead_width(decoder->pending[0])) {
                    if (fwrite(decoder->pending, 1, decoder->length, out) != decoder->length) {
                        return 0;
                    }
                    decoder->length = 0;
                }
                continue;
            }
            decoder->length = 0;
            if (fwrite(replacement, 1, sizeof(replacement), out) != sizeof(replacement)) {
                return 0;
            }
        }
        size_t width = utf8_lead_width(byte);
        if (width == 0) {
            if (fwrite(replacement, 1, sizeof(replacement), out) != sizeof(replacement)) {
                return 0;
            }
        } else if (width == 1) {
            if (fputc(byte, out) == EOF) {
                return 0;
            }
        } else {
            decoder->pending[0] = byte;
            decoder->length = 1;
        }
    }
    return 1;
}

static int decode_token(Decoder *decoder, const Tokenizer *tokenizer, uint32_t previous,
                        uint32_t token, FILE *out)
{
    const TokenPiece *piece = &tokenizer->pieces[token];
    const unsigned char *bytes = piece->bytes;
    size_t length = piece->length;
    if (previous == BOS && length != 0 && bytes[0] == ' ') {
        ++bytes;
        --length;
    }
    unsigned char fallback;
    if (length == 6 && memcmp(bytes, "<0x", 3) == 0 && bytes[5] == '>') {
        int high = token_hex_digit(bytes[3]);
        int low = token_hex_digit(bytes[4]);
        if (high >= 0 && low >= 0) {
            fallback = (unsigned char)(16 * high + low);
            bytes = &fallback;
            length = 1;
        }
    }
    if (length == 1 && (bytes[0] < 32 || bytes[0] == 127) && (bytes[0] < 9 || bytes[0] > 13)) {
        return 1;
    }
    return write_decoded_utf8(decoder, bytes, length, out);
}

typedef struct {
    double mass;
    uint32_t id;
} SampleCandidate;

typedef struct {
    SampleCandidate *candidates;
    uint64_t random_state;
} Sampler;

static int init_sampler(Sampler *sampler, size_t vocab, uint64_t seed)
{
    if (vocab > SIZE_MAX / sizeof(*sampler->candidates)) {
        return 0;
    }
    sampler->candidates = malloc(vocab * sizeof(*sampler->candidates));
    sampler->random_state = seed;
    return sampler->candidates != NULL;
}

static void free_sampler(Sampler *sampler)
{
    free(sampler->candidates);
}

static double sampler_coin(Sampler *sampler)
{
    uint64_t bits = (sampler->random_state += UINT64_C(0x9e3779b97f4a7c15));
    bits = (bits ^ (bits >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    bits = (bits ^ (bits >> 27)) * UINT64_C(0x94d049bb133111eb);
    bits ^= bits >> 31;
    return (double)(bits >> 11) / (double)(UINT64_C(1) << 53);
}

static int compare_sample_candidates(const void *left, const void *right)
{
    const SampleCandidate *a = left;
    const SampleCandidate *b = right;
    if (a->mass != b->mass) {
        return a->mass > b->mass ? -1 : 1;
    }
    return (a->id > b->id) - (a->id < b->id);
}

static uint32_t sample_token(Sampler *sampler, const float *logits, size_t vocab,
                             double temperature, double topp)
{
    size_t best = 0;
    for (size_t i = 0; i < vocab; ++i) {
        if (!isfinite(logits[i])) {
            return UINT32_MAX;
        }
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    if (temperature <= 0.0) {
        return (uint32_t)best;
    }

    SampleCandidate *candidates = sampler->candidates;
    double max_delta = DBL_MAX * (temperature < 1.0 ? temperature : 1.0);
    double total = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        double delta = (double)logits[best] - (double)logits[i];
        double mass = delta >= max_delta ? 0.0 : exp(-delta / temperature);
        candidates[i] = (SampleCandidate){mass, (uint32_t)i};
        total += mass;
    }

    double coin = sampler_coin(sampler);
    size_t count = vocab;
    if (topp > 0.0 && topp < 1.0 && vocab > 1) {
        double cutoff = ((1.0 - topp) / (double)(vocab - 1)) * total;
        count = 0;
        for (size_t i = 0; i < vocab; ++i) {
            if (candidates[i].mass >= cutoff) {
                candidates[count++] = candidates[i];
            }
        }
        if (count == 0) {
            return (uint32_t)best;
        }
        qsort(candidates, count, sizeof(*candidates), compare_sample_candidates);

        double limit = topp * total;
        total = 0.0;
        size_t retained = 0;
        while (retained < count && total <= limit) {
            total += candidates[retained++].mass;
        }
        count = retained;
    }

    double draw = coin * total;
    double cumulative = 0.0;
    for (size_t i = 0; i + 1 < count; ++i) {
        cumulative += candidates[i].mass;
        if (cumulative > draw) {
            return candidates[i].id;
        }
    }
    return candidates[count - 1].id;
}

typedef struct {
    const char *model, *vocab, *prompt;
    uint64_t steps, seed;
    double temperature, topp;
    int probe, encode, ids, int8;
} Options;

typedef enum {
    OPT_UNKNOWN, OPT_HELP, OPT_PROBE, OPT_ENCODE, OPT_IDS, OPT_INT8,
    OPT_MODEL, OPT_VOCAB, OPT_PROMPT, OPT_STEPS, OPT_TEMPERATURE, OPT_TOPP, OPT_SEED
} Option;

static void usage(FILE *out, const char *name)
{
    fprintf(out, "usage: %s [-m MODEL] [-z VOCAB] [-p PROMPT] [-n STEPS]\n"
                 "       [-t TEMPERATURE] [--topp P] [-s SEED] [--probe] [--encode | --ids] [--int8]\n"
                 "       %s CHECKPOINT\n"
                 "       %s [--int8] CHECKPOINT replay OUT ID [ID ...]\n"
                 "  -m, --model             model checkpoint (default stories15M.bin)\n"
                 "  -z, --vocab, --tokenizer tokenizer (default tokenizer.bin)\n"
                 "  -p, --prompt            UTF-8 input text (default empty)\n"
                 "  -n, --steps             total steps including prompt (default 256, 0 for full context)\n"
                 "  -t, --temperature       sampling temperature (default 1.0, <=0 for greedy)\n"
                 "  --topp                  top-p in [0, 1] (default 0.9, 0 or 1 for full sampling)\n"
                 "  -s, --seed              nonnegative seed (default 42)\n"
                 "  --probe                 print top five logits after the prompt to stderr\n"
                 "  --encode                print prompt token IDs instead of generating\n"
                 "  --ids                   print generated token IDs instead of text\n"
                 "  --int8                  use grouped signed int8 projections (default FP32)\n",
            name, name, name);
}

static Option find_option(const char *arg, const char **value)
{
    static const struct {
        const char *name;
        Option option;
    } flags[] = {
        {"-h", OPT_HELP}, {"--help", OPT_HELP}, {"--probe", OPT_PROBE},
        {"--encode", OPT_ENCODE}, {"--ids", OPT_IDS}, {"--int8", OPT_INT8},
        {"-m", OPT_MODEL}, {"--model", OPT_MODEL},
        {"-z", OPT_VOCAB}, {"--vocab", OPT_VOCAB}, {"--tokenizer", OPT_VOCAB},
        {"-p", OPT_PROMPT}, {"--prompt", OPT_PROMPT},
        {"-n", OPT_STEPS}, {"--steps", OPT_STEPS},
        {"-t", OPT_TEMPERATURE}, {"--temperature", OPT_TEMPERATURE},
        {"--topp", OPT_TOPP}, {"-s", OPT_SEED}, {"--seed", OPT_SEED},
    };
    size_t length = strlen(arg);
    *value = NULL;
    if (length > 2 && arg[0] == '-' && arg[1] != '-') {
        length = 2;
        *value = arg + (arg[2] == '=' ? 3 : 2);
    } else {
        const char *equals = strchr(arg, '=');
        if (equals != NULL) {
            length = (size_t)(equals - arg);
            *value = equals + 1;
        }
    }
    for (size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); ++i) {
        if (strlen(flags[i].name) == length && memcmp(arg, flags[i].name, length) == 0) {
            return flags[i].option;
        }
    }
    return OPT_UNKNOWN;
}

static int parse_unsigned(const char *value, uint64_t *out)
{
    if (*value == '+') {
        ++value;
    }
    if (*value < '0' || *value > '9') {
        return 0;
    }
    char *end;
    errno = 0;
    uintmax_t parsed = strtoumax(value, &end, 10);
    if (*end != '\0' || errno == ERANGE || parsed > UINT64_MAX) {
        return 0;
    }
    *out = (uint64_t)parsed;
    return 1;
}

static int parse_finite(const char *value, double *out)
{
    char *end;
    double parsed = strtod(value, &end);
    if (end == value || *end != '\0' || !isfinite(parsed)) {
        return 0;
    }
    *out = parsed;
    return 1;
}

static int set_option(Options *options, Option option, const char *value)
{
    switch (option) {
    case OPT_MODEL: options->model = value; return 1;
    case OPT_VOCAB: options->vocab = value; return 1;
    case OPT_PROMPT: options->prompt = value; return 1;
    case OPT_STEPS: return parse_unsigned(value, &options->steps);
    case OPT_SEED: return parse_unsigned(value, &options->seed);
    case OPT_TEMPERATURE: return parse_finite(value, &options->temperature);
    case OPT_TOPP:
        return parse_finite(value, &options->topp) && options->topp >= 0.0 && options->topp <= 1.0;
    default: return 0;
    }
}

static int parse_options(int argc, char **argv, Options *options, int *help)
{
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        const char *value;
        Option option = find_option(arg, &value);
        if (option == OPT_UNKNOWN) {
            fprintf(stderr, "unknown option: %s\n", arg);
            return 0;
        }
        if (option >= OPT_MODEL) {
            if (value == NULL && i + 1 < argc) {
                const char *next = argv[i + 1];
                double negative_number;
                if (next[0] != '-' || next[1] == '\0' || parse_finite(next, &negative_number)) {
                    value = argv[++i];
                }
            }
            if (value == NULL || !set_option(options, option, value)) {
                fprintf(stderr, "missing or invalid value for %s\n", arg);
                return 0;
            }
        } else if (value != NULL) {
            fprintf(stderr, "unexpected value for %s\n", arg);
            return 0;
        } else if (option == OPT_HELP) {
            *help = 1;
            return 1;
        } else if (option == OPT_PROBE) {
            options->probe = 1;
        } else if (option == OPT_ENCODE) {
            options->encode = 1;
        } else if (option == OPT_IDS) {
            options->ids = 1;
        } else {
            options->int8 = 1;
        }
    }
    if (options->encode && options->ids) {
        fprintf(stderr, "--encode and --ids are mutually exclusive\n");
        return 0;
    }
    return 1;
}

static void print_probe(const Tokenizer *tokenizer, const float *logits, size_t vocab,
                        size_t position, uint32_t token)
{
    uint32_t top[5];
    size_t count = 0;
    for (size_t id = 0; id < vocab; ++id) {
        size_t rank = count;
        while (rank > 0 && logits[id] > logits[top[rank - 1]]) {
            --rank;
        }
        if (rank < 5) {
            if (count < 5) {
                ++count;
            }
            for (size_t move = count - 1; move > rank; --move) {
                top[move] = top[move - 1];
            }
            top[rank] = (uint32_t)id;
        }
    }
    fprintf(stderr, "top-5 logits after prompt (pos=%" PRIuMAX ", input=%" PRIu32 "):\n",
            (uintmax_t)position, token);
    for (size_t rank = 0; rank < count; ++rank) {
        uint32_t id = top[rank];
        fprintf(stderr, "  id=%" PRIu32 " '", id);
        for (size_t i = 0; i < tokenizer->pieces[id].length; ++i) {
            unsigned char byte = tokenizer->pieces[id].bytes[i];
            if (byte >= 32 && byte <= 126 && byte != '\'' && byte != '\\') {
                fputc(byte, stderr);
            } else {
                fprintf(stderr, "\\x%02x", (unsigned)byte);
            }
        }
        fprintf(stderr, "' logit=%.7f\n", logits[id]);
    }
}

static const char *generate(const Checkpoint *checkpoint, const Tokenizer *tokenizer,
                            const uint32_t *tokens, size_t count, const Options *options)
{
    RunState state = {0};
    if (!allocate_run_state(&state, checkpoint)) {
        return "could not allocate forward state";
    }
    Sampler sampler = {0};
    size_t vocab = (size_t)checkpoint->config.vocab_size;
    if (options->temperature > 0.0 && !init_sampler(&sampler, vocab, options->seed)) {
        free_run_state(&state);
        return "could not allocate sampler";
    }

    size_t steps = (size_t)checkpoint->config.seq_len;
    if (options->steps > 0 && options->steps < steps) {
        steps = (size_t)options->steps;
    }
    Decoder decoder = {0};
    uint32_t token = tokens[0];
    int printed_id = 0;
    const char *error = NULL;
    while (state.position < steps) {
        size_t pos = state.position;
        const float *logits = forward(checkpoint, &state, token);
        if (logits == NULL) {
            error = "could not run forward";
            break;
        }
        if (options->probe && pos == count - 1) {
            print_probe(tokenizer, logits, vocab, pos, token);
        }
        int forced = pos < count - 1;
        uint32_t next = forced ? tokens[pos + 1] :
            sample_token(&sampler, logits, vocab, options->temperature, options->topp);
        if (next == UINT32_MAX) {
            error = "cannot sample non-finite logits";
            break;
        }
        if (options->ids && !forced) {
            if (printf("%s%" PRIu32, printed_id ? " " : "", next) < 0) {
                error = "could not write generated IDs";
                break;
            }
            printed_id = 1;
        } else if (!options->ids && next != BOS) {
            if (!decode_token(&decoder, tokenizer, token, next, stdout) || fflush(stdout) == EOF) {
                error = "could not write generated text";
                break;
            }
        }
        if (next == BOS) {
            break;
        }
        token = next;
    }
    if (error == NULL && (putchar('\n') == EOF || fflush(stdout) == EOF)) {
        error = "could not finish generated output";
    }
    if (error == NULL) {
        fprintf(stderr, "[%" PRIuMAX " forward steps]\n", (uintmax_t)state.position);
    }
    free_sampler(&sampler);
    free_run_state(&state);
    return error;
}

static const char *print_prompt_ids(const uint32_t *tokens, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        if (printf("%s%" PRIu32, i ? " " : "", tokens[i]) < 0) {
            return "could not write prompt IDs";
        }
    }
    return putchar('\n') == EOF || fflush(stdout) == EOF ? "could not finish prompt IDs" : NULL;
}

static int run_generation(const Checkpoint *checkpoint, const Options *options)
{
    FILE *file = open_input(options->vocab);
    if (file == NULL) {
        perror(options->vocab);
        return EXIT_FAILURE;
    }
    Tokenizer tokenizer = {0};
    const char *error = read_tokenizer(file, checkpoint->config.vocab_size, &tokenizer);
    fclose(file);
    if (error != NULL) {
        fprintf(stderr, "%s: %s\n", options->vocab, error);
        free_tokenizer(&tokenizer);
        return EXIT_FAILURE;
    }
    uint32_t *tokens = NULL;
    size_t count = 0;
    error = encode_prompt(&tokenizer, options->prompt, &tokens, &count);
    if (error == NULL) {
        error = options->encode ? print_prompt_ids(tokens, count) :
            generate(checkpoint, &tokenizer, tokens, count, options);
    }
    if (error != NULL) {
        fprintf(stderr, "%s\n", error);
    }
    free(tokens);
    free_tokenizer(&tokenizer);
    return error == NULL ? EXIT_SUCCESS : EXIT_FAILURE;
}

static int command_main(int argc, char **argv)
{
    int model_arg = argc >= 2 && strcmp(argv[1], "--int8") == 0 ? 2 : 1;
    int positional = argc > model_arg && argv[model_arg][0] != '-';
    int inspect = positional && model_arg == 1 && argc == 2;
    int replay_ids = positional && argc >= model_arg + 4 &&
                     strcmp(argv[model_arg + 1], "replay") == 0;
    Options options = {.model = "stories15M.bin", .vocab = "tokenizer.bin", .prompt = "",
                       .steps = 256, .seed = 42, .temperature = 1.0, .topp = 0.9};
    if (inspect || replay_ids) {
        options.model = argv[model_arg];
        options.int8 = model_arg == 2;
    } else {
        int help = 0;
        if (!parse_options(argc, argv, &options, &help)) {
            usage(stderr, argv[0]);
            return EXIT_FAILURE;
        }
        if (help) {
            usage(stdout, argv[0]);
            return EXIT_SUCCESS;
        }
    }
    FILE *file = open_input(options.model);
    if (file == NULL) {
        perror(options.model);
        return EXIT_FAILURE;
    }

    Checkpoint checkpoint = {0};
    const char *error = read_checkpoint(file, &checkpoint);
    fclose(file);
    if (error == NULL && options.int8 && !options.encode) {
        error = pack_checkpoint(&checkpoint);
    }
    int result = EXIT_SUCCESS;
    if (error != NULL) {
        fprintf(stderr, "%s: %s\n", options.model, error);
        result = EXIT_FAILURE;
    } else if (inspect) {
        print_checkpoint(&checkpoint);
    } else if (replay_ids) {
        int ids_arg = model_arg + 3;
        result = replay(&checkpoint, argv[model_arg + 2], (size_t)(argc - ids_arg), argv + ids_arg);
    } else {
        result = run_generation(&checkpoint, &options);
    }
    free(checkpoint.int8_weights);
    free(checkpoint.payload);
    return result;
}

#ifdef _WIN32
static char *utf8_argument(const wchar_t *arg)
{
    int count = WideCharToMultiByte(CP_UTF8, 0, arg, -1, NULL, 0, NULL, NULL);
    if (count == 0) {
        return NULL;
    }
    char *utf8 = malloc((size_t)count);
    if (utf8 != NULL && WideCharToMultiByte(CP_UTF8, 0, arg, -1, utf8, count, NULL, NULL) == 0) {
        free(utf8);
        return NULL;
    }
    return utf8;
}

int main(void)
{
    int argc;
    wchar_t **wide = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (wide == NULL) {
        fputs("could not read command line\n", stderr);
        return EXIT_FAILURE;
    }
    char **argv = calloc((size_t)argc, sizeof(*argv));
    int count = 0;
    if (argv != NULL) {
        while (count < argc && (argv[count] = utf8_argument(wide[count])) != NULL) {
            ++count;
        }
    }
    LocalFree(wide);

    int result = EXIT_FAILURE;
    if (argc > 0 && count == argc) {
        DWORD mode;
        UINT code_page = GetConsoleOutputCP();
        int restore = code_page != 0 && code_page != CP_UTF8 &&
            GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &mode) && SetConsoleOutputCP(CP_UTF8);
        result = command_main(argc, argv);
        if (restore) {
            fflush(stdout);
            SetConsoleOutputCP(code_page);
        }
    } else {
        fputs("could not encode command line as UTF-8\n", stderr);
    }
    for (int i = 0; i < count; ++i) {
        free(argv[i]);
    }
    free(argv);
    return result;
}
#else
int main(int argc, char **argv)
{
    return command_main(argc, argv);
}
#endif
