/* Build with -I pointing to the pinned llama2.c checkout. */
#define TESTING
#include <run.c>

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

/* Hex passes UTF-8 bytes unchanged through both Windows and POSIX argv. */
static int *prompt_ids(Tokenizer *tokenizer, const char *hex, int *count) {
    size_t size = strlen(hex);
    if (size % 2 != 0) exit(EXIT_FAILURE);
    char *text = malloc(size / 2 + 1);
    int *ids = malloc((size / 2 + 3) * sizeof(*ids));
    if (!text || !ids) exit(EXIT_FAILURE);
    for (size_t i = 0; i < size; i += 2) {
        int high = hex_digit(hex[i]);
        int low = hex_digit(hex[i + 1]);
        if (high < 0 || low < 0 || (high == 0 && low == 0)) exit(EXIT_FAILURE);
        text[i / 2] = (char)(16 * high + low);
    }
    text[size / 2] = '\0';
    encode(tokenizer, text, 1, 0, ids, count);
    free(text);
    return ids;
}

static void replay(Transformer *model, const char *path, int count, char **args, int trace) {
    if (count < 1 || count > model->config.seq_len) exit(EXIT_FAILURE);
    FILE *out = fopen(path, "wb");
    if (!out) { perror(path); exit(EXIT_FAILURE); }
    Config *config = &model->config;
    int vocab_size = config->vocab_size;
    int kv_dim = config->dim / config->n_heads * config->n_kv_heads;
    if (trace) puts("position\tinput_id\targmax_id\tlayer0_key0\tlayer0_value0");
    for (int pos = 0; pos < count; pos++) {
        char *end;
        long id = strtol(args[pos], &end, 10);
        if (end == args[pos] || *end || id < 0 || id >= vocab_size) exit(EXIT_FAILURE);
        float *logits = forward(model, (int)id, pos);
        if (fwrite(logits, sizeof(*logits), vocab_size, out) != (size_t)vocab_size)
            exit(EXIT_FAILURE);
        if (trace) {
            size_t offset = (size_t)pos * kv_dim;  /* layer 0, coordinate 0 */
            printf("%d\t%ld\t%d\t%.9g\t%.9g\n", pos, id, sample_argmax(logits, vocab_size),
                   model->state.key_cache[offset], model->state.value_cache[offset]);
        }
    }
    if (fclose(out)) exit(EXIT_FAILURE);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: fp32_probe MODEL TOKENIZER encode HEX\n"
                        "       fp32_probe MODEL TOKENIZER greedy HEX STEPS\n"
                        "       fp32_probe MODEL TOKENIZER replay OUT ID [ID ...]\n"
                        "       fp32_probe MODEL TOKENIZER trace OUT ID [ID ...]\n");
        return EXIT_FAILURE;
    }
    Transformer model;
    build_transformer(&model, argv[1]);
    int trace = strcmp(argv[3], "trace") == 0;
    if (trace || strcmp(argv[3], "replay") == 0) {
        replay(&model, argv[4], argc - 5, argv + 5, trace);
    } else {
        Tokenizer tokenizer;
        build_tokenizer(&tokenizer, argv[2], model.config.vocab_size);
        int count;
        int *ids = prompt_ids(&tokenizer, argv[4], &count);
        if (strcmp(argv[3], "encode") == 0 && argc == 5) {
            for (int i = 0; i < count; i++) printf("%s%d", i ? " " : "", ids[i]);
        } else if (strcmp(argv[3], "greedy") == 0 && argc == 6) {
            int steps = atoi(argv[5]);
            if (steps <= 0 || steps > model.config.seq_len) steps = model.config.seq_len;
            int id = ids[0];
            for (int pos = 0; pos < steps; pos++) {
                float *logits = forward(&model, id, pos);
                if (pos < count - 1) {
                    id = ids[pos + 1];
                } else {
                    id = sample_argmax(logits, model.config.vocab_size);
                    printf("%s%d", pos == count - 1 ? "" : " ", id);
                }
                if (id == 1) break;
            }
        } else {
            return EXIT_FAILURE;
        }
        printf("\n");
        free(ids);
        free_tokenizer(&tokenizer);
    }
    free_transformer(&model);
    return EXIT_SUCCESS;
}
