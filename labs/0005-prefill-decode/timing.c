/* Build with -I pointing to the pinned llama2.c checkout. */
#define _POSIX_C_SOURCE 200809L
#define TESTING
#include <run.c>

enum { TOKENIZE, PREFILL, TTFT, DECODE, PREFILL_RATE, DECODE_RATE, METRIC_COUNT };

static const char *const metric_names[METRIC_COUNT] = {
    "tokenize_ms", "prefill_ms", "ttft_ms", "decode_ms", "prefill_tok_s", "decode_tok_s"
};

typedef struct {
    int prompt_ids;
    int generated_ids;
    int first_id;
    double first_flush_ms;
    double metrics[METRIC_COUNT];
} RequestTiming;

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static double now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER frequency;
    LARGE_INTEGER timestamp;
    if (frequency.QuadPart == 0 && !QueryPerformanceFrequency(&frequency))
        fail("QueryPerformanceFrequency failed");
    if (!QueryPerformanceCounter(&timestamp)) fail("QueryPerformanceCounter failed");
    return 1000.0 * (double)timestamp.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec timestamp;
    if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0) fail("clock_gettime failed");
    return 1000.0 * timestamp.tv_sec + timestamp.tv_nsec / 1e6;
#endif
}

/* Match the upstream printer's nonempty, printable-piece check. */
static int visible_piece(const char *piece) {
    return piece && piece[0] && (piece[1] || isprint((unsigned char)piece[0]) ||
                                           isspace((unsigned char)piece[0]));
}

static RequestTiming time_request(Transformer *model, Tokenizer *tokenizer,
                                  Sampler *sampler, char *prompt, int target) {
    double request_start = now_ms();
    RequestTiming timing = {0};
    int *prompt_tokens = malloc((strlen(prompt) + 3) * sizeof(*prompt_tokens));
    if (!prompt_tokens) fail("Could not allocate prompt token IDs");
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &timing.prompt_ids);
    double encode_end = now_ms();
    int count = timing.prompt_ids;
    if (count < 1 || count > model->config.seq_len - target + 1) {
        fprintf(stderr, "Prompt IDs (%d) + generated IDs (%d) - 1 exceed context (%d)\n",
                count, target, model->config.seq_len);
        exit(EXIT_FAILURE);
    }

    /* Every request begins at position zero. forward overwrites the visible KV prefix. */
    float *logits = NULL;
    double prefill_start = now_ms();
    for (int pos = 0; pos < count; pos++) {
        if (pos > 0 && prompt_tokens[pos] == 1) fail("Prompt contains a BOS stop ID");
        logits = forward(model, prompt_tokens[pos], pos);
    }
    double last_prompt_logits = now_ms();
    int token = prompt_tokens[count - 1];
    double last_flush = 0.0;

    for (int out = 0; out < target; out++) {
        int pos = count - 1 + out;
        /* The last prompt forward already produced the first token's logits. */
        if (out > 0) logits = forward(model, token, pos);
        int next = sample(sampler, logits);
        char *piece = next == 1 ? NULL : decode(tokenizer, token, next);
        if (!visible_piece(piece)) {
            fprintf(stderr, "Stopped at position %d after %d of %d generated IDs (next ID %d). "
                            "Choose another prompt or reduce the output count for both runs.\n",
                    pos, timing.generated_ids, target, next);
            exit(EXIT_FAILURE);
        }
        safe_printf(piece);
        if (fflush(stdout) == EOF) fail("Could not flush generated text");
        last_flush = now_ms();
        if (out == 0) {
            timing.first_id = next;
            timing.first_flush_ms = last_flush;
        }
        timing.generated_ids++;
        token = next;
    }
    putchar('\n');
    free(prompt_tokens);

    timing.metrics[TOKENIZE] = encode_end - request_start;
    timing.metrics[PREFILL] = last_prompt_logits - prefill_start;
    timing.metrics[TTFT] = timing.first_flush_ms - request_start;
    timing.metrics[DECODE] = last_flush - timing.first_flush_ms;
    timing.metrics[PREFILL_RATE] = 1000.0 * count / timing.metrics[PREFILL];
    timing.metrics[DECODE_RATE] = 1000.0 * (timing.generated_ids - 1) / timing.metrics[DECODE];
    return timing;
}

static int number(const char *text, int minimum, int maximum) {
    char *end;
    long value = strtol(text, &end, 10);
    if (end == text || *end || value < minimum || value > maximum) fail("Invalid run count or output length");
    return (int)value;
}

static void print_row(const char *stage, int run, const RequestTiming *timing) {
    fprintf(stderr, "%s\t%d\t%d\t%d\t%d", stage, run, timing->prompt_ids,
            timing->generated_ids, timing->first_id);
    for (int i = 0; i < METRIC_COUNT; i++) fprintf(stderr, "\t%.6f", timing->metrics[i]);
    fputc('\n', stderr);
}

static int compare_double(const void *a, const void *b) {
    double left = *(const double *)a;
    double right = *(const double *)b;
    return (left > right) - (left < right);
}

int main(int argc, char **argv) {
    if (argc != 6) fail("Usage: timing MODEL TOKENIZER GENERATED_IDS WARM_RUNS PROMPT");
    int generated = number(argv[3], 2, 10000);
    int runs = number(argv[4], 2, 1000);
    RequestTiming *warm = malloc((size_t)runs * sizeof(*warm));
    double *sorted = malloc((size_t)runs * sizeof(*sorted));
    if (!warm || !sorted) fail("Could not allocate timing samples");

    Transformer model;
    Tokenizer tokenizer;
    Sampler sampler;
    double startup = now_ms();
    build_transformer(&model, argv[1]);
    double mapped = now_ms();
    build_tokenizer(&tokenizer, argv[2], model.config.vocab_size);
    double tokenizer_ready = now_ms();
    build_sampler(&sampler, model.config.vocab_size, 0.0f, 0.9f, 1);
    double ready = now_ms();

    RequestTiming first = time_request(&model, &tokenizer, &sampler, argv[5], generated);
    fprintf(stderr, "# model_init_ms=%.6f tokenizer_init_ms=%.6f startup_ms=%.6f startup_to_first_flush_ms=%.6f context=%d\n",
            mapped - startup, tokenizer_ready - mapped, ready - startup,
            first.first_flush_ms - startup, model.config.seq_len);
    fputs("stage\trun\tprompt_ids\tgenerated_ids\tfirst_id", stderr);
    for (int i = 0; i < METRIC_COUNT; i++) fprintf(stderr, "\t%s", metric_names[i]);
    fputc('\n', stderr);
    print_row("first", 0, &first);
    for (int run = 0; run < runs; run++) {
        warm[run] = time_request(&model, &tokenizer, &sampler, argv[5], generated);
        print_row("warm", run + 1, &warm[run]);
    }

    fputs("metric\twarm_runs\tmedian\tmin\tmax\n", stderr);
    for (int metric = 0; metric < METRIC_COUNT; metric++) {
        for (int run = 0; run < runs; run++) sorted[run] = warm[run].metrics[metric];
        qsort(sorted, (size_t)runs, sizeof(*sorted), compare_double);
        double median = (sorted[(runs - 1) / 2] + sorted[runs / 2]) / 2.0;
        fprintf(stderr, "%s\t%d\t%.6f\t%.6f\t%.6f\n", metric_names[metric], runs,
                median, sorted[0], sorted[runs - 1]);
    }

    free(sorted);
    free(warm);
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&model);
    return EXIT_SUCCESS;
}
