#define main nano_cli_main
#include "../nano.c"
#undef main

#undef NDEBUG
#include <assert.h>

int main(void)
{
    const float input_values[2][32] = {{63.5f, -32.0f, 0.25f}, {0.0f, 127.0f, -64.0f}};
    const float weight_values[4][32] = {
        {-31.75f, -16.0f, 0.125f}, {31.75f, 16.0f, -8.0f},
        {0.0f, 0.0f, 0.0f}, {63.5f, -32.0f, 16.0f},
    };
    Int8Group input[2], weights[4];
    assert(quantize_group(&input[0], input_values[0], 32));
    assert(quantize_group(&input[1], input_values[1], 3));
    for (size_t i = 0; i < 4; ++i) {
        assert(quantize_group(&weights[i], weight_values[i], i % 2 == 0 ? 32 : 3));
    }

    assert(input[0].scale == 0.5f && input[1].scale == 1.0f);
    assert(input[0].values[0] == 127 && input[0].values[1] == -64 && input[0].values[2] == 1);
    assert(weights[0].scale == 0.25f && weights[0].values[2] == 1);
    assert(weights[1].scale == 0.25f && weights[2].scale == 0.0f && weights[3].scale == 0.5f);
    for (size_t col = 3; col < 32; ++col) {
        assert(input[1].values[col] == 0 && weights[3].values[col] == 0);
    }

    float out[2];
    matvec_int8(out, weights, input, 2, 2);
    const float reference[2] = {
        (127 * -127 + -64 * -64 + 1) * 0.125f + (127 * 64 + -64 * -32) * 0.25f,
        (127 * -64 + -64 * 32) * 0.5f,
    };
    assert(out[0] == reference[0] && out[1] == reference[1]);
    printf("Known grouped int8 matvec matches reference: %.1f %.1f\n", out[0], out[1]);

    const float tiny[2] = {FLT_TRUE_MIN, -FLT_TRUE_MIN};
    assert(quantize_group(&input[0], tiny, 2));
    assert(input[0].scale == FLT_TRUE_MIN && input[0].values[0] == 1 && input[0].values[1] == -1);
    const float invalid[] = {NAN};
    assert(!quantize_group(&input[0], invalid, 1));

    const Int8Group tiny_weight = {.scale = FLT_TRUE_MIN, .values = {32}};
    const Int8Group small_input = {.scale = 1.0f / 32.0f, .values = {32}};
    matvec_int8(out, &tiny_weight, &small_input, 1, 1);
    assert(out[0] == 32 * FLT_TRUE_MIN);
    const Int8Group large_weight = {.scale = 1.0e30f, .values = {127}};
    const Int8Group orthogonal_input = {.scale = 1.0e30f, .values = {0, 127}};
    matvec_int8(out, &large_weight, &orthogonal_input, 1, 1);
    assert(out[0] == 0.0f);
    puts("PASS");
    return 0;
}
