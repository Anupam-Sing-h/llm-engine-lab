#include <stddef.h>
#include <stdio.h>

int main(void) {
    enum { ROWS = 2, COLS = 3 };
    float weights[ROWS * COLS] = {2, 3, 5, 7, 11, 13};
    int token_id = 1;
    int feature = 2;

    const float *row = weights + token_id * COLS;
    const float *cell = row + feature;
    ptrdiff_t element_offset = cell - weights;
    size_t byte_offset = (size_t)element_offset * sizeof *cell;

    printf("shape=(%d, %d) strides_bytes=(%zu, %zu) matrix_bytes=%zu\n",
           ROWS, COLS, COLS * sizeof *cell, sizeof *cell, sizeof weights);
    printf("matrix[%d, %d]=%g flat[%td]=%g byte_offset=%zu\n",
           token_id, feature, *cell, element_offset, weights[element_offset], byte_offset);
    return 0;
}
