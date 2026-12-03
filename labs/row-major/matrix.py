from array import array


rows, cols = 2, 3
weights = array("f", [2, 3, 5, 7, 11, 13])
matrix = memoryview(weights).cast("B").cast("f", shape=[rows, cols])

token_id, feature = 1, 2
row_stride, col_stride = matrix.strides
byte_offset = token_id * row_stride + feature * col_stride
element_offset = byte_offset // matrix.itemsize

print(f"shape={matrix.shape} strides_bytes={matrix.strides} matrix_bytes={matrix.nbytes}")
print(
    f"matrix[{token_id}, {feature}]={matrix[token_id, feature]:g} "
    f"flat[{element_offset}]={weights[element_offset]:g} byte_offset={byte_offset}"
)
