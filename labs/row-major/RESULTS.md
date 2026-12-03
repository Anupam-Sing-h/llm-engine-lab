# Unit 0.2 run record

Ran [the lab commands](../../phase-0-foundations/03-math-toolkit.md#row-major-indexing) on 3 December 2026 in Ubuntu under WSL2 with Python 3.14.4 and GCC 15.2.0. Both programs printed the same two lines.

```text
shape=(2, 3) strides_bytes=(12, 4) matrix_bytes=24
matrix[1, 2]=13 flat[5]=13 byte_offset=20
```

Skipping one row and two columns gives `1 * 3 + 2 = 5` elements, or `5 * 4 = 20` bytes. The value at that position is `13`.

I set `feature` to `0` in temporary copies and ran both programs again. Each printed `matrix[1, 0]=7 flat[3]=7 byte_offset=12`, matching `1 * 3 + 0 = 3` elements into the same buffer.
