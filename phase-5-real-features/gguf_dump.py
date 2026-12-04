"""Inspect little-endian GGUF v3 metadata and tensor descriptors without loading weights."""
import argparse
import json
import math
import os
import struct

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}
# Elements and bytes per storage block for the formats this inspector sizes.
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
          7: (32, 24), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210)}


def inspect(path):
    size = os.path.getsize(path)
    with open(path, "rb") as stream:
        def read(n):
            if n > size - stream.tell():
                raise ValueError("truncated GGUF")
            data = stream.read(n)
            if len(data) != n:
                raise ValueError("short read")
            return data

        def number(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

        def string():
            return read(number("Q")).decode("utf-8")

        def value(kind):
            if kind in SCALARS:
                return number(SCALARS[kind])
            if kind == 8:
                return string()
            if kind == 9:
                item, count = number("I"), number("Q")
                if item == 9 or count > size - stream.tell():
                    raise ValueError("invalid metadata array")
                return [value(item) for _ in range(count)]
            raise ValueError(f"unknown metadata type {kind}")

        if read(4) != b"GGUF" or number("I") != 3:
            raise ValueError("expected little-endian GGUF v3")
        nt, nk = number("Q"), number("Q")
        metadata = {}
        for _ in range(nk):
            key = string()
            if key in metadata:
                raise ValueError(f"duplicate key {key}")
            metadata[key] = value(number("I"))
        alignment = metadata.get("general.alignment", 32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("invalid alignment")
        tensors = []
        names = set()
        for _ in range(nt):
            name, rank = string(), number("I")
            if not 1 <= rank <= 4:
                raise ValueError(f"invalid rank for {name}")
            dims = [number("Q") for _ in range(rank)]
            kind, offset = number("I"), number("Q")
            if name in names or 0 in dims:
                raise ValueError(f"invalid tensor descriptor for {name}")
            names.add(name)
            tensors.append(dict(name=name, shape=dims, type_id=kind,
                                type=TYPES.get(kind, str(kind)), offset=offset))
        start = (stream.tell() + alignment - 1) // alignment * alignment
        previous_end = start
        for tensor in sorted(tensors, key=lambda item: item["offset"]):
            tensor["absolute_offset"] = start + tensor["offset"]
            if (tensor["offset"] % alignment or tensor["absolute_offset"] >= size
                    or tensor["absolute_offset"] < previous_end):
                raise ValueError(f"invalid tensor offset for {tensor['name']}")
            block = BLOCKS.get(tensor["type_id"])
            if block:
                count, nbytes = block
                if tensor["shape"][0] % count:
                    raise ValueError(f"incomplete block in {tensor['name']}")
                tensor["nbytes"] = math.prod(tensor["shape"]) // count * nbytes
                previous_end = tensor["absolute_offset"] + tensor["nbytes"]
                if previous_end > size:
                    raise ValueError(f"truncated tensor {tensor['name']}")
            else:
                previous_end = tensor["absolute_offset"] + 1
    return dict(version=3, file_bytes=size, alignment=alignment, data_offset=start,
                metadata=metadata, tensors=tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--full-arrays", action="store_true")
    args = parser.parse_args()
    result = inspect(args.file)
    if not args.full_arrays:
        for key, val in result["metadata"].items():
            if isinstance(val, list):
                result["metadata"][key] = dict(length=len(val), first=val[:3])
    print(json.dumps(result, indent=2, ensure_ascii=True))
