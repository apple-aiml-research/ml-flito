#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The file implements a minimal reader and writer for ply files whose elements only have scalar
# properties, e.g. 3d gaussians or point clouds (no faces).

import typing as T

import numpy as np

# ply scalar type (both spellings allowed by the format) -> numpy type code
PLY_TO_NUMPY = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}
NUMPY_TO_PLY = {
    "i1": "char",
    "u1": "uchar",
    "i2": "short",
    "u2": "ushort",
    "i4": "int",
    "u4": "uint",
    "f4": "float",
    "f8": "double",
}
BYTE_ORDERS = {"binary_little_endian": "<", "binary_big_endian": ">"}


def write_ply(filename: str, elements: T.Dict[str, np.ndarray]):
    """
    Write a binary little-endian ply file.

    Args:
        filename:
            output path
        elements:
            element name (e.g. "vertex") -> (n,) structured array, one scalar field per property,
            written in the given order
    """
    header = ["ply", "format binary_little_endian 1.0"]
    bodies = []
    for name, records in elements.items():
        assert records.ndim == 1 and records.dtype.names, f"{name}: expect a 1d structured array"
        fields = []
        for field in records.dtype.names:
            dt = records.dtype.fields[field][0]
            code = f"{dt.kind}{dt.itemsize}"
            assert dt.shape == () and code in NUMPY_TO_PLY, f"{name}.{field}: unsupported dtype {dt}"
            fields.append((field, "<" + code))
        header.append(f"element {name} {len(records)}")
        header.extend(f"property {NUMPY_TO_PLY[code[1:]]} {field}" for field, code in fields)
        bodies.append(np.ascontiguousarray(records.astype(np.dtype(fields), copy=False)))  # packed, little endian
    header.append("end_header")

    with open(filename, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        for body in bodies:
            f.write(body.tobytes())


def read_ply(filename: str) -> T.Dict[str, np.ndarray]:
    """
    Read a ply file (ascii or binary) whose elements only have scalar properties.

    Returns:
        element name -> (n,) structured array, one field per property, in file order
    """
    with open(filename, "rb") as f:
        assert f.readline().rstrip(b"\r\n") == b"ply", f"{filename} is not a ply file"
        fmt = None
        specs = []  # [(element name, count, [(property name, numpy type code)])]
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{filename}: missing end_header")
            words = line.decode("ascii").split()
            if not words or words[0] in ("comment", "obj_info"):
                continue
            if words[0] == "end_header":
                break
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                specs.append((words[1], int(words[2]), []))
            elif words[0] == "property":
                if words[1] == "list":
                    raise ValueError(f"{filename}: list property '{words[-1]}' is not supported")
                specs[-1][2].append((words[2], PLY_TO_NUMPY[words[1]]))
            else:
                raise ValueError(f"{filename}: unexpected header line {line!r}")

        if fmt in BYTE_ORDERS:
            out = {}
            for name, count, props in specs:
                dtype = np.dtype([(prop, BYTE_ORDERS[fmt] + code) for prop, code in props])
                records = np.fromfile(f, dtype=dtype, count=count)
                if len(records) != count:
                    raise ValueError(f"{filename}: expect {count} {name} records, got {len(records)}")
                out[name] = records.astype(dtype.newbyteorder("="), copy=False)  # native byte order
            return out

        if fmt != "ascii":
            raise ValueError(f"{filename}: unknown format {fmt}")
        values = f.read().split()  # one value per token, element after element
        out = {}
        offset = 0
        for name, count, props in specs:
            records = np.empty(count, dtype=np.dtype([(prop, code) for prop, code in props]))
            table = np.asarray(values[offset : offset + count * len(props)]).reshape(count, len(props))
            for i, (prop, code) in enumerate(props):
                records[prop] = table[:, i].astype(np.float64 if code[0] == "f" else np.int64)
            out[name] = records
            offset += count * len(props)
        return out
