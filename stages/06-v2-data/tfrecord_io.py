"""Read RLDS (TFDS) episodes from TFRecord files without TensorFlow: the record framing and the
tf.train.Example protobuf, decoded by hand. Only the standard library and numpy.

A TFDS RLDS file holds one tf.train.Example per episode, with the steps flattened into keys such as
"steps/observation/image_0" (one JPEG per step), "steps/action" (T * 7 floats) and
"episode_metadata/..." (one value per episode).

  records(path)            the raw bytes of every record in a .tfrecord file (crc not checked)
  records_at(path)         the same with each record's byte offset
  parse_example(data)      {key: list of bytes | list of float | list of int}
  episodes(path, keys)     parse_example of every record, keeping only `keys` (None: all)
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def records(path):
    """Every record's bytes in a TFRecord file: u64 length, u32 crc, data, u32 crc."""
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if not head:
                return
            if len(head) < 12:
                raise ValueError(f"{path}: truncated record header")
            (n,) = struct.unpack("<Q", head[:8])
            data = f.read(n)
            if len(data) < n or len(f.read(4)) < 4:
                raise ValueError(f"{path}: truncated record")
            yield data


def records_at(path):
    """(byte offset of the data, data) for every record, so one episode can be read back alone."""
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if not head:
                return
            if len(head) < 12:
                raise ValueError(f"{path}: truncated record header")
            (n,) = struct.unpack("<Q", head[:8])
            off = f.tell()
            data = f.read(n)
            if len(data) < n or len(f.read(4)) < 4:
                raise ValueError(f"{path}: truncated record")
            yield off, data


def _varint(b: bytes, i: int) -> tuple[int, int]:
    out = shift = 0
    while True:
        c = b[i]
        i += 1
        out |= (c & 0x7F) << shift
        if not c & 0x80:
            return out, i
        shift += 7


def _fields(b: bytes):
    """(field number, wire type, value) of a protobuf message: value is an int (varint), bytes
    (length-delimited) or the raw 4 / 8 bytes."""
    i, n = 0, len(b)
    while i < n:
        tag, i = _varint(b, i)
        num, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 2:
            ln, i = _varint(b, i)
            v = b[i:i + ln]
            i += ln
        elif wt == 5:
            v = b[i:i + 4]
            i += 4
        elif wt == 1:
            v = b[i:i + 8]
            i += 8
        else:
            raise ValueError(f"protobuf wire type {wt} not supported")
        yield num, wt, v


def _feature(b: bytes):
    """A tf.train.Feature: bytes_list (1), float_list (2) or int64_list (3)."""
    for num, _, v in _fields(b):
        if num == 1:
            return [x for k, _, x in _fields(v) if k == 1]
        if num == 2:
            out = []
            for k, wt, x in _fields(v):
                if k != 1:
                    continue
                if wt == 2:                                   # packed
                    out.extend(np.frombuffer(x, "<f4").tolist())
                else:
                    out.append(struct.unpack("<f", x)[0])
            return out
        if num == 3:
            out = []
            for k, wt, x in _fields(v):
                if k != 1:
                    continue
                if wt == 2:
                    j = 0
                    while j < len(x):
                        val, j = _varint(x, j)
                        out.append(val - (1 << 64) if val >= 1 << 63 else val)
                else:
                    out.append(x - (1 << 64) if x >= 1 << 63 else x)
            return out
    return []


def parse_example(data: bytes, keys=None) -> dict:
    """A tf.train.Example (features = 1: Features; Features.feature = 1: map<string, Feature>)."""
    out = {}
    for num, _, feats in _fields(data):
        if num != 1:
            continue
        for k, _, entry in _fields(feats):
            if k != 1:
                continue
            name, val = None, b""
            for m, _, x in _fields(entry):
                if m == 1:
                    name = x.decode()
                elif m == 2:
                    val = x
            if name is not None and (keys is None or name in keys):
                out[name] = _feature(val)
    return out


def episodes(path, keys=None):
    for rec in records(path):
        yield parse_example(rec, keys)


def write_example(feats: dict) -> bytes:
    """A tf.train.Example from {key: list of bytes | list of float | list of int} (tests)."""
    def varint(v):
        out = bytearray()
        v &= (1 << 64) - 1
        while True:
            c = v & 0x7F
            v >>= 7
            out.append(c | (0x80 if v else 0))
            if not v:
                return bytes(out)

    def ld(num, payload):
        return varint((num << 3) | 2) + varint(len(payload)) + payload

    entries = b""
    for k, vals in feats.items():
        if vals and isinstance(vals[0], (bytes, bytearray)):
            feat = ld(1, b"".join(ld(1, bytes(x)) for x in vals))
        elif vals and isinstance(vals[0], float):
            feat = ld(2, ld(1, np.asarray(vals, "<f4").tobytes()))
        else:
            feat = ld(3, ld(1, b"".join(varint(int(x)) for x in vals)))
        entries += ld(1, ld(1, k.encode()) + ld(2, feat))
    return ld(1, entries)


def write_records(path, datas):
    """A TFRecord file (crc fields left at zero; records() does not check them)."""
    with open(path, "wb") as f:
        for d in datas:
            f.write(struct.pack("<Q", len(d)) + b"\0" * 4 + d + b"\0" * 4)


if __name__ == "__main__":
    import json
    import sys
    for ep in episodes(Path(sys.argv[1])):
        print(json.dumps({k: (f"{len(v)} values" if len(v) > 4 else [x if not isinstance(x, bytes) else x[:60].decode(
            "utf-8", "replace") for x in v]) for k, v in ep.items()}, indent=1))
        break
