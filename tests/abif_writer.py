"""Minimal ABIF writer used only to build synthetic .fsa files for the tests."""
import struct
import numpy as np


def write_fsa(path, sample, traces, dye_names, size_std="GS600_LIZ_(60-460)", ndye=5):
    entries = []  # (name, num, etype, esize, count, data)
    def add(name, num, etype, esize, count, data):
        entries.append((name.encode(), num, etype, esize, count, data))
    def pstr(s):
        b = s.encode(); return bytes([len(b)]) + b
    add("SpNm", 1, 18, 1, len(sample) + 1, pstr(sample))
    add("StdF", 1, 18, 1, len(size_std) + 1, pstr(size_std))
    add("TUBE", 1, 18, 1, 4, pstr("A01"))
    add("Dye#", 1, 4, 2, 1, struct.pack(">h", ndye))
    ids = [9, 10, 11, 12, 205, 206]
    for d, y in traces.items():
        arr = np.asarray(y, dtype=">i2").tobytes()
        add("DATA", ids[d - 1], 4, 2, len(y), arr)
        add("DyeN", d, 18, 1, len(dye_names[d]) + 1, pstr(dye_names[d]))
    header_len = 128
    blob = b""
    dir_entries = b""
    offset = header_len
    for name, num, et, es, cnt, data in entries:
        if len(data) <= 4:
            off_field = data.ljust(4, b"\x00")
        else:
            off_field = struct.pack(">I", offset + len(blob))
            blob += data
        dir_entries += struct.pack(">4sIHHII", name, num, et, es, cnt, len(data)) + off_field + b"\x00\x00\x00\x00"
    dir_off = header_len + len(blob)
    header = b"ABIF" + struct.pack(">H", 101) + struct.pack(">4sIHHIII", b"tdir", 1, 1023, 28, len(entries), len(dir_entries), dir_off)
    header = header.ljust(header_len, b"\x00")
    with open(path, "wb") as fh:
        fh.write(header + blob + dir_entries)
