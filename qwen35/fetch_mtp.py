#!/usr/bin/env python3
"""Extract just the NextN block from pinned Unsloth Q4_K_M files via HTTP ranges."""
import argparse
import concurrent.futures
import hashlib
import struct
import subprocess
import sys

# Revision, start of blk.32 directory, aligned GGUF data start, first/last
# tensor offsets (exclusive end), and digest of the resulting small GGUF.
sources = {
    4: ("86835bf9949e4d14d6860f7910b1340ad4f271a9", 10968466, 10969408,
        2742810624, 2824005632, "137b0de0d58d01b2768dff24db46aae32576f717f4ad23696d97badce8cc91aa"),
    9: ("9716a636ee4bddc3fed678220b7a33dd2a4160ae", 10968519, 10969440,
        5690099712, 5857857536, "8e0abb16cf4d470443ec9814b2ec94f87337255826867b1a16246d66188f5e24"),
}


def extract(size):
    rev, directory, data, first, end, digest = sources[size]
    url = (f"https://huggingface.co/unsloth/Qwen3.5-{size}B-MTP-GGUF/"
           f"resolve/{rev}/Qwen3.5-{size}B-Q4_K_M.gguf")

    def get(start, stop):
        part = subprocess.check_output([
            "curl", "-fsSL", "--retry", "4", "--max-time", "180",
            "--max-filesize", str(stop - start), "-r", f"{start}-{stop-1}", url])
        if len(part) != stop - start:
            raise ValueError("short read")
        return part

    # Both files end their directory with the same 15 NextN tensor records.
    table = bytearray(get(directory, directory + 912))
    pos = 0
    for _ in range(15):
        length, = struct.unpack_from("<Q", table, pos)
        pos += 8
        if not table[pos:pos + length].startswith(b"blk.32."):
            raise ValueError("unexpected NextN tensor")
        pos += length
        ndim, = struct.unpack_from("<I", table, pos)
        pos += 8 + ndim * 8
        offset, = struct.unpack_from("<Q", table, pos)
        if not first <= offset < end:
            raise ValueError("tensor outside NextN range")
        struct.pack_into("<Q", table, pos, offset - first)
        pos += 8
    if pos != len(table):
        raise ValueError("unexpected directory size")
    header = struct.pack("<4sIQQ", b"GGUF", 3, 15, 0) + table
    header += bytes(-len(header) % 32)
    step = 8 << 20
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        chunks = pool.map(lambda i: get(data + i, data + min(i + step, end)),
                          range(first, end, step))
        result = header + b"".join(chunks)
    actual = hashlib.sha256(result).hexdigest()
    print(actual, file=sys.stderr)
    if actual != digest:
        raise ValueError("incorrect NextN checksum")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=sources)
    parser.add_argument("output", help="new GGUF path, or - for stdout")
    args = parser.parse_args()
    payload = extract(args.size)
    if args.output == "-":
        sys.stdout.buffer.write(payload)
    else:
        with open(args.output, "xb") as out:
            out.write(payload)
