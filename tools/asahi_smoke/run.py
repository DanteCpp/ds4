#!/usr/bin/env python3
"""Bounded native Asahi tests on real DeepSeek V4 Flash expert file ranges."""
import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import struct
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
LAYOUT = {0: (1, 4), 1: (1, 2), 8: (32, 34), 10: (256, 84),
          16: (256, 66), 26: (1, 4)}


def inspect_model(path):
    with path.open('rb') as f:
        def number(fmt):
            return struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]

        def string():
            return f.read(number('Q')).decode('utf-8')

        def value(kind, keep=True):
            if kind == 8:
                length = number('Q')
                if keep:
                    return f.read(length).decode('utf-8')
                f.seek(length, 1)
                return
            if kind == 9:
                sub, count = number('I'), number('Q')
                if count > 10_000_000:
                    raise ValueError('unreasonable GGUF array')
                for _ in range(count):
                    value(sub, False)
                return
            return number({0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i',
                           6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[kind])

        if f.read(4) != b'GGUF' or number('I') != 3:
            raise ValueError('expected GGUF v3')
        nt, nk = number('Q'), number('Q')
        if nt > 100_000 or nk > 100_000:
            raise ValueError('unreasonable GGUF header')
        metadata = {}
        for _ in range(nk):
            key = string()
            metadata[key] = value(number('I'), key.startswith(('general.', 'deepseek4.')))
        if metadata.get('general.architecture') != 'deepseek4':
            raise ValueError('this smoke test requires DeepSeek V4, not Qwen')
        if metadata.get('deepseek4.block_count') != 43:
            raise ValueError('expected the 43-layer Flash model')
        tensors = []
        for _ in range(nt):
            name = string()
            dims = [number('Q') for _ in range(number('I'))]
            kind, offset = number('I'), number('Q')
            block, size = LAYOUT[kind]
            tensors.append(dict(name=name, dims=dims, type=kind, offset=offset,
                                bytes=math.prod(dims) // block * size))
        alignment = metadata.get('general.alignment', 32)
        base = (f.tell() + alignment - 1) // alignment * alignment
    for tensor in tensors:
        tensor['file_offset'] = base + tensor['offset']
    needed = max(t['file_offset'] + t['bytes'] for t in tensors)
    local = path.stat().st_size
    return dict(path=str(path), local_bytes=local, expected_bytes=needed,
                partial=local < needed, data_offset=base,
                architecture=metadata['general.architecture'],
                experts_per_token=metadata['deepseek4.expert_used_count'],
                tensors=tensors)


def extent_flags(path, offset):
    # FIEMAP reports encoded/compressed extents without altering the file.
    buf = bytearray(32 + 56 * 32)
    struct.pack_into('<QQIIII', buf, 0, offset, 4 << 20, 0, 0, 32, 0)
    try:
        with path.open('rb') as f:
            fcntl.ioctl(f.fileno(), 0xC020660B, buf, True)
        count = struct.unpack_from('<I', buf, 20)[0]
        flags = [struct.unpack_from('<I', buf, 32 + i * 56 + 40)[0]
                 for i in range(count)]
        return dict(count=count, flags=flags,
                    encoded_extents=any(flag & 8 for flag in flags))
    except OSError as exc:
        return dict(error=str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path)
    p.add_argument('--layers', default='0,7,14')
    p.add_argument('--experts', default='0,7,31,63,127,255')
    args = p.parse_args()
    model = args.model
    if model is None:
        name = 'DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf'
        model = PROJECT / 'gguf' / name
        if not model.exists():
            model = Path(str(model) + '.part')
    model = model.resolve()
    manifest = inspect_model(model)
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    (out / 'summary.json').unlink(missing_ok=True)
    (out / 'model_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    tensors = {t['name']: t for t in manifest['tensors']}
    print(f"DeepSeek Flash: {manifest['local_bytes']/2**30:.2f} GiB available; "
          f"{manifest['expected_bytes']/2**30:.2f} GiB full model; partial={manifest['partial']}", flush=True)
    layers = [int(v) for v in args.layers.split(',')]
    experts = [int(v) for v in args.experts.split(',')]
    jobs = []
    for layer in layers:
        for expert in experts:
            if not 0 <= expert < 256:
                raise ValueError('expert index outside 0..255')
            for projection, kind, dims in [('gate', 'iq2', [4096, 2048, 256]),
                                          ('up', 'iq2', [4096, 2048, 256]),
                                          ('down', 'q2', [2048, 4096, 256])]:
                t = tensors[f'blk.{layer}.ffn_{projection}_exps.weight']
                if t['dims'] != dims or t['type'] != (16 if kind == 'iq2' else 10):
                    raise ValueError('unexpected tensor shape or quantization')
                offset = t['file_offset'] + expert * (t['bytes'] // 256)
                if (offset & ~16383) + (4 << 20) > manifest['local_bytes']:
                    raise ValueError(f'complete probe range missing: layer {layer}, expert {expert}')
                jobs.append((f'l{layer}-e{expert}-{projection}', kind, offset))
    copy_offset = jobs[0][2]
    records = []
    for name, kind, offset in [('copy-dispatch', 'copy', copy_offset)] + jobs:
        cmd = [str(ROOT/'probe'), str(model), str(offset), str(ROOT/f'{kind}.bin')]
        if kind != 'copy':
            cmd.append(kind)
        started = time.monotonic()
        try:
            r = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True, timeout=20)
            log, exit_code = r.stdout + r.stderr, r.returncode
        except subprocess.TimeoutExpired as exc:
            stdout, stderr = exc.stdout or b'', exc.stderr or b''
            log = stdout.decode(errors='replace') + stderr.decode(errors='replace') + '\nTIMEOUT after 20 seconds\n'
            exit_code = 124
        (out / f'{name}.txt').write_text(log)
        record = dict(name=name, kind=kind, source_offset=offset,
                      exit_code=exit_code, elapsed_s=time.monotonic()-started)
        for key, pattern in {
            'gpu_submit_wait_ms': r'native_\w+_submit_wait_ms=([\d.]+)',
            'async_cold_ms': r'io_uring_buffered_GEM_read=PASS bytes=\d+ ms=([\d.]+)',
            'async_storage_bytes': r'io_uring_buffered_GEM_read=PASS.*storage_read_bytes=(\d+)',
            'max_abs_error': r'max_abs_error=([\deE+.-]+)',
            'relative_l2': r'relative_l2=([\deE+.-]+)',
        }.items():
            match = re.search(pattern, log)
            if match:
                record[key] = float(match[1])
        records.append(record)
        print(name, 'PASS' if exit_code == 0 else 'FAIL',
              f"GPU submit/wait {record.get('gpu_submit_wait_ms', math.nan):.3f} ms", flush=True)
        if exit_code:
            print(log, flush=True)
            break
    grouped = collections.defaultdict(list)
    for record in records:
        if 'gpu_submit_wait_ms' in record:
            grouped[record['kind']].append(record['gpu_submit_wait_ms'])
    summary = dict(timestamp=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                   kernel=platform.release(), model=str(model),
                   model_partial=manifest['partial'],
                   full_model_bytes=manifest['expected_bytes'],
                   tests_run=len(records), tests_expected=len(jobs)+1,
                   passed=all(r['exit_code'] == 0 for r in records) and len(records)==len(jobs)+1,
                   gpu_buffer_bytes=16<<20, probe_read_bytes=4<<20,
                   full_model_decode=False, input='deterministic synthetic activation vector',
                   experts='fixed test IDs; no inference router or expert cache simulation',
                   no_vulkan=True, extent_probe=extent_flags(model, copy_offset),
                   gpu_submit_wait_median_ms={k:statistics.median(v) for k,v in grouped.items()},
                   records=records)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Summary:', out/'summary.json', flush=True)
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
