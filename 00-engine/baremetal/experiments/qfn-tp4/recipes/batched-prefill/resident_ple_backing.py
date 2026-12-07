"""Observe the PLE payload in Linux system RAM over a resident guest invocation."""
from contextlib import contextmanager
import ctypes
import json
import mmap
import os
from pathlib import Path
import stat
import subprocess

# The verified INT8 checkpoint occupies only the prefix of the 64 GiB QEMU BAR.
PAYLOAD_BYTES = 51_840_267_624
BAR_BYTES = 64 << 30


def resident_pages(mapping):
    pages = (len(mapping) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vector = ctypes.create_string_buffer(pages)
    start = ctypes.c_char.from_buffer(mapping)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.mincore(ctypes.c_void_p(ctypes.addressof(start)), ctypes.c_size_t(len(mapping)), vector):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    # Linux defines bit zero for residency. Other bits are reserved.
    return vector.raw.translate(bytes(i & 1 for i in range(256))).count(b'\x01')


def swap_counters():
    fields = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
    return {key: int(fields[key]) for key in ('pswpin', 'pswpout')}


@contextmanager
def observe_ple_residency(path, serial):
    path = path.resolve(strict=True)
    fs = subprocess.check_output(['stat', '-f', '-c', '%t', '--', str(path)], text=True).strip()
    if fs != '1021994':
        raise ValueError('The resident guest needs a tmpfs-backed PLE table')
    with path.open('rb') as table:
        info = os.fstat(table.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_size != BAR_BYTES
                or info.st_blocks * 512 < PAYLOAD_BYTES):
            raise ValueError('Incomplete PLE payload or incorrect BAR size')
        # ACCESS_COPY permits obtaining the address without modifying the backing file.
        with mmap.mmap(table.fileno(), PAYLOAD_BYTES, access=mmap.ACCESS_COPY) as mapping:
            pages = (PAYLOAD_BYTES + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            before = resident_pages(mapping)
            if before != pages:
                # Fault previously swapped pages in before the first boot and its timers.
                for offset in range(0, PAYLOAD_BYTES, mmap.PAGESIZE):
                    _ = mapping[offset]
            start = swap_counters()
            ready = resident_pages(mapping)
            if ready != pages:
                raise RuntimeError(f'Only {ready} of {pages} PLE payload pages are resident')
            try:
                yield path
            finally:
                after = resident_pages(mapping)
                end = swap_counters()
                delta = {key: end[key] - start[key] for key in start}
                # System-wide swap activity could belong to another process.
                # In that case residency at the two endpoints is all we have proved.
                report = dict(payload_bytes=PAYLOAD_BYTES, page_size=mmap.PAGESIZE, payload_pages=pages,
                              pages_before_warmup=before, pages_at_start=ready, pages_at_end=after,
                              host_swap_pages=delta, continuously_resident_verified=(
                                  after == pages and not any(delta.values())))
                serial.with_name(serial.name + '.ple.json').write_text(json.dumps(report, indent=2) + '\n')
