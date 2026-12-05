"""Replay the native compact draft upload on both archived token streams using checkpoint bytes."""
import argparse
import ctypes as ct
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

VOCAB = 248320
WIDTH = 2560
ROW = WIDTH * 2
CHUNK = 1024


def assemble(fw, out):
    lookup = (fw / "qfn_embedding.inc").read_text()
    projection = (fw / "projection_guest.inc").read_text()
    constants = lookup[:lookup.index("qfn_load_embeddings:")]
    function = lookup[lookup.index("qfn_text_embedding:"):lookup.index("; edi = token ID, rsi")]
    upload = projection[projection.index("mp_upload_embeddings:"):projection.index("; Run the actual resident")]
    asm = f"""bits 64
default rel
%define MP_H {WIDTH}
%define MP_EM 0x2004000000
section .text
{constants}
{function}
%include "embedding_rows.inc"
{upload}
global run_upload
run_upload:
    mov ecx,esi
    mov rsi,rdi
    jmp mp_upload_embeddings
m2_dma_copy:
    mov [transfer],rdi
    mov [transfer+8],rsi
    mov [transfer+16],edx
    inc dword [transfer+20]
    mov eax,1
    ret
section .bss
global table, buffer, transfer
table:
ck_emb_chunks: resq CK_EMB_CHUNKS
transfer: resq 3
buffer:
vf_buffer: resb 4*{ROW}+16
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    (out / "check.asm").write_text(asm)
    subprocess.run(["nasm", "-Wall", "-Werror", "-f", "elf64", f"-I{fw}/", "check.asm"], cwd=out, check=True)
    subprocess.run(["ld", "-shared", "-Bsymbolic", "check.o", "-o", "check.so"], cwd=out, check=True)
    return ct.CDLL(str(out / "check.so"))


def check(fw, model, archive):
    report = dict(archived_tokens=0, archived_batches=0, directed_batches=0, rejected_batches=0)
    with TemporaryDirectory() as directory, model.open("rb") as file:
        size, = struct.unpack("<Q", file.read(8))
        field = json.loads(file.read(size))["model.language_model.embed_tokens.weight"]
        lo, hi = field["data_offsets"]
        if field["dtype"] != "BF16" or field["shape"] != [VOCAB, WIDTH] or hi - lo != VOCAB * ROW:
            raise ValueError("Unexpected checkpoint embedding format")
        base = file.tell() + lo
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mem:
            lib = assemble(fw, Path(directory))
            lib.run_upload.argtypes = [ct.POINTER(ct.c_int32), ct.c_uint32]
            table = (ct.c_uint64 * ((VOCAB+CHUNK-1)//CHUNK)).in_dll(lib, "table")
            for index in range(len(table)):
                table[index] = ct.addressof(ct.c_char.from_buffer(mem, base + index * CHUNK * ROW))
            buf = (ct.c_ubyte * (4*ROW+16)).in_dll(lib, "buffer")
            transfer = (ct.c_ubyte * 24).in_dll(lib, "transfer")

            def run(ids, valid):
                ct.memset(buf, 0xa5, len(buf))
                ct.memset(transfer, 0, len(transfer))
                array = (ct.c_int32 * len(ids))(*ids)
                if lib.run_upload(array, len(ids)) != int(valid):
                    raise ValueError(f"Unexpected upload result for {ids}")
                expected = b""
                if valid:
                    expected = b"".join(os.pread(file.fileno(), ROW, base + i*ROW) for i in ids)
                    args = struct.unpack("<QQII", bytes(transfer))
                    if args != (0x2004000000, 0x1100000000, len(ids)*ROW, 1):
                        raise ValueError(f"Unexpected copy descriptor {args}")
                elif any(transfer):
                    raise ValueError("Invalid batch submitted a copy")
                if bytes(buf) != expected + b"\xa5" * (len(buf)-len(expected)):
                    raise ValueError(f"Incorrect resident bytes or guard for {ids}")

            receipts = json.loads((archive / "november-reference.json").read_bytes())["cases"]
            for label in ("rank-0", "rank-1"):
                raw = (archive / f"{label}-output.i32").read_bytes()
                if hashlib.sha256(raw).hexdigest() != receipts[label]["output_sha256"]:
                    raise ValueError(f"Changed archived IDs for {label}")
                ids = struct.unpack("<512i", raw)
                offset = 0
                while offset < len(ids):
                    m = min(1 + report["archived_batches"] % 4, len(ids) - offset)
                    run(ids[offset:offset+m], True)
                    offset += m
                    report["archived_batches"] += 1
                report["archived_tokens"] += offset
            for ids in ([0], [VOCAB-1, 0], [1023,1024,1023], [VOCAB-1,1024,0,VOCAB-1]):
                run(ids, True)
                report["directed_batches"] += 1
            for ids in ([], [0]*5, [VOCAB], [-1,0], [0,VOCAB,1], [1,2,3,-1]):
                run(ids, False)
                report["rejected_batches"] += 1
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("guest", "checkpoint", "november_reference"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    print(json.dumps(check(a.guest.resolve() / "firmware", a.checkpoint, a.november_reference), indent=2))
