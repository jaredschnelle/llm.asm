"""Exercise the staged EFI transfer checks against owned-pool fixtures without a GPU."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_projection_replay import macro


def check(image, nasm):
    fw = image / 'firmware'
    driver = fw / 'drivers/nvidia_ga10x'
    pair = (driver / 'ga10x_pair.inc').read_text()
    guard = pair[pair.index('%ifdef QFN_RESIDENT_TRANSFER_AUDIT\n; After preload'):]
    if 'call wf_copy_allowed' not in (driver/'ga10x_m2.inc').read_text().split('m2_dma_copy:\n', 1)[1][:80]:
        raise ValueError('Expected the guard at copy entry')
    wrapper = """
default rel
%define QFN_RESIDENT_TRANSFER_AUDIT 1
%define HC_W 4096
section .data
global active_ga10x_context, ga10x_state_begin, re_bound, wf_active, submissions
active_ga10x_context: dq 0
ga10x_state_begin: times 16 db 0
ga10x_state_end:
times 3*16 db 0
re_bound: times 4 dq 0
wf_active: db 0
align 8
submissions: dq 0
source: dq 1
section .text
global wf_copy_allowed, upload
upload:
    test edi,edi
    jz .activation
    qs_upload HC_W,[source],8
    ret
.activation:
    qs_upload 8192,[source],8
    ret
.failed:
    xor eax,eax
    ret
wf_reject_scratch:
    xor eax,eax
    ret
red_upload:
    inc qword [submissions]
    mov eax,1
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
section .text
"""
    src = macro(driver/'ga10x_open_sparse.inc','qs_upload') + wrapper + guard
    with TemporaryDirectory() as directory:
        lib = assemble(fw, Path(directory)/'audit', src, nasm)
        context = ct.c_uint64.in_dll(lib,'active_ga10x_context')
        contexts = ct.addressof(ct.c_char.in_dll(lib,'ga10x_state_begin'))
        bases = (ct.c_uint64*4).in_dll(lib,'re_bound')
        active = ct.c_ubyte.in_dll(lib,'wf_active')
        requests = ct.c_uint64.in_dll(lib,'submissions')
        lib.wf_copy_allowed.argtypes = [ct.c_uint64,ct.c_uint64,ct.c_uint64]
        sizes = json.loads((image/'reload/verification.json').read_text())['resident_weight_pool_bytes']
        def allowed(dest, size):
            return bool(lib.wf_copy_allowed(dest, 0, size))
        assert allowed(1, 8) and lib.upload(1) and requests.value == 1
        active.value = 1
        assert not lib.upload(1) and requests.value == 1
        assert lib.upload(0) and requests.value == 2
        assert not allowed(1, 8)
        for rank, size in enumerate(sizes):
            base = (rank+1) << 36
            end = base + size
            context.value = contexts + 16*rank
            assert not allowed(base,1)
            bases[rank] = base
            for dest, count in ((base,1),(end-1,1),(base-1,2),(base-1,size+2),(end-1,2)):
                assert not allowed(dest,count)
            assert allowed(base-8,8) and allowed(end,8) and allowed(base,0)
            assert not allowed(2**64-4,8)
            assert allowed((rank+5) << 36,4)
        context.value = contexts + 1
        assert not allowed(1,1)
    return dict(ranks_checked=len(sizes), postload_scratch_weight_rejected=True,
                preloaded_and_activation_copy_controls_passed=True, physical_gpu_execution=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('nasm',type=Path)
    args=p.parse_args()
    if not __debug__:
        p.error('Run with assertions enabled')
    print(json.dumps(check(args.image.resolve(),args.nasm.resolve()),indent=2))
