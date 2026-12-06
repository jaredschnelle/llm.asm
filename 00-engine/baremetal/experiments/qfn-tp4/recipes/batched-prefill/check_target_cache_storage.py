"""Replay the staged seed transfer with the twelve captured four-rank KV and index planes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes as ct
import argparse
import hashlib
import json
import sys
from check_guest_target_dn import image_symbols
from check_prefill_gather import assemble
from check_projection_replay import macro
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"reference"))
from target_trunk_cache import initial_state
from verify_mtp_full_scores import source
def check(image, capture, nasm):
    fw=image/"firmware"
    dr=fw/'drivers/nvidia_ga10x'
    names='M2_VA_SMOKE_VRAM PF_ARENA_MIB ZC_SUM HC_ROW CT_POOL CT_TAIL CT_LAYER_BYTES BQH_CACHE_BASE'.split()
    flags=json.loads((fw/'build/s2_target_flags.json').read_bytes());v=image_symbols(image,{n:n for n in names},flags)
    body=(dr/'mtp_prefill_target_sparse_prepare.inc').read_text().split('    hc_launch bs_prep')[0]
    asm='default rel\n%define S2_PERSISTENT_TARGET_CACHE 1\n%define S2_TARGET_TRUNK 1\n'
    asm+=''.join(f'%define {k} {x}\n' for k,x in v.items())+macro(dr/'ga10x_batch_deltanet.inc','bd_copy')
    asm+='''
    section .text
    global run
    run:
        mov [fm_desc],edi
        mov [callback],rsi
        jmp s2_prepare_target_sparse
    m2_dma_copy:
        push rbp
        mov rbp,rsp
        and rsp,-16
        call [callback]
        mov rsp,rbp
        pop rbp
        ret
    '''+body+'''
        mov eax,1
        ret
    .failed:
        xor eax,eax
        ret
    section .bss
    global s2_sparse_address
    s2_sparse_address: resq 1
    fm_desc: resd 1
    callback: resq 1
    section .note.GNU-stack noalloc noexec nowrite progbits
    '''
    cases=json.loads((capture/'manifest.json').read_bytes())['cases']
    span=8<<20;end=v['M2_VA_SMOKE_VRAM']+(v['PF_ARENA_MIB']<<20);base=end-span
    extent=v['CT_POOL']+129*256;stride=(extent+255)&~255
    transfers=0;guard_bytes=0;digest=hashlib.sha256();destinations=set()
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/'seed',asm,nasm)
        cbtype=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)
        lib.run.argtypes=[ct.c_int,cbtype]
        for case in ('rank-0','rank-1'):
            for rank in range(4):
                srcs={};want={}
                for layer in range(3,48,4):
                    def read(field,n):
                        return source(capture/case,cases[case]['file_sha256'],f's0-r{rank}-qsa{layer}-'+field,n)
                    buf=initial_state(read,rank);assert len(buf)==extent
                    srcs[v['BQH_CACHE_BASE']+(layer//4)*0x100000]=buf;want[layer]=buf
                bank=bytearray(b'\xa5')*span
                for layer in range(3,48,4):
                    events=[]
                    @cbtype
                    def copy(dst,src,n):
                        events.append((dst,src,n))
                        if not base<=dst<=end-n or src not in srcs or n!=extent:return 0
                        bank[dst-base:dst-base+n]=srcs[src];return 1
                    assert lib.run(layer,copy)==1 and len(events)==1
                    addr,src,n=events[0]
                    assert addr==base+layer//4*stride==ct.c_uint64.in_dll(lib,'s2_sparse_address').value
                    assert src==v['BQH_CACHE_BASE']+layer//4*0x100000
                    destinations.add(addr);transfers+=1
                for layer,data in want.items():
                    i=layer//4*stride;assert bank[i:i+extent]==data
                    assert bank[i+extent:i+stride]==bytes([165])*(stride-extent)
                    digest.update(bank[i:i+extent])
                assert bank[12*stride:]==bytes([165])*(span-12*stride)
                guard_bytes+=span-12*extent
    assert len(destinations)==12
    return dict(scope='Host-simulated DMA using assembled guest descriptors and authenticated Chevron prefill state. Every destination is checked after seeding all twelve sparse layers.',
        physical_execution=False,cases=2,ranks=4,layers=12,transfers=transfers,state_bytes_per_layer=extent,aligned_stride=stride,
        reserved_bytes_per_rank=span,verified_payload_bytes=transfers*extent,untouched_guard_bytes=guard_bytes,
        retained_sha256=digest.hexdigest())

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("capture",type=Path,help="Matched 1,094-token Chevron trace")
    parser.add_argument("nasm",type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.capture.resolve(),args.nasm.resolve()),indent=2))
