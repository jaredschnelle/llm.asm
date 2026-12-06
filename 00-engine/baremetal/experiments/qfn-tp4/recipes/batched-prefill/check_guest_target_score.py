"""Exercise the four live target rows, causal tile bounds and actual score kernel descriptors."""
import ctypes as ct
import hashlib
import json
import struct
from pathlib import Path

from check_guest_chain_mixer import exercise
from check_guest_draft_head import HOST_CALLS
from check_guest_target_dn import image_symbols
from verify_mtp_dense_scores import tile_bounds


PINS = json.loads((Path(__file__).resolve().parent.parent/"mtp/full-score-kernels.json").read_bytes())["kernels"]
KERNELS = ("mtp_dense_warps","mtp_dense_merge_warps","mtp_dense_merge_splits")


def check_launch(addr, count, slot, packet, query_address, cache_address, capacity, rows=4):
    pin=PINS[KERNELS[slot]]
    ptr,n,regs,shared=struct.unpack_from("<QIII",packet,0x30)
    assert (n,regs,shared)==(pin["code_bytes"],pin["registers"],pin["shared_bytes"])
    assert hashlib.sha256(ct.string_at(ptr,n)).hexdigest()==pin["sha256"]
    shape=((32,1,1,2,count*4,rows),(256,1,1,24,count,rows),(256,1,1,24,rows,1))[slot]
    assert struct.unpack_from("<6I",packet)==shape
    if slot==0:
        assert struct.unpack_from("<3QI4xQ",packet,0x160)==(query_address,cache_address,addr["MD_WARP"],capacity,addr["MD_BOUNDS"])
    elif slot==1:
        dest=addr["S2_SCORE_PART"] if count==1 else addr["S2_SCORE_SPLIT"]
        assert struct.unpack_from("<2Q",packet,0x160)==(addr["MD_WARP"],dest)
    else:
        assert count>1 and struct.unpack_from("<2QI",packet,0x160)==(addr["S2_SCORE_SPLIT"],addr["S2_SCORE_PART"],count)



def score_storage():
    wrapper = ""
    for name, kernel in zip(("md_warp","md_merge_w","md_merge_s"),KERNELS):
        wrapper+=f'{name}: incbin "build/{kernel}.sass"\n{name}_end:\n'
    wrapper+="""
section .bss
md_splits: resd 1
md_warp_count: resd 1
md_slots: resd 1
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    return wrapper


def check(image, capture, nasm, *, next_width=0):
    fw = image / "firmware"
    flags = json.loads((fw/"build/s2_target_flags.json").read_bytes())
    names = "MD_BOUNDS MD_WARP S2_SCORE_SPLIT S2_SCORE_PART ZH_MAP QS_QB S2_SPARSE_CACHE".split()
    persistent="S2_PERSISTENT_TARGET_CACHE" in flags
    if persistent:names.append("S2_CACHE_STRIDE")
    addr = image_symbols(image,{name:name for name in names},flags)
    partial = 4*24*258*4
    assert addr["MD_WARP"]==addr["MD_BOUNDS"]+512
    assert addr["S2_SCORE_SPLIT"]==addr["MD_WARP"]+32*partial
    assert addr["S2_SCORE_PART"]==addr["S2_SCORE_SPLIT"]+8*partial
    assert addr["S2_SCORE_PART"]+partial<=addr["ZH_MAP"]
    const = "".join(f"%define {name} {addr[name]}\n" for name in ("MD_BOUNDS","MD_WARP","ZH_MAP","QS_QB","S2_SPARSE_CACHE"))
    wrapper = """default rel
%define MS_CPU_SIMULATION 1
section .text
%include "build/mtp_dense_launch.inc"
%include "drivers/nvidia_ga10x/dense_score_dispatch.inc"
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_score_target_rows
"""+const+HOST_CALLS+'\n%include "drivers/nvidia_ga10x/mtp_prefill_target_score.inc"\n'
    second=bool(next_width)
    if "S2_NEXT_SCORE" in flags:
        assert 0<=next_width<=4
        wrapper="%define S2_NEXT_SCORE 1\n"+wrapper
        wrapper+=f"\nsection .data\ns2_dn_step: dd {2 if second else 1}, {next_width}\ns2_next_position: dd PW_LENGTH+{next_width}\nsection .text\n"
        if second:
            # Unexpected first-opening output calls fail the second-opening probe.
            wrapper="%define S2_TARGET_ATTENTION_OUTPUT 1\n"+wrapper
            wrapper+="s2_publish_target_score:\ns2_target_attention_output:\n    xor eax,eax\n    ret\n"
    else:
        assert not second
    if persistent:
        # Exercise the score kernel on every private layer address, including
        # ones far beyond the first slot. The preparation probe checks its writer.
        wrapper="%define S2_PERSISTENT_TARGET_CACHE 1\n"+wrapper
        wrapper+="\nsection .data\ns2_sparse_address: dq TEST_CACHE\nsection .text\n"
    wrapper += score_storage()
    pos=json.loads((image/"reload/verification.json").read_bytes())["length"]
    pos+=next_width
    sample=275 if second else 159
    counts=[]
    for rank in range(4):
        name=f"s{int(second)}-r{rank}-qsa3-p0-score-layout"
        first=(capture/"rank-0"/name).read_bytes()
        assert first==(capture/"rank-1"/name).read_bytes()
        counts.append(struct.unpack("<7i",first)[2])
    uploads=[]
    for rank,count in enumerate(counts):
        table=tile_bounds((2048,rank*512,512),pos,4,count,516)
        uploads.append([(addr["MD_BOUNDS"],512,hashlib.sha256(table).hexdigest())])

    def launch(rank, slot, packet):
        check_launch(addr, counts[rank], slot, packet, addr["QS_QB"], cache_address, 516)

    slots=12 if persistent else 1
    totals={}
    for slot in range(slots):
        cache_address=addr["S2_SPARSE_CACHE"]+slot*addr.get("S2_CACHE_STRIDE",0)
        trace,stats=exercise(image,nasm,f"%define TEST_CACHE {cache_address}\n"+wrapper,uploads,
                             [2+int(c>1) for c in counts],[{sample:(addr["S2_SCORE_PART"],partial)} for _ in counts],launch)
        for key in ("rank_weight_uploads","kernel_dispatches","checked_endpoints","checked_failures"):
            totals[key]=totals.get(key,0)+stats[key]
    return trace,dict(totals,cache_slots=slots,physical_execution=False)
