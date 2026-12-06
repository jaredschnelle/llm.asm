"""Exercise four-row preparation and its owner-specific readbacks in the staged guest."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct

from check_guest_chain_mixer import exercise
from check_guest_draft_head import HOST_CALLS
from check_guest_target_dn import image_symbols


def check(image, nasm, *, followup=False, opening_offsets=(0, 0)):
    build = image / "firmware/build"
    flags = json.loads((build / "s2_target_flags.json").read_bytes())
    names = "ZH_W ZH_MAP AA_QY AA_IY S2_SPARSE_CACHE HT_CACHE AD_NORM AD_HEADS".split()
    addr = image_symbols(image, {name:name for name in names}, flags)
    constants = "".join(f"%define {name} {addr[name]}\n" for name in names if not name.startswith("AD_"))
    wrapper = "default rel\n"+constants+"""
section .text
%include "build/pp_kernel.inc"
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_prepare_accepted_rows
""" + HOST_CALLS + """
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_prepared.inc"
bp_prompt_no: dd TEST_CASE
pp_layout: incbin "build/pp_layout.bin"
pp_norm: incbin "build/pp_norm.bin"
pp_code: incbin "build/pp_prepare.sass"
pp_code_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    success = 1
    if followup:
        from prefill_chain_projection import followup_references
        from prefill_cache_reference import CacheLayout, PLANES
        assert "S2_FOLLOWUP_PREPARED" in flags
        cfg = json.loads((image/"reload/verification.json").read_bytes())["projection_samples"]
        positions = {(h[0],h[3]):struct.unpack("<i",raw)[0] for h,_,_,raw in followup_references(cfg) if h[2]==215}
        wrapper="%define S2_FOLLOWUP_PREPARED 1\n"+wrapper.replace("jmp s2_prepare_accepted_rows","jmp s2_prepare_followup")
        wrapper=wrapper.replace("bp_prompt_no:","s2_followup_position: dd TEST_POSITION\nbp_prompt_no:")
        if "S2_FOLLOWUP_EXCHANGE" in flags:
            wrapper="%define S2_FOLLOWUP_EXCHANGE 1\n"+wrapper.replace("bp_prompt_no:", "s2_exchange_followup_queries:\n    mov eax,29\n    ret\nbp_prompt_no:")
            success=29
    elif "S2_ACCEPTED_EXCHANGE" in flags:
        body = (image/"firmware/drivers/nvidia_ga10x/mtp_prefill_accepted_prepared.inc").read_text()
        body = body.replace('%include "drivers/nvidia_ga10x/mtp_prefill_accepted_exchange.inc"',
                            "s2_exchange_accepted_queries:\n    mov eax,23\n    ret")
        wrapper = "%define S2_ACCEPTED_EXCHANGE 1\n" + wrapper.replace(
            '%include "drivers/nvidia_ga10x/mtp_prefill_accepted_prepared.inc"',body)
        success = 23
    if "S2_ACCEPT_STREAM" in flags:
        wrapper = "%define S2_ACCEPT_STREAM 1\n%define MS_CPU_SIMULATION 1\n" + wrapper
        wrapper += """
section .data
AS_CAPACITY equ 512
as_steps: dd 1
as_rank: dd 0
as_position: dd TEST_POSITION+1
as_committed: dd TEST_POSITION+1,1,TEST_POSITION
"""
    else:
        assert opening_offsets == (0, 0)
    recipe = Path(__file__).resolve().parent.parent / "mtp"
    pin = json.loads((recipe / "prefill-prepare-kernel.json").read_bytes())["kernels"]["mtp_prefill_prepare"]
    norm = json.loads((recipe / "cache-prep-check.json").read_bytes())["norm_sha256"]
    uploads = [[(addr["AD_NORM"],1536,norm)]] * 4
    length = json.loads((image/"reload/verification.json").read_bytes())["length"]
    layouts = list(struct.iter_unpack("<4i", (build/"pp_layout.bin").read_bytes()))
    assert len(layouts)==8 and addr["AD_HEADS"] >= addr["AA_IY"] + 10240
    traces, stats = [], []
    for case in range(2):
        position = positions[case,0] if followup else length + opening_offsets[case]
        if followup:
            assert all(positions[case,rank]==position for rank in range(4))
        def launch(rank, slot, packet):
            code, n, regs, shared = struct.unpack_from("<QIII",packet,0x30)
            assert slot==0 and (regs,shared)==(pin["registers"],pin["shared_bytes"])
            assert hashlib.sha256(ct.string_at(code,n)).hexdigest()==pin["sha256"]
            assert struct.unpack_from("<6I",packet)==(256,1,1,10,1 if followup else 4,1)
            assert struct.unpack_from("<4Q",packet,0x160)==tuple(addr[k] for k in ("AA_QY","AD_NORM","AD_HEADS","HT_CACHE"))
            assert struct.unpack_from("<6i",packet,0x180)==(rank,position,*layouts[case*4+rank])
        outputs = []
        for rank in range(4):
            fields = {}
            if followup:
                fields[222]=(addr["AD_HEADS"]+rank*6144,6144)
                fields[223]=(addr["AD_HEADS"]+24*1024,4096)
                layout=CacheLayout(*layouts[case*4+rank],length)
                slot=layout.slot(position)
                if slot is not None:
                    assert 0<=slot<layout.capacity
                    base=addr["HT_CACHE"]
                    for i,(_,width) in enumerate(PLANES):
                        fields[224+i]=(base+slot*width,width)
                        base+=layout.capacity*width
                outputs.append(fields)
                continue
            for row in range(4):
                start = addr["AD_HEADS"]+row*28*1024
                fields[184+2*row] = (start+rank*6144,6144)
                fields[185+2*row] = (start+24*1024,4096)
            fields[192] = (addr["HT_CACHE"],layouts[case*4+rank][-1]*1040)
            outputs.append(fields)
        if followup:
            assert sum(224 in fields for fields in outputs)==1
        trace, counts = exercise(image,nasm,f"%define TEST_CASE {case}\n%define TEST_POSITION {position}\n"+wrapper,uploads,1,outputs,launch,success=success)
        traces.append(trace)
        stats.append(counts)
    return traces, stats


def captured_outputs(capture, config):
    """Construct the expected cache from Chevron's post-call boundary and the retained prefix."""
    from prefill_chain_prepared import references
    from prefill_cache_reference import PLANES
    from verify_mtp_full_scores import source

    cases = json.loads((capture/"manifest.json").read_bytes())["cases"]
    length = config["ffn_length"]
    for header, _, layout, history in references(config, second=True):
        case, _, depth, rank, _, _ = header
        if depth != 112:
            continue
        name = f"rank-{case}"
        def read(field, size):
            return source(capture/name,cases[name]["file_sha256"],f"s0-r{rank}-p0-{field}",size)
        for row in range(4):
            for i, field, size in ((0,"q",6144),(1,"kv",4096)):
                yield (case,length,184+2*row+i,rank), read(f"prepared-{field}-{row}",size)
        snapshot = bytearray(history)
        slots = [layout.slot(p) for p in range(length-4,length+4) if layout.slot(p) is not None]
        boundary = read("kv-out",len(slots)*1040)
        for i, slot in enumerate(slots):
            base = 0
            offset = i*1040
            for _, width in PLANES:
                start = base+slot*width
                snapshot[start:start+width] = boundary[offset:offset+width]
                base += layout.capacity*width
                offset += width
        yield (case,length,192,rank), bytes(snapshot)
