"""Exercise the EFI target loop and expert kernel argument writes with modeled GPU buffers."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mtp"))
from check_target_layer0_flow import compile_probe


def check(image):
    fw = image / "firmware"
    driver = fw / "drivers/nvidia_ga10x"
    cfg = json.loads((image / "reload/verification.json").read_bytes())
    assert cfg["require_preloaded_experts"] and cfg["resident_ple"]
    flags = json.loads((fw / "build/s2_target_flags.json").read_bytes())
    assert "QFN_RESIDENT_EXPERTS" in flags
    group_bytes = 506880
    table = struct.unpack_from("<200I", (fw / "build/re_preload.bin").read_bytes())
    bases = [(rank+1) << 36 for rank in range(4)]

    def address(rank, layer):
        start = table[rank*50]
        return bases[rank] + (table[rank*50+layer]-start)*group_bytes

    loader = (driver / "ga10x_pair.inc").read_text()
    lookup = loader[loader.index("re_layer_base:"):loader.index("re_keys equ")]
    support = "\n%define QFN_RESIDENT_EXPERTS 1\nsection .text\n" + lookup + "\nsection .bss\nglobal re_bound\nre_bound: resq 4\nbl_layer: resd 1\n"
    begin = (driver / "verify_dma.inc").read_text().split("vf_begin:\n",1)[1]
    guard = begin[:begin.index("    ; Fault in the arena")]
    support += "\nsection .text\nglobal ready\nready:\n" + guard
    support += "    mov eax,1\n    ret\n.missing_experts:\n    xor eax,eax\n    ret\n"
    # Assemble each actual kernel argument sequence against a guarded parameter block.
    calls = [("prefill", "ga10x_batch_experts.inc", "r13d", 0x170),
             ("draft", "mtp_prefill_expert_jobs.inc", "r15d", 0x170),
             ("chain", "mtp_prefill_chain_router.inc", "r15d", 0x1c0)]
    for name, filename, reg, offset in calls:
        source = (driver / filename).read_text()
        head, tail = source.split("    call re_bind_kernel_arg\n")
        code = head[head.rindex("    mov eax,"+reg+"\n"):] + "    call re_bind_kernel_arg\n"
        assert tail.startswith("    test eax,eax\n    jz .failed\n")
        support += f"""
section .text
global {name}_args
{name}_args:
    push r13
    push r15
    mov {reg},edi
    mov [bl_layer],esi
    mov rdi,rdx
{code}    test eax,eax
    jz .failed
    mov eax,1
.failed:
    pop r15
    pop r13
    ret
"""
    with TemporaryDirectory() as tmp:
        lib, _ = compile_probe(image, Path(tmp), live=True, support_asm=support)
    bound = (ct.c_uint64*4).in_dll(lib, "re_bound")
    for mask in range(16):
        for rank in range(4):
            bound[rank] = bases[rank] if mask & (1 << rank) else 0
        assert lib.ready()==int(mask==15)
    packet = (ct.c_ubyte*512)()
    guard = bytes([0xa5])*len(packet)
    writes = 0
    for name, filename, reg, offset in calls:
        bind = getattr(lib, name+"_args")
        bind.argtypes = [ct.c_uint, ct.c_uint, ct.c_void_p]
        for layer in (range(48) if name=="prefill" else [48]):
            for rank in range(4):
                ct.memset(packet,0xa5,len(packet))
                bound[rank] = 0
                assert bind(rank,layer,packet)==0 and bytes(packet)==guard
                bound[rank] = bases[rank]
                assert bind(rank,layer,packet)==1
                expected = guard[:offset]+struct.pack("<Q",address(rank,layer))+guard[offset+8:]
                assert bytes(packet)==expected
                writes += 1

    layer_num = ct.c_uint32.in_dll(lib,"fm_desc")
    events = []
    unexpected = []
    router, gate, down = 0x525401, 0x455801, 0x455802
    sig = ct.CFUNCTYPE(ct.c_uint64,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64)
    @sig
    def callback(tag,rank,dest,src,size):
        if tag in (router,gate,down):
            pointer = ct.c_uint64.from_address(dest+0x1c0).value if tag==router else None
            events.append((rank,tag,pointer))
        # The target job loader reads its list by CE, reads the expert disk,
        # then calls red_upload. None of these actions may occur here.
        if tag in (5,6,7) or (tag==2 and size==group_bytes):
            unexpected.append((tag,rank,size))
            return 0
        return 1
    ct.c_void_p.in_dll(lib,"callback").value = ct.cast(callback,ct.c_void_p).value
    router_launches = 0
    for layer in range(48):
        layer_num.value = layer
        events.clear()
        assert lib.run()==1 and not unexpected
        assert events==[(rank,tag,address(rank,layer) if tag==router else None)
                        for rank in range(4) for tag in (router,gate,down)]
        router_launches += 4
    for rank in range(4):
        bound[rank] = 0
        events.clear()
        assert lib.run()==0 and not unexpected and len(events)==rank*3
        bound[rank] = bases[rank]
    return dict(checked_argument_writes=writes, missing_pool_argument_checks=writes,
                target_router_launches=router_launches, target_expert_kernel_launches=router_launches*2,
                target_job_readbacks=0, target_expert_group_reads=0, target_expert_uploads=0,
                missing_rank_failures=4, tested_startup_masks=16, physical_execution=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve()),indent=2))
