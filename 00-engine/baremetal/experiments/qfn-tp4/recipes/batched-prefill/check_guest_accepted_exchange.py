"""Exercise the guest four-row exchange and the original target entry using separate GPU banks."""
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_projection_replay import macro
from verify_mtp_full_scores import source

Q_SLICE = 6144
KV = 4096
STRIDE = 4*Q_SLICE + KV
SIZE = 4*STRIDE
CALL = ct.CFUNCTYPE(ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64,ct.c_uint64)
WRAPPER = """
default rel
%define MS_CPU_SIMULATION 1
%define S2_ACCEPTED_EXCHANGE 1
section .text
global run
run:
    push r15
    mov [callback],rdi
    mov [vf_depth],esi
    test edx,edx
    jnz .target
    call s2_exchange_accepted_queries
    pop r15
    ret
.target:
    call s2_exchange_target_queries
    pop r15
    ret
red_select:
    mov [rank],edi
    ret
m2_dma_copy:
    mov ecx,1
    jmp event
pm_upload:
    mov ecx,2
    jmp event
vf_emit:
    cmp ecx,[rank]
    jne .bad
    cmp r9d,PW_LENGTH
    jne .bad
    cmp r10d,1
    jne .bad
    mov edi,r8d
    mov ecx,3
    jmp event
.bad:
    xor eax,eax
    ret
event:
    mov r8d,edx
    mov rdx,rdi
    mov edi,ecx
    mov rcx,rsi
    mov esi,[rank]
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
%include "drivers/nvidia_ga10x/mtp_prefill_target_exchange.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_exchange.inc"
section .bss
rank: resd 1
vf_depth: resd 1
callback: resq 1
global vf_buffer
vf_buffer: resb 114688
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def captured(capture, case, manifest):
    folder = capture / f"rank-{case}"
    hashes = manifest["cases"][folder.name]["file_sha256"]
    owners, tails = [], []
    for rank in range(4):
        prefix = f"s0-r{rank}-p0-prepared-"
        owners.append([source(folder,hashes,prefix+f"q-{i}",Q_SLICE) for i in range(4)])
        tails.append([source(folder,hashes,prefix+f"kv-{i}",KV) for i in range(4)])
    joined = [b"".join(owner[row] for owner in owners) for row in range(4)]
    expected = [b"".join(q+kv for q,kv in zip(joined,private)) for private in tails]
    return owners,tails,expected


def check(image, capture, nasm):
    from check_guest_target_dn import image_symbols

    fw = image/"firmware"
    length = json.loads((image/"reload/verification.json").read_bytes())["length"]
    flags = json.loads((fw/"build/s2_target_flags.json").read_bytes())
    names = ("AD_HEADS","QS_QB")
    symbols = image_symbols(image,{k:k for k in names},flags)
    assert symbols["AD_HEADS"] != symbols["QS_QB"]
    constants = "".join(f"%define {name} {symbols[name]}\n" for name in names)
    asm = constants + f"%define PW_LENGTH {length}\n"
    asm += macro(fw/"drivers/nvidia_ga10x/mtp_prefill_draft_head.inc","zh_sample")+WRAPPER
    manifest = json.loads((capture/"manifest.json").read_bytes())
    with TemporaryDirectory() as tmp:
        lib = assemble(fw,Path(tmp)/"exchange",asm,nasm)
        lib.run.argtypes = [CALL,ct.c_uint32,ct.c_uint32]
        bounce = ct.addressof(ct.c_byte.in_dll(lib,"vf_buffer"))
        for case in range(2):
            owners,tails,want = captured(capture,case,manifest)
            def simulate(depth, target=False, fail=None):
                # Distinct poison detects copying untouched lanes from the wrong producer.
                banks = [bytearray([0xa0+r])*SIZE for r in range(4)]
                addr = symbols["QS_QB" if target else "AD_HEADS"]
                for r,bank in enumerate(banks):
                    for row in range(4):
                        query = row*STRIDE+r*Q_SLICE
                        end = (row+1)*STRIDE
                        bank[query:query+Q_SLICE] = owners[r][row]
                        bank[end-KV:end] = tails[r][row]
                events = [(1,r) for r in range(4)]
                for r in range(4):
                    events.append((2,r))
                    if depth==49:
                        events.append((3,r))
                calls, errors = [], []
                @CALL
                def dispatch(op,rank,dst,src,size):
                    try:
                        step = len(calls)
                        assert (op,rank)==events[step] and size==SIZE
                        calls.append(op)
                        if op==1:
                            assert (dst,src)==(0x1100000000,addr)
                            ct.memmove(bounce,bytes(banks[rank]),size)
                        elif op==2:
                            assert dst==addr
                            banks[rank][:] = ct.string_at(src,size)
                            assert banks[rank]==want[rank]
                        else:
                            assert (dst,src)==((158 if target else 193),addr)
                            assert banks[rank]==want[rank]
                        return int(step!=fail)
                    except Exception as exc:
                        errors.append(repr(exc))
                        return 0
                outcome = lib.run(dispatch,depth,target)
                assert not errors,errors
                assert outcome==int(fail is None)
                assert len(calls)==(len(events) if fail is None else fail+1)
                if fail is None:
                    assert banks==want
            for target in (False,True):
                simulate(49,target)
                simulate(24,target)
                for i in range(12):
                    simulate(49,target,i)

            # Real checkpoints can have replicated KV. Give every receiver a
            # distinct tail so substituting a peer's values is observable.
            tails = [[bytes([0x70+4*r+row])*KV for row in range(4)] for r in range(4)]
            for r in range(4):
                distinct = bytearray(want[r])
                for row in range(4):
                    end = (row+1)*STRIDE
                    distinct[end-KV:end] = tails[r][row]
                want[r] = bytes(distinct)
            for target in (False,True):
                simulate(49,target)
    return dict(prompts=2,rows_per_prompt=4,ranks=4,verified_receiver_bytes=2*4*SIZE,
                owner_reads_per_prompt=4,receiver_uploads_per_prompt=4,checked_failure_exits_per_entry=24,
                legacy_target_entry_checked=True,distinct_receiver_kv_checked=True,transport="shared guest RAM",physical_execution=False)
