"""Exercise the assembled reply controller with four simulated device completions per opening."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_guest_accepted_stream import CALLBACK, POINTER, STUB, WORD, snapshot
from check_guest_opening_accept import ASM, control_source
from check_prefill_gather import assemble
from prefill_target_trunk import accept_references, next_window_references, references
from verify_mtp_accept import host_kernel_lib


DRIVER = """
section .text
global s2_finish_reply, vf_depth, s2_published, as_committed, s2_next_dn_armed
%include "drivers/nvidia_ga10x/mtp_prefill_reply_loop.inc"
s2_project_accepted_rows:
    mov ecx,6
    call event
    test eax,eax
    jz .done
    jmp s2_accept_opening
.done:
    ret
section .bss
s2_next_dn_armed: resd 1
"""


def check(image, nasm, stock_source, schedule=None):
    fw = image/"firmware"
    flags, layout, prefix = control_source(image)
    assert "S2_FULL_REPLY" in flags
    cfg = json.loads((image/"reload/verification.json").read_bytes())
    samples = cfg["projection_samples"]
    archived = cfg["mtp_reply_reference"]
    budget = cfg.get("mtp_reply_tokens", 512)
    if budget != 512:
        assert f"S2_REPLY_LIMIT={budget}" in flags
        prefix += f"%define S2_REPLY_LIMIT {budget}\n"
    prefix += "%define HD_ROWS 62080\n%define S2_ACCEPT_STREAM 1\n%define S2_FULL_REPLY 1\n"
    timed = "S2_PHASE_CLOCK" in flags
    depth = 50 if timed else 49
    program = ASM.replace('%include "drivers/', STUB+'\n%include "drivers/') + DRIVER
    if timed:
        prefix += "%define S2_PHASE_CLOCK 1\n"
        # Assemble the exact guest phase routines with a deterministic clock.
        clocks = (fw/"drivers/nvidia_ga10x/verify_dma.inc").read_text().split("\nvf_clock:\n",1)[1]
        clocks = clocks.split("\n%ifdef S2_WARM_PREFILL", 1)[0].rsplit("\n%endif", 1)[0]
        clocks = clocks.replace("align 8,db 0","section .data\nalign 8,db 0")
        program += """
section .text
global vf_drafts_ready,vf_prefill_end,vf_warm_start,vf_reply_end,vf_skipped
global vf_started,vf_forward,vf_bench_active,test_clock
edge_tsc:
    mov rax,[test_clock]
    ret
section .bss
test_clock: resq 1
vf_started: resq 1
vf_forward: resq 1
section .text
vf_clock:
""" + clocks
    results = []
    first = samples["opening_windows"]
    second = [struct.unpack("<6i", raw) for h, _, _, raw in next_window_references(samples) if h[2:4] == (256, 0)]
    observed_ids, observed_accept = {}, {}
    for step in range(2):
        for h, _, _, raw in references(samples, second=bool(step)):
            if h[2] == (282 if step else 177):
                observed_ids[step,h[0],h[3]] = struct.unpack("<4i",raw)
        for h, _, _, raw in accept_references(samples, second=bool(step)):
            observed_accept[step,h[0],h[3]] = bytes(raw)

    with TemporaryDirectory() as tmp:
        lib = assemble(fw, Path(tmp)/"reply", prefix+program, nasm)
        lib.run.argtypes = [WORD, CALLBACK]
        stock = host_kernel_lib(stock_source, Path(tmp))
        def var(name): return WORD.in_dll(lib, name)
        live = (WORD*6).in_dll(lib,"s2_tokens")
        dn = (WORD*2).in_dll(lib,"s2_dn_step")
        record = (WORD*12).in_dll(lib,"as_committed")
        buffer = (ct.c_char*48).in_dll(lib,"vf_buffer")
        for case, ids in enumerate(archived):
            widths = schedule['cases'][f'rank-{case}']['widths'] if schedule else None
            for fail in (True, False):
                lines, errors, targets, states = [], [], {}, {}
                rank_reads = 0
                if timed:
                    qword = lambda name: ct.c_uint64.in_dll(lib,name)
                    clock = qword("test_clock")
                    clock.value = 2000
                    useful_ticks = 2000
                    for symbol in ("vf_started","vf_forward","vf_warm_start","vf_reply_end"):
                        qword(symbol).value = 0
                    ct.c_ubyte.in_dll(lib,"vf_bench_active").value = 1
                    lib.vf_drafts_ready()
                    assert qword("vf_prefill_end").value == useful_ticks
                def setup(step):
                    start = cfg['length'] if step == 0 else record[0]
                    var('s2_next_position').value = start
                    dn[:] = [1 if step==0 else 2, 0 if step==0 else record[1]]
                    var('result_tag').value = 178 if step==0 else 283
                    if step < 2:
                        live[:] = (first,second)[step][case]
                        for rank in range(4): targets[rank] = observed_ids[step,case,rank]
                        return
                    offset = var('as_length').value
                    width = widths[step] if widths is not None else (step % 4)+1
                    emitted = (ids[offset:offset+width]+[10,11,12,13])[:width]
                    proposals = emitted[:width-1]+[(emitted[-1]+1)%248320]*(4-width)
                    live[:] = [record[4],record[5],ids[offset-1],*proposals]
                    for rank in range(4): targets[rank] = (emitted+[0]*4)[:4]

                @CALLBACK
                def device(dst,src,n,op,rank):
                    nonlocal rank_reads, useful_ticks
                    if timed:
                        if op == 5:
                            clock.value += 10000  # deliberately expensive serial output
                        else:
                            useful_ticks += 100
                            clock.value += 100
                    try:
                        step = var('as_steps').value
                        if op == 5:
                            assert (dst,src,n)==(case,len(lines),ids[len(lines)])
                            lines.append(n)
                        elif op == 6:
                            assert var('vf_depth').value==0 and var('s2_next_dn_armed').value==1
                            var('s2_next_dn_armed').value=0
                            setup(step)
                        elif op == 1:
                            assert (dst,n)==(layout['S2_ACCEPT'],64)
                            states[rank]=(WORD*16).from_buffer_copy(ct.string_at(src,n))
                        elif op == 2:
                            state=states[rank]
                            ptr=lambda i:ct.cast(ct.byref(state,4*i), POINTER)
                            stock.k_accept(ptr(0),(WORD*4)(*targets[rank]),3,ptr(4),ptr(6),ptr(7),ptr(8),ptr(10))
                            if step<2:
                                assert bytes(state)[16:]==observed_accept[step,case,rank]
                            if widths is not None:
                                assert state[10]==widths[step]
                        else:
                            assert op==(3 if step<2 and not timed else 4) and src==layout['S2_ACCEPT']+16 and n==48
                            if fail and step==3 and rank==2:return 0
                            rank_reads+=1
                            ct.memmove(buffer,ct.byref(states[rank],16),n)
                        return 1
                    except Exception as exc:
                        errors.append(exc)
                        return 0

                var('bp_prompt_no').value=case
                for step in range(2):
                    setup(step)
                    ok=lib.run(depth,device)
                    if errors: raise errors[0]
                    assert ok
                ok=lib.s2_finish_reply()
                if errors: raise errors[0]
                assert var('vf_depth').value==depth and var('s2_next_dn_armed').value==0
                tokens, cursor, steps, excess = snapshot(lib)
                assert lines==tokens==ids[:len(lines)] and var('s2_published').value==len(lines)
                if fail:
                    assert not ok and steps==3 and len(lines)<budget
                else:
                    assert ok and len(lines)==budget and rank_reads==steps*4
                    assert cursor==cfg['length']+budget-1+excess
                    if widths is not None:
                        assert sum(widths[:steps-1]) < budget-1 <= sum(widths[:steps])
                    if timed:
                        assert qword("vf_reply_end").value == useful_ticks == clock.value - budget*10000
                        assert 2000 < qword("vf_warm_start").value < useful_ticks
                        if widths:
                            skipped = 0
                            for width in widths:
                                skipped += width
                                if skipped >= min(32, budget//4):
                                    break
                            assert var("vf_skipped").value == skipped
                    results.append(dict(words=len(lines), openings=steps, four_rank_reads=rank_reads, excess=excess))
    return dict(cases=results, serial_clock_exclusion_tested=timed, rejected_partial_openings=2, capture_backed_openings_per_case=2,
                later_widths="stock trace" if schedule else "synthetic",
                later_target_predictions="constructed for control testing", physical_execution=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","nasm","stock_source"):parser.add_argument(name,type=Path)
    parser.add_argument("--schedule",type=Path)
    args=parser.parse_args()
    schedule=json.loads(args.schedule.read_bytes()) if args.schedule else None
    print(json.dumps(check(args.image,args.nasm,args.stock_source,schedule),indent=2))
