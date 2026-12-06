"""Check the assembled post-acceptance scorer against the captured split and cache geometry."""
import hashlib
import json
import struct

from check_guest_chain_mixer import exercise
from check_guest_draft_head import HOST_CALLS
from check_guest_target_dn import image_symbols
from check_guest_target_score import check_launch, score_storage
from prefill_target_score import PARTIAL_BYTES
from verify_mtp_dense_scores import tile_bounds


def check(image, capture, nasm, *, followup=False, last=False, opening_offsets=(0, 0)):
    build = image/"firmware/build"
    flags = json.loads((build/"s2_target_flags.json").read_bytes())
    names = "AD_HEADS HT_CACHE AP_SUM AA_QY HC_ROW MD_BOUNDS MD_WARP S2_SCORE_ROW S2_SCORE_SPLIT S2_SCORE_PART ZH_MAP".split()
    fields = {name:name for name in names}
    assert not last or (followup and "S2_LAST_PROPOSAL" in flags)
    if followup:
        assert "S2_FOLLOWUP_SCORE" in flags
        fields["window_offset"]="s2_followup_position - image"
    addr = image_symbols(image, fields, flags)
    if followup:
        with (build/"BOOTX64_BATCH.EFI").open("rb") as exe:
            exe.seek(addr.pop("window_offset"))
            assert struct.unpack("<2i",exe.read(8))==(0,1)
    rows=1 if followup else 4
    tag=229 if followup else 194
    scratch = (addr["MD_BOUNDS"], addr["S2_SCORE_PART"] + PARTIAL_BYTES)
    assert scratch[1] <= addr["ZH_MAP"]
    layouts = list(struct.iter_unpack("<4i", (build/"pp_layout.bin").read_bytes()))
    assert len(layouts) == 8
    for name, size in (("AD_HEADS",4*28*1024), ("HT_CACHE",max(l[3] for l in layouts)*1040),
                       ("AP_SUM",4*addr["HC_ROW"]), ("AA_QY",4*16384)):
        assert addr[name]+size <= scratch[0] or addr[name] >= scratch[1]
    length = json.loads((image/"reload/verification.json").read_bytes())["length"]
    constants = "".join(f"%define {k} {v}\n" for k,v in addr.items())
    wrapper = constants + """default rel
%define MS_CPU_SIMULATION 1
section .text
%include "build/mtp_dense_launch.inc"
%include "drivers/nvidia_ga10x/dense_score_dispatch.inc"
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_score_accepted_rows
""" + HOST_CALLS + """
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_score.inc"
%include "drivers/nvidia_ga10x/dense_tile_bounds.inc"
section .data
pp_layout: incbin "build/pp_layout.bin"
bp_prompt_no: dd SCORE_CASE
s2_score_window: dd PW_LENGTH,4
md_bounds_cpu: times 512 db 0
section .text
""" + score_storage()
    if followup:
        wrapper="%define S2_FOLLOWUP_SCORE 1\n"+wrapper.replace("jmp s2_score_accepted_rows","jmp s2_score_followup")
        wrapper=wrapper.replace("s2_score_window: dd","s2_followup_position: dd LIVE_POSITION,1\ns2_score_window: dd")
    if "S2_ACCEPT_STREAM" in flags:
        wrapper = "%define S2_ACCEPT_STREAM 1\n" + wrapper
        wrapper += "\nsection .data\ns2_draft_window: dd LIVE_POSITION,4\n"
    else:
        assert opening_offsets == (0, 0)
    proposal=2 if last else int(followup)
    if followup and "S2_LAST_PROPOSAL" in flags:
        wrapper="%define S2_LAST_PROPOSAL 1\n"+wrapper.replace("bp_prompt_no: dd SCORE_CASE",f"nx_last_active: db {int(last)}\nalign 4,db 0\nbp_prompt_no: dd SCORE_CASE")
    traces, stats = [], []
    for case in range(2):
        counts, uploads, capacities, visible = [], [], [], []
        folder=capture/f"rank-{case}"
        position=struct.unpack("<i",(folder/f"s0-r0-p{proposal}-pos").read_bytes())[0] if followup else length + opening_offsets[case]
        for rank in range(4):
            prefix = folder/f"s0-r{rank}-p{proposal}-score-layout"
            if followup:
                assert (folder/f"s0-r{rank}-p{proposal}-pos").read_bytes()==struct.pack("<i",position)
            count = struct.unpack("<7i",prefix.read_bytes())[2]
            geometry = layouts[4*case+rank]
            table = tile_bounds(geometry[:3],position,rows,count,geometry[3])
            uploads.append([(addr["MD_BOUNDS"],512,hashlib.sha256(table).hexdigest())])
            keys=struct.unpack_from("<i",table)[0]
            assert keys==sum(geometry[1]<=p%geometry[0]<geometry[1]+geometry[2] for p in range(position+1))
            visible.append(keys)
            counts.append(count)
            capacities.append(geometry[3])

        def launch(rank, slot, packet):
            check_launch(addr,counts[rank],slot,packet,addr["AD_HEADS"],addr["HT_CACHE"],capacities[rank],rows=rows)

        trace, checked = exercise(image,nasm,f"%define SCORE_CASE {case}\n%define LIVE_POSITION {position}\n"+wrapper,uploads,
                                  [2+int(c>1) for c in counts],[{tag:(addr["S2_SCORE_PART"],rows*(PARTIAL_BYTES//4))}]*4,launch)
        traces.append(trace)
        result=dict(checked,splits=counts,capacities=capacities)
        assert sum(visible)==position+1
        if followup:
            result.update(live_position=position,visible_keys=visible)
        stats.append(result)
    return traces, stats
