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


def check(image, capture, nasm):
    build = image/"firmware/build"
    flags = json.loads((build/"s2_target_flags.json").read_bytes())
    names = "AD_HEADS HT_CACHE AP_SUM AA_QY HC_ROW MD_BOUNDS MD_WARP S2_SCORE_ROW S2_SCORE_SPLIT S2_SCORE_PART ZH_MAP".split()
    addr = image_symbols(image, {name:name for name in names}, flags)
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
    traces, stats = [], []
    for case in range(2):
        counts, uploads, capacities = [], [], []
        for rank in range(4):
            prefix = capture/f"rank-{case}"/f"s0-r{rank}-p0-score-layout"
            count = struct.unpack("<7i",prefix.read_bytes())[2]
            geometry = layouts[4*case+rank]
            table = tile_bounds(geometry[:3],length,4,count,geometry[3])
            uploads.append([(addr["MD_BOUNDS"],512,hashlib.sha256(table).hexdigest())])
            counts.append(count)
            capacities.append(geometry[3])

        def launch(rank, slot, packet):
            check_launch(addr,counts[rank],slot,packet,addr["AD_HEADS"],addr["HT_CACHE"],capacities[rank])

        trace, checked = exercise(image,nasm,f"%define SCORE_CASE {case}\n"+wrapper,uploads,
                                  [2+int(c>1) for c in counts],[{194:(addr["S2_SCORE_PART"],PARTIAL_BYTES)}]*4,launch)
        traces.append(trace)
        stats.append(dict(checked,splits=counts,capacities=capacities))
    return traces, stats
