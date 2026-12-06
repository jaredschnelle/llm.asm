"""Check the assembled single-row router's uploads, launch descriptor and observed endpoints."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import struct

from check_guest_chain_mixer import exercise
from check_guest_draft_head import HOST_CALLS

WRAPPER = """
default rel
section .text
%define ZH_W 0x2100000000
%define ZH_MAP (ZH_W+42598400)
%define CF_X 0x2200000000
%define BJ_GROUPS 0x2028000000
%define FJ_MAP_STRIDE 10264
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp ct_route
""" + HOST_CALLS.replace("submit:\n    mov rsi,rdi", """submit:
    mov eax,[rbx+17*4]
    mov [rdi+0x50],eax
    mov eax,[rbx+20*4]
    mov [rdi+0x54],eax
    mov rsi,rdi""") + """
%include "drivers/nvidia_ga10x/mtp_prefill_chain_router.inc"
fr_weights: incbin "build/fr_weights.bin"
fj_maps: incbin "build/fj_maps.bin"
bp_zeros: dd 0
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""

def check(image,nasm,*,second=False,accepted=False,followup=False):
    if followup and (second or accepted):
        raise ValueError("Select one router stage")
    weights=0x2100000000
    row=0x2200000000
    wrapper=WRAPPER
    rows,tag=1,122
    if accepted or followup:
        if second:
            raise ValueError("The four FFN rows belong to the opening")
        from check_guest_target_dn import image_symbols
        fw=image/"firmware"
        flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
        assert ("S2_FOLLOWUP_ROUTER" if followup else "S2_ACCEPTED_ROUTER") in flags
        names="CT_Q CT_RESULT CT_BYTES ZH_MAP AA_INJ AA_X AA_XH AP_SUM HT_CACHE".split()
        if followup:
            names.append("ZC_SUM")
        addresses=image_symbols(image,{name:name for name in names},flags)
        weights,row=addresses["CT_Q"],addresses["AA_X"]
        end=addresses["CT_RESULT"]+addresses["CT_BYTES"]
        assert end<=addresses["ZH_MAP"]
        slots=max(v[3] for v in struct.iter_unpack("<4i",(fw/"build/pp_layout.bin").read_bytes()))
        live=(("AA_INJ",64),("AA_X",20480),("AA_XH",20480),("AP_SUM",163840),("HT_CACHE",slots*1040))
        if followup:
            live+= (("ZC_SUM",40960),)
        assert all(end<=addresses[name] or addresses[name]+size<=weights for name,size in live)
        entry_name="nx_route" if followup else "s2_route_accepted_rows"
        successor = "s2_accepted_experts" if accepted and "S2_ACCEPTED_EXPERTS" in flags else "0"
        if followup and "S2_FOLLOWUP_EXPERTS" in flags:
            successor = "nx_experts"
        entry, = [line for line in (fw/"drivers/nvidia_ga10x/mtp_prefill_accepted_ffn.inc").read_text().splitlines()
                  if line.startswith(f"chain_router_run {entry_name},") and line.split(",")[3]==successor]
        if successor != "0":
            wrapper = wrapper.replace("fr_weights: incbin", f"{successor}:\n    mov eax,17\n    ret\nfr_weights: incbin")
        wrapper=f"%define AA_X {row}\n"+wrapper.replace("jmp ct_route","jmp "+entry_name)
        wrapper=wrapper.replace("ZH_W 0x2100000000",f"ZH_W {weights}")
        wrapper=wrapper.replace("fr_weights: incbin",entry+"\nfr_weights: incbin")
        rows,tag=(1,237) if followup else (4,202)
    group=0x2028000000
    group_map=(weights+1372800+255)&~255
    partial=(group_map+10264+255)&~255
    result=partial+5*33*32*4*4
    layout={"counter":16,"log":48,"ids":8512,"weights":8688,"shared":8864,"jobs":8896,"jw":15472,"nj":41728}
    refs=Path(__file__).resolve().parents[1]/"mtp"
    weight_pin=json.loads((refs/"router-weights.json").read_bytes())["files"]["MTP-router.bin"]["sha256"]
    code_pin=json.loads((refs/"router-check.json").read_bytes())["harness"]["router_sass_sha256"]
    def digest(raw):
        return hashlib.sha256(raw).hexdigest()
    uploads=[]
    for rank in range(4):
        slots=[key//4 if key%4==rank else -1 for key in range(2565)]
        map_bytes=struct.pack("<2565i",*slots)+bytes(4)
        uploads.append([(weights,1372800,weight_pin),(group_map,len(map_bytes),digest(map_bytes)),
                        (result,41748,digest(bytes([0xa5])*41748)),(result+16,4,digest(bytes(4)))])
    def launch(rank,slot,desc):
        code,size,regs,shared=struct.unpack_from("<QIII",desc,0x30)
        assert (regs,shared)==(64,36864)
        assert digest(ctypes.string_at(code,size))==code_pin
        assert struct.unpack_from("<6I",desc)==(512,1,1,9,5,1),desc[:24].hex()
        assert (struct.unpack_from("<I",desc,0x50)[0]>>18)&63==17,(rank,desc[0x40:0x58].hex())
        assert (struct.unpack_from("<I",desc,0x54)[0]>>17)&63==17,(rank,desc[0x40:0x58].hex())
        ptrs={0x160:weights,0x168:weights+528*2560,0x170:row,0x180:partial,0x1b0:0,
              0x1b8:group_map,0x1c0:group,0x1c8:0,0x1d0:0}
        for arg,name in ((0x188,"counter"),(0x190,"log"),(0x198,"ids"),(0x1a0,"weights"),(0x1a8,"shared"),
                         (0x1e0,"jobs"),(0x1e8,"jw"),(0x1f0,"nj")):
            ptrs[arg]=result+layout[name]
        for offset,expected in ptrs.items():
            actual,=struct.unpack_from("<Q",desc,offset)
            assert actual==expected,(rank,hex(offset),hex(actual),hex(expected))
        assert struct.unpack_from("<I",desc,0x178)[0]==rows
        assert struct.unpack_from("<I",desc,0x1d8)[0]==641+(rank==0)
    if second:
        wrapper="%define S2_VERIFY_ROUTER 1\n"+wrapper.replace("jmp ct_route","jmp c2_router")
    success = 17 if (accepted or followup) and successor != "0" else 1
    return exercise(image,nasm,wrapper,uploads,1,[{tag:(result,41748)}]*4,launch,second,success=success)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("nasm",type=Path)
    parser.add_argument("--second",action="store_true")
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.nasm.resolve(),second=args.second)[1]))
