"""Prepare the stock four-row layer-zero expert block and its output comparisons."""
import hashlib

from verify_mtp_full_scores import source

ROWS = 4
RESIDUAL = ROWS*10240*4
IDS = ROWS*10*4
PARTIAL = ROWS*2560*4
PINS = {
    "experts_gu.sass":"1b9c25c573f4e095cd19661f174ac13ce9f2f2af5b0312e88c4fab505fd381f1",
    "decode_dn32.sass":"38e581f54b72f10957ccf9585b90e9670fc8916e795f700a5bdc97c564b1fdc4",
    "expert_router.sass":"316114fd7ce68e63086de89611e389b50b06d095fa7919f70cc13441aad3c512",
}


def forward(fw, resident_experts=False):
    build = fw/"build"
    for name, digest in PINS.items():
        if hashlib.sha256((build/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected layer-zero expert kernel "+name)
    code = (fw/"drivers/nvidia_ga10x/ga10x_open_moe.inc").read_bytes()
    if hashlib.sha256(code).hexdigest() != "9b3164f006f16b35aae1d56c51bcc986576775c6e918b5761f8ee1fbc08a787b":
        raise ValueError("Unexpected four-row layer-zero mixer and router program")
    program = code.decode().split("fm_layer:\n",1)[1].split("fm_layer_label:",1)[0]
    # Eliminate both legacy reference cursors and their unrelated opening probes.
    stop = "fm_check FFN_SAVED_Y,SUM_STRIDE"
    for _ in range(2):
        start = program.index("    imul eax,r12d,FM_RANK_BYTES")
        end = program.index(stop,start) + len(stop)
        program = program[:start]+program[end:]
    program = "\n".join(line for line in program.split("\n")
                        if not line.strip().startswith(("fm_check ","hc_check ","show32 fm_rank,","say fm_pass")))
    program = program.replace("call fm_load_jobs","call tm_jobs").replace("call xp_dispatch","call tm_experts")
    anchor = "    call exit_flush\n    test eax,eax\n    jz .failed"
    if program.count(anchor)!=1:raise ValueError("Missing layer-zero residual flush")
    program = program.replace(anchor,anchor+"\n    call tm_verify\n    test eax,eax\n    jz .failed")
    router = (fw/"drivers/nvidia_ga10x/ga10x_expert_router.inc").read_bytes()
    if hashlib.sha256(router).hexdigest() != "e12a4d411d2cf61dba34f319aa952fabc349a5ad4b30b935ac2998541363a9ce":
        raise ValueError("Unexpected four-row router launch")
    launch = router.decode().split("rt_dispatch:\n",1)[1].split("ga10x_expert_router:",1)[0]
    # Reuse the streamed batch expert arena, keeping post-prefill carry intact.
    if resident_experts:
        call = "    call tm_jobs\n    test eax,eax\n    jz .failed\n"
        if program.count(call) != 1 or program.count("    call rt_dispatch") != 1:
            raise ValueError("Unexpected target expert dispatch")
        program = program.replace(call, "").replace("    call rt_dispatch",
            "    mov edi,r12d\n    mov esi,r13d\n    call re_layer_base\n    test rax,rax\n"
            "    jz .failed\n    mov r15,rax\n    call rt_dispatch")
        launch = launch.replace("rec_ptr 0x1c0,RT_GROUPS","rec_ptr 0x1c0,r15")
    else:
        launch = launch.replace("rec_ptr 0x1c0,RT_GROUPS","rec_ptr 0x1c0,BJ_GROUPS")
    program = program.replace("call rt_dispatch","call tm_router")
    (fw/"target_layer0_forward.inc").write_text("tm_layer:\n"+program+"tm_router:\n"+launch)


def install(fw, trace, cases):
    forward(fw)
    build = fw/"build"
    refs = pack_references(trace,cases,0)
    (build/"tm_refs.bin").write_bytes(refs)
    return dict(reference="matched stock MTP3" if trace else "absent-device control",
                reference_bytes=len(refs), reference_sha256=hashlib.sha256(refs).hexdigest(),
                comparison="post-flush residual before layer-one PLE", expert_down="DN32 one warp",rows=4)


def pack_references(trace, cases, layer):
    refs = bytearray()
    for case in ("rank-0","rank-1"):
        for step in range(2):
            if trace is None:
                refs.extend(bytes(RESIDUAL+IDS+4*PARTIAL))
                continue
            def read(rank, field, size):
                return source(trace/case,cases[case]["file_sha256"],f"s{step}-r{rank}-layer{layer}-{field}",size)
            for field,n in (("exit",RESIDUAL),("route",IDS)):
                data=read(0,field,n)
                if any(read(rank,field,n)!=data for rank in (1,2,3)):
                    raise ValueError(f"Layer {layer} replicas disagree on {field}")
                refs.extend(data)
            for rank in range(4):
                refs.extend(read(rank,"partial",PARTIAL))
    return bytes(refs)
