"""Bind the layer-one PLE guest to the archived prefill and four-row stock trace."""
import hashlib
import zlib

from target_dn_references import open_prefill_state

ROW = 10240*4
FIELDS = (("exit",4*ROW),("pending",4*ROW),("history",9*ROW))
HISTORY = {
    "rank-0":"6ab1923cc0cb2722dab00c922c3fd8625fd6e5a2e03107ef3185e1508ba25baa",
    "rank-1":"345089499fbe0180b7e0d08e0297e68bf931016480e8f4d790b2d86c11aa9900",
}
KERNELS = {
    "w4h.sass":"ce14cbc1c6e27626c49be5597e1098eec1f4fcf56a9fa10f49a8400a6e2f58b6",
    "ple_pack.sass":"0c2184f2935939ef031d55b94b014490df94981f52742cfb4a28c9842895566a",
    "ple_gate.sass":"e2fc1f14e63fb6400343d61b4944bf0833b49713a2169ae287b73dcb9d761e4b",
    "ple_conv.sass":"241beb936945e29311147af83ad67d0b9b975fbb2790e655a1ea494e06f9bb27",
    "ple_weights.bin":"bad1cb8560845d4c9860a7af0b6ea1361a08d8e3a60074666683dd03adda0753",
}


def forward(fw):
    build=fw/"build"
    for name,digest in KERNELS.items():
        if hashlib.sha256((build/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Unexpected layer-one PLE input "+name)
    driver=(fw/"drivers/nvidia_ga10x/ga10x_live_ple.inc").read_bytes()
    if hashlib.sha256(driver).hexdigest()!="8bdbaa236adb9c6b75c962c8b3945aeafdfc81b3cc365605b79227f47951c1f9":
        raise ValueError("Unexpected four-row PLE dispatch")
    body=driver.decode().split("lp_dispatch:\n",1)[1].split("ga10x_live_ple:",1)[0]
    (fw/"target_ple_forward.inc").write_text("tp_forward:\n"+"\n".join(
        line for line in body.split("\n") if not line.strip().startswith("hc_check ")))


def install(fw,descriptor,trace,cases):
    from verify_mtp_full_scores import source
    forward(fw)
    build=fw/"build"
    sectors=[]; refs=bytearray()
    with open_prefill_state(build,descriptor) as (rows,read):
        for prompt,case in enumerate(("rank-0","rank-1")):
            for rank in range(4):
                sector=rows[4*prompt+rank][2]
                seed=read(sector,9*ROW)
                if hashlib.sha256(seed).hexdigest()!=HISTORY[case]:
                    raise ValueError(f"Wrong prefill PLE history for {case} rank {rank}")
                if trace and source(trace/case,cases[case]["file_sha256"],f"s0-r{rank}-ple1-seed",9*ROW)!=seed:
                    raise ValueError("Stock four-row PLE entry differs from the archived seed")
                sectors.append(f"dd {sector},{zlib.crc32(seed)}")
            for step in range(2):
                for field,n in FIELDS:
                    if trace:
                        replicas=[source(trace/case,cases[case]["file_sha256"],f"s{step}-r{r}-ple1-{field}",n) for r in range(4)]
                        if any(raw!=replicas[0] for raw in replicas[1:]):
                            raise ValueError("PLE ranks disagree on "+field)
                        refs.extend(replicas[0])
                    else:
                        refs.extend(bytes(n))
    (build/"tp_sectors.inc").write_text("\n".join(sectors)+"\n")
    (build/"tp_refs.bin").write_bytes(refs)
    return dict(reference="matched stock four-row PLE" if trace else "absent-device control",
                seed_bytes=8*9*ROW,reference_bytes=len(refs),reference_sha256=hashlib.sha256(refs).hexdigest())
