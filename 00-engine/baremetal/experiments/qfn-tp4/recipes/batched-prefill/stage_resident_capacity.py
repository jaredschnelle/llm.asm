"""Stage a short RM allocation control on all four cards before compute initialization."""
import argparse
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

from plan_expert_residency import plan
from stage_full_prompt_state import overlay, replace

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
DRIVER = Path("drivers/nvidia_ga10x")


def stage(placement, model_image, output, owner_rank=None):
    layout = plan(model_image)
    totals = layout["expert_bytes_by_rank"]
    boundaries = layout["pool_offsets_by_layer_and_rank_bytes"] + [totals]
    requests = [(max(b[rank]-a[rank] for a,b in zip(boundaries,boundaries[1:])), total)
                for rank,total in enumerate(totals)]
    if owner_rank is not None:
        pools = json.loads((model_image/"reload/verification.json").read_text())["resident_weight_pool_bytes"]
        granularity = 2 << 20
        size = pools[owner_rank]
        requests[owner_rank] = (granularity, ((size + granularity - 1) // granularity) * granularity)
    output.mkdir()
    src, fw = placement/"firmware", output/"firmware"
    overlay(src, fw, {"build","drivers"})
    overlay(src/"drivers", fw/"drivers", {"nvidia_ga10x"})
    overlay(src/DRIVER, fw/DRIVER, {"ga10x_m2.inc","ga10x_pair.inc","ga10x_peer_placement.inc"})
    overlay(src/"build",fw/"build", {"BOOTX64_PEER_MAP.EFI","rc_requests.bin"})
    (fw/"build/rc_requests.bin").write_bytes(b"".join(struct.pack("<QQ",*r) for r in requests))
    shutil.copyfile(HERE.parent/"bar1/ga10x_peer_placement.inc",fw/DRIVER/"ga10x_peer_placement.inc")
    m2 = (src/DRIVER/"ga10x_m2.inc").read_text()
    anchor = "    call peer_backing_controls\n    test eax,eax\n    jz .err6\n"
    (fw/DRIVER/"ga10x_m2.inc").write_text(replace(m2,anchor,anchor+"    jmp .out\n"))
    pair = (src/DRIVER/"ga10x_pair.inc").read_text()
    anchor = "    cmp r14d,GA10X_RANKS\n    jne .fail\n%ifdef GA10X_FOUR"
    ranks = "GA10X_RANKS" if owner_rank is None else "1"
    if owner_rank is not None:
        pair = replace(pair, "cmp dword [ga102_count],GA10X_RANKS", "cmp dword [ga102_count],1")
        pair = replace(pair, "QFN LAYER 0 requires exactly four GA102 devices", "QFN owner requires exactly one GA102 device")
    finished = 15 if owner_rank is None else 1 << owner_rank
    (fw/DRIVER/"ga10x_pair.inc").write_text(replace(pair,anchor,
        f"    cmp r14d,{ranks}\n    jne .fail\n    cmp dword [peer_placement_finished],{finished}\n"
        "    jne .fail\n    say rc_complete\n    jmp .restore\n%ifdef GA10X_FOUR"))
    env = dict(os.environ, PATH=f"{ROOT}/sysroot/usr/bin:"+os.environ["PATH"],
               LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    base = ROOT/"two-card/00-engine/baremetal"
    defines = "GA10X_PAIR GA10X_FOUR GA10X_REDUCTION GA10X_QFN_W4 QFN_DN_CONV FAST_DEV PEER_BACKING_PLACEMENT QFN_RESIDENT_CAPACITY".split()
    if owner_rank is not None:
        defines.append(f"QFN_OWNER_RANK={owner_rank}")
    efi = fw/"build/BOOTX64_PEER_MAP.EFI"
    subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),
                    "-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
    gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
    mib=(gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
    media=replace((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
    subprocess.run(["bash","-s","--",gsp,efi,output/"resident-capacity.iso"],input=media,
                   text=True,cwd=fw,env=env,check=True)
    runner=(placement/"pair_3090.py").read_text()
    a=runner.index("    failures =", runner.index("def check_boot("))
    b=runner.index("def main():",a)
    runner=runner[:a]+'''    if hardware:
        if guest.expect_exact([b"QFN four-rank VRAM capacity check complete", b"PAIR FAILED", b"m0> "]) != 0:
            raise RuntimeError("Four-rank capacity check stopped early")
    else:
        guest.expect_exact(b"QFN LAYER 0 requires exactly four GA102 devices, found 0000000000000000")
    guest.expect_exact(b"m0> ")
    return []

'''+runner[b:]
    # Leave the stock PCI and VFIO ownership checks, both boots, and shutdown in place.
    a=runner.index("    if args.ple_table:\n        print(")
    runner=runner[:a]+'''    if args.gpus:
        from check_resident_capacity import check
        requests = json.loads(Path(__file__).with_name("resident-requests.json").read_text())
        result = check(args.log.read_bytes(), requests)
        args.log.with_suffix(".capacity.json").write_text(json.dumps(result,indent=2)+"\\n")
    print("Completed VRAM allocation control on two boots")


if __name__ == "__main__":
    main()
'''
    runner = replace(runner, "check(args.log.read_bytes(), requests)", f"check(args.log.read_bytes(), requests, {owner_rank!r})")
    if owner_rank is not None:
        runner = replace(runner, "ranks = 4 if args.four else 2", "ranks = 1")
        runner = replace(runner, "QFN four-rank VRAM capacity check complete", "QFN one-card VRAM allocation check complete")
        runner = replace(runner, "QFN LAYER 0 requires exactly four GA102 devices", "QFN owner requires exactly one GA102 device")
    (output/"pair_3090.py").write_text("import json\n"+runner)
    shutil.copyfile(HERE/"check_resident_capacity.py",output/"check_resident_capacity.py")
    (output/"resident-requests.json").write_text(json.dumps(requests)+"\n")
    window=output/"pair-window.sh"
    window.write_text(replace((placement/"pair-window.sh").read_text(),"ga10x-peer-map.iso","resident-capacity.iso"))
    if owner_rank is not None:
        start = "session=$(mktemp"
        select = ('[[ ${1:-} == --dn-conv-b7-first ]] || exit 64\n'
                  + f'gpus=("${{gpus[{owner_rank}]}}")\n')
        window.write_text(replace(window.read_text(), start, select+start))
    window.chmod(0o755)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("placement_image","model_image","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--owner-rank", type=int, choices=range(4), help="Compare a single rank to the Linux VMM allocation policy")
    args=parser.parse_args()
    stage(args.placement_image.resolve(),args.model_image.resolve(),args.output.resolve(), args.owner_rank)
