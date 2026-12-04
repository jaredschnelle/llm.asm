"""Build the descriptor-driven four-token DeltaNet opening on DHD."""
from pathlib import Path
import hashlib
import os
import struct
import subprocess
import sys


parent, run, hyper = (Path(arg).resolve(strict=True) for arg in sys.argv[1:4])
sparse = Path(sys.argv[4]).resolve(strict=True) if len(sys.argv)>4 else None
here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
src = parent / "firmware"
fw = here / "firmware"
driver = Path("drivers/nvidia_ga10x")
build = fw / "build"
dn_layers = (1, 2)
layers = (1, 2, 3) if sparse else dn_layers


def overlay(source, dest, skip):
    dest.mkdir()
    for p in source.iterdir():
        if p.name not in skip:
            (dest / p.name).symlink_to(p)


def replace_once(code, before, after):
    if code.count(before) != 1:
        raise ValueError(before)
    return code.replace(before, after)


def read(path, size):
    data = path.read_bytes()
    if len(data) != size:
        raise ValueError(f"{path}: expected {size} bytes, got {len(data)}")
    return data


overlay(src, fw, {"loader.asm", "drivers", "build"})
overlay(src/"drivers", fw/"drivers", {"nvidia_ga10x"})
names = ("ga10x_open_dn.inc", "ga10x_open_moe.inc")
overlay(src/driver, fw/driver, {*names, "ga10x_pair.inc", *(["ga10x_hc_input.inc"] if sparse else [])})
for name in names:
    (fw/driver/name).symlink_to(here/name)
data_files = ("od_mixer", "od_weights", "od_oracles", "fm_mixer", "fm_router", "fm_maps", "fm_ref")
overlay(src/"build", build, {*(name+".bin" for name in data_files), "od_desc.inc", "fm_desc.inc"})
buffers = {name: bytearray() for name in data_files}
loader = (src/"loader.asm").read_text()
(fw/"loader.asm").write_text(replace_once(loader, "    mov esi,4\n    call od_load_matrices",
                                           "    mov esi,open_rank_count\n    call od_load_matrices"))
guard = "\n    test eax,eax\n    jz .fail\n"
pair = (src/driver/"ga10x_pair.inc").read_text()
if sparse:
    pair = "%define QFN_OPEN_SPARSE 1\n"+pair+'\n%include "drivers/nvidia_ga10x/ga10x_open_sparse.inc"\n'
    (fw/driver/"ga10x_open_sparse.inc").symlink_to(here/"ga10x_open_sparse.inc")
    hc = (src/driver/"ga10x_hc_input.inc").read_text()
    head = "hc_decode_window:\n    push rbx\n    push r12\n"
    hc = replace_once(hc,head,head.replace("hc_decode_window:","hc_decode_mixer:"))
    anchor = "    hc_launch out_w4_code,out_w4_end,60,4096,QFN_N/16,1,HC_W4_THREADS,0x484304"
    hc = replace_once(hc,anchor,".done:\n    pop r12\n    pop rbx\n    ret\n\n"+head+
                      "    call hc_decode_mixer\n    test eax,eax\n    jz .done\n"+anchor)
    (fw/driver/"ga10x_hc_input.inc").write_text(hc)
(fw/driver/"ga10x_pair.inc").write_text(replace_once(pair, "    call od_layer1"+guard+"    call fm_layer1",
                                                      "    call opening_dn_layers"))

od = [f"open_rank_count equ {4*len(dn_layers)}",f"fm_rank_count equ {4*len(layers)}",
      "align 8, db 0", "od_desc:"]
fm = ["align 8, db 0", "fm_desc:"]
small_weights = (("weight-ab",163840),("weight-conv",20480),("weight-A",48),
                 ("weight-dt",48),("weight-norm",256))
dn_checks = (("attn-x",20480),("attn-xh",20480),("attn-inj",64),("dn-proj",65536),
             ("dn-ab",384),("dn-conv",40960),("dn-recurrent",24576),
             ("dn-normalized",12288),("dn-part",40960))
moe_checks = (("attn-sum",40960),("mlp-r",163840),("mlp-inj",64),("mlp-x",20480),
              ("mlp-xh",20480),("expert-ids",160),("expert-weights",160),
              ("expert-shared",16),("job-count",4),("expert-part",40960),("expert-sum",40960))
residuals = read(run/"opening.f32", 48*163840)
for index, layer in enumerate(layers):
    prefix = f"L{layer:02d}"
    entry = f"fm_desc_{layer}"
    start = {key:len(value) for key,value in buffers.items()}
    fm.append(f"{entry}: dq {layer}")
    for name in ("fm_mixer", "fm_router", "fm_maps", "fm_ref"):
        fm.append(f"    dq {name}+{start[name]}-{entry}")
    fm.append(f"    dq od_desc+{4*index}*OD_DESC_BYTES-{entry}" if layer in dn_layers else "    dq 0")
    if layer in dn_layers:
        buffers["od_mixer"] += read(hyper/f"{prefix}-attn.bin",6894080)
    buffers["fm_mixer"] += read(hyper/f"{prefix}-mlp.bin",6894080)
    buffers["fm_router"] += read(run/"trace"/f"{prefix}-r0-router-q.bin",528*2560)
    buffers["fm_router"] += read(run/"trace"/f"{prefix}-r0-router-s.bin",528*2560//64)
    assignments = [0]*2565
    for rank in range(4):
        stem = f"{prefix}-r{rank}-"

        def field(name, size):
            return read(run/"trace"/(stem+name+".bin"), size)

        if layer in dn_layers:
            od.append(f"    dq od_mix+{start['od_mixer']}-od_desc, "
                      f"od_weights+{len(buffers['od_weights'])}-od_desc, "
                      f"od_oracles+{len(buffers['od_oracles'])}-od_desc, OD_STATE+{index}*0x200000")
            for label, size in small_weights:
                buffers["od_weights"] += field(label,size)
            for label, expected in (("step",1),("accepted",0)):
                scalar = field(label,4)
                if int.from_bytes(scalar,"little") != expected:
                    raise ValueError(stem+label)
                buffers["od_weights"] += scalar
            for matrix,n,k in (("dn_in",4096,2560),("dn_out",2560,1536)):
                for kind,size in (("q",n*k//2),("s",n*k//64)):
                    name = f"tp4/{stem}{matrix}.bin/{kind}"
                    key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],"little")
                    od.append(f"    dq 0x{key:016x}, {size}, 0")
            for label,size in dn_checks:
                buffers["od_oracles"] += field(label,size)
        raw = field("group-map",2565*4)
        slots = sorted((slot,g) for g,slot in enumerate(struct.unpack("<2565i",raw)) if slot>=0)
        if not 0<len(slots)<=642 or any(i!=slot for i,(slot,g) in enumerate(slots)):
            raise ValueError(stem+"group-map placement")
        for _,g in slots:
            assignments[g] += 1
        keys = [g for _,g in slots]+[-1]*(642-len(slots))
        buffers["fm_maps"] += struct.pack("<I",len(slots))+raw+struct.pack("<642i",*keys)
        for label,size in moe_checks:
            buffers["fm_ref"] += field(label,size)
        buffers["fm_ref"] += residuals[layer*163840:(layer+1)*163840]
    if any(n!=1 for n in assignments):
        raise ValueError(f"{prefix} expert placement must cover each group exactly once")
od.extend(("times -(($-od_desc)!=open_rank_count*OD_DESC_BYTES) db 0",
           "%if OD_STLEN > 0x200000 || OD_STATE+0x200000+OD_STLEN > XP_TLS",
           '%error "opening layer state allocations overlap"', "%endif"))
fm.extend(("fm_desc_end:", "times -(($-fm_desc)!=fm_rank_count/4*FM_LAYER_BYTES) db 0"))
for name, data in buffers.items():
    (build/(name+".bin")).write_bytes(data)
for name, lines in (("od_desc",od),("fm_desc",fm)):
    (build/(name+".inc")).write_text("\n".join(lines)+"\n")
if sparse:
    from stage_sparse_data import stage_sparse_data
    stage_sparse_data(build,sparse,run,hyper)

runner = (parent/"pair_3090.py").read_text()
first = runner.index('        for rank in range(4):\n            marker = f"QFN L1 DN rank=')
last = runner.index('    if guest.expect_exact([b"m0> "', first)
checks = runner[first:last].replace("QFN L1 DN", "QFN DN").replace("QFN LAYER 1", "QFN MOE")
if sparse:
    cut = checks.index('        for rank in range(4):',1)
    dn_checks = checks[:cut]
    sparse_check = ('            for rank in range(4):\n'
                    '                mark=f"QFN QSA rank={rank:016X} PASS live mixer, projections, KV, index, causal attention, output".encode()\n'
                    '                if guest.expect_exact([mark,b"QFN QSA FAILED",*failures]) != 0:\n'
                    '                    raise RuntimeError(f"Opening sparse attention failed on rank {rank}")\n')
    checks = ('        if layer == 3:\n'+sparse_check+'        else:\n'
              +''.join('    '+line for line in dn_checks.splitlines(keepends=True))+checks[cut:])
runner = (runner[:first]+f"        for layer in {layers!r}:\n"
          +'            guest.expect_exact(f"QFN OPEN layer={layer:016X}".encode())\n'
          +"".join("    "+line for line in checks.splitlines(keepends=True))+runner[last:])
(here/"pair_3090.py").write_text(runner)
iso = here/"ga10x-opening-layers.iso"
(here/"pair-window.sh").write_text(replace_once((parent/"pair-window.sh").read_text(),
                                                "ga10x-open-moe.iso",iso.name))
env = dict(os.environ,PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
efi = build/"BOOTX64_OPEN_LAYERS.EFI"
defines = ("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),
                "-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script = replace_once((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,iso],input=script,text=True,cwd=fw,env=env,check=True)
