"""Run consecutive greedy rows after the verified four-token opening."""
from pathlib import Path
import os
import struct
import subprocess
import sys


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}")
    return text.replace(old, new)


def overlay(src, dest, exclude):
    dest.mkdir()
    for entry in src.iterdir():
        if entry.name not in exclude:
            (dest / entry.name).symlink_to(entry)


parent, reference = (Path(x).resolve(strict=True) for x in sys.argv[1:])
out = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
source, fw = parent/"firmware", out/"firmware"
driver = Path("drivers/nvidia_ga10x")
files = ["ga10x_feedback.inc", "ga10x_feedback_dn.inc", "ga10x_continuation.inc", "ga10x_continuation_ops.inc"]
overlay(source, fw, {"drivers", "build"})
overlay(source/"drivers", fw/"drivers", {"nvidia_ga10x"})
overlay(source/driver, fw/driver, set(files))
overlay(source/"build", fw/"build", set())
feedback, dn, ct, ops = [(source/driver/name).read_text() for name in files]
ids = struct.unpack("<8i", reference.read_bytes())
if ids[:2] != (248046, 198) or any(t < 0 or t >= 248320 for t in ids):
    raise ValueError("invalid stock sequence")

# The layer-by-layer comparison packet covers the first single-row step.
# Later steps use the identical kernels and an independent host-side token check.
macros = []
for name, argc in (("hc_check", 3), ("fm_check", 2), ("od_compare", 2)):
    macros += [f"%macro seq_{name} {argc}", "    cmp dword [seq_position],4",
               "    jne %%done", f"    {name} "+",".join(f"%{i+1}" for i in range(argc)),
               "%%done:", "%endmacro"]
    for_text = f"    {name} "
    dn = dn.replace(for_text, f"    seq_{name} ")
    ct = ct.replace(for_text, f"    seq_{name} ")
    ops = ops.replace(for_text, f"    seq_{name} ")
ct = "\n".join(macros)+"\n"+ct
dn = replace(dn, "    cmp dword [fm_desc],0", "    cmp dword [seq_position],4\n    jne .verified\n    cmp dword [fm_desc],0")
ct = replace(ct, "    show32 ct_layer,ebx\n    say ct_layer_pass", """    cmp dword [seq_position],4
    jne .advance
    show32 ct_layer,ebx
    say ct_layer_pass
.advance:""")
ct = replace(ct, "    say ct_pass", "    cmp dword [seq_position],4\n    jne .ok\n    say ct_pass\n.ok:")
ops = replace(ops, "    call ct_expand_kv\n    test eax,eax\n    jz .failed", """    cmp dword [seq_position],4
    jne .cache_ready
    call ct_expand_kv
    test eax,eax
    jz .failed
.cache_ready:""")
if ops.count("mov eax,[dc_accept]") != 3:
    raise ValueError("expected the three sparse kernels' absolute position arguments")
ops = ops.replace("mov eax,[dc_accept]", "mov eax,[seq_position]")
ops = replace(ops, "    show32 ct_head_label,r13d\n    show32 hd_next,ebp", """    cmp ebp,CK_EMB_VOCAB
    jae .failed
    test r13d,r13d
    jnz .agree
    mov [seq_token],ebp
.agree:
    cmp ebp,[seq_token]
    jne .failed
    cmp dword [seq_position],4
    jne .stream
    show32 ct_head_label,r13d
    jmp .print_id
.stream:
    show32 seq_pos_label,[seq_position]
    show32 seq_rank_label,r13d
.print_id:
    show32 hd_next,ebp""")
feedback = replace(feedback, "    mov [dc_history+8],edi\n    mov rax,[rsi]", "    mov rax,[rsi]\n    mov [dc_history+8],edi")
feedback = replace(feedback, "    say dc_input_pass\n    xor edi,edi", """    say dc_input_pass
    mov dword [dc_step],2
    mov dword [dc_accept],4
    mov dword [seq_position],4
.row:
    xor edi,edi""")
feedback = replace(feedback, "    call tr_dn_descriptors\n    mov dword [dc_step],2\n    mov dword [dc_accept],4", "    call tr_dn_descriptors")
feedback = replace(feedback, "    say dc_pass\n    call ct_finish\n    jmp .done", f"""    cmp dword [seq_position],4
    jne .trunk
    say dc_pass
.trunk:
    call ct_finish
    test eax,eax
    jz .failed
    inc dword [seq_position]
    cmp dword [seq_position],{4+len(ids)-1}
    jae .complete
    inc dword [dc_step]
    mov dword [dc_accept],1
    mov edi,[seq_token]
    lea rsi,[dc_history+4]
    call dc_inputs
    test eax,eax
    jz .failed
    jmp .row
.complete:
    say seq_complete
    mov eax,1
    jmp .done""")
feedback += """\nalign 4, db 0
seq_position: dd 4
seq_token: dd 0
seq_pos_label: db "QFN GREEDY position=",0
seq_rank_label: db " rank=",0
seq_complete: db "QFN GREEDY finished live sequence",13,10,0
"""
for name, text in zip(files, (feedback, dn, ct, ops)):
    (fw/driver/name).write_text(text)

# The expected sequence is used by the host serial checker only.
runner = (parent/"pair_3090.py").read_text()
anchor = '                raise RuntimeError(f"Stock continuation failed before {marker!r}")\n'
runner = replace(runner, anchor, anchor + f'''        expected = {ids[2:]!r}
        for position, token in enumerate(expected, start=5):
            for rank in range(4):
                if guest.expect_exact([b"QFN GREEDY position=", b"QFN DECODE FAILED", *failures]) != 0:
                    raise RuntimeError(f"Greedy sequence failed before position {{position}} rank {{rank}}")
                line = guest.readline().strip()
                want = f"{{position:016X}} rank={{rank:016X}} next token={{token:016X}}".encode()
                if line != want:
                    raise RuntimeError(f"Greedy sequence differs: {{line!r}} versus {{want!r}}")
        if guest.expect_exact([b"QFN GREEDY finished live sequence",*failures]) != 0:
            raise RuntimeError("Greedy sequence failed before completion")
''')
(out/"pair_3090.py").write_text(runner)
window = replace((parent/"pair-window.sh").read_text(), "ga10x-continuation.iso", "ga10x-greedy.iso")
(out/"pair-window.sh").write_text(window)
(out/"pair-window.sh").chmod(0o755)
efi = fw/"build/BOOTX64_GREEDY.EFI"
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defs = ("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{x}" for x in defs),"-f","bin","loader.asm","-o",efi],
               cwd=fw,env=env,check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script = replace((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,out/"ga10x-greedy.iso"],input=script,text=True,cwd=fw,env=env,check=True)
