"""Bind the four-row DeltaNet forward to the captured prefill state and matched MTP3 trace."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import zlib


HERE = Path(__file__).resolve().parent
HIST, MATRIX = 3 * 2560 * 4, 12 * 128 * 128 * 4
OUTPUTS = (("partial", 4 * 2560 * 4), ("conv-pending", 4 * 2560 * 4), ("rec-pending", 4 * 12 * 258 * 4))


def forward(fw, controls="tw_step"):
    path = fw / "drivers/nvidia_ga10x/ga10x_open_dn.inc"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "3e17a7525e3bcad939acc9533630e2747574af00c39180dfc83b9bfecdb8124e":
        raise ValueError("Unexpected four-row DeltaNet program")
    program = path.read_text().split("od_rank:\n",1)[1].split("; rsi = first rank descriptor",1)[0]
    start = program.index("    ; A new sequence starts")
    end = program.index("    hc_launch gate_sass", start)
    program = program[:start] + f"    qs_upload OD_STEP,[{controls}],8\n" + program[end:]
    program = program.replace("    lea rbp,[od_desc]\n    add rbp,[r14+16]\n","")
    skip = ("od_compare ", "show32 od_prefix,", "say od_pass")
    (fw / "target_dn_forward.inc").write_text("td_forward:\n" + "\n".join(
        line for line in program.split("\n") if not line.strip().startswith(skip)))


@contextmanager
def open_prefill_state(build, descriptor):
    pinned = json.loads((HERE / "target-dn-seeds.json").read_bytes())
    expected_disk = json.loads((HERE / "media-verification.json").read_bytes())["descriptor_sha256"]
    if hashlib.sha256(descriptor.read_bytes()).hexdigest() != expected_disk:
        raise ValueError("Unexpected model disk descriptor for target state")
    extents = [line.split() for line in descriptor.read_text().splitlines() if line.startswith("RW ")]
    matches = [i for i, e in enumerate(extents) if e[2:] == ["FLAT", '"decode-state.bin"', "0"]]
    if len(matches) != 1:
        raise ValueError("Missing decode state extent")
    index = matches[0]
    first = sum(int(e[1]) for e in extents[:index])
    table = (build / "full_prompt_sectors.inc").read_bytes()
    if hashlib.sha256(table).hexdigest() != pinned["table_sha256"]:
        raise ValueError("Unexpected rank order or sectors for prefill state")
    rows = [list(map(int,re.fullmatch(r"dd ([0-9,]+)", line)[1].split(","))) for line in table.decode().splitlines()]
    with descriptor.with_name("decode-state.bin").open("rb") as disk:
        if disk.seek(0,2) != int(extents[index][1])*512:
            raise ValueError("Truncated decode-state extent")
        def read(lba,n):
            if n%512 or not first <= lba <= first+int(extents[index][1])-n//512:
                raise ValueError("Prefill sector outside bound extent")
            disk.seek((lba-first)*512)
            data=disk.read(n)
            if len(data)!=n:raise ValueError("Short prefill state read")
            return data
        yield rows,read


def pack(fw, descriptor, trace, cases):
    from verify_mtp_full_scores import source
    build = fw / "build"
    pinned = json.loads((HERE / "target-dn-seeds.json").read_bytes())
    sectors, refs = [], bytearray()
    with open_prefill_state(build,descriptor) as (rows,read):
        for prompt in range(2):
            case = "rank-"+str(prompt)
            for rank in range(4):
                fields = []
                for field, n, lba in zip(("history","state"), (HIST,MATRIX), rows[prompt*4+rank][3:5]):
                    data = read(lba,n)
                    name = f"l0-r{rank}-{field}.f32"
                    if hashlib.sha256(data).hexdigest() != pinned[case][name]:
                        raise ValueError("Changed prefill seed "+case+"/"+name)
                    if trace and source(trace/case,cases[case]["file_sha256"],f"s0-r{rank}-dn0-{field}-in",n) != data:
                        raise ValueError("MTP3 and archived prefill states disagree on "+case+"/"+name)
                    fields.extend((lba,zlib.crc32(data)))
                sectors.append("dd "+",".join(map(str,fields)))
            for step in range(2):
                for rank in range(4):
                    for field,n in OUTPUTS:
                        if trace:
                            refs.extend(source(trace/case,cases[case]["file_sha256"],f"s{step}-r{rank}-dn0-{field}",n))
                        else:
                            refs.extend(bytes(n))  # The no-device image cannot run a physical comparison.
    (build/"td_refs.bin").write_bytes(refs)
    (build/"td_sectors.inc").write_text("\n".join(sectors)+"\n")
    forward(fw)
    return dict(seed_bytes=8*(HIST+MATRIX), reference_bytes=len(refs),
                reference="matched stock four-row DeltaNet" if trace else "absent-device control",
                compared=[name for name,_ in OUTPUTS], references_sha256=hashlib.sha256(refs).hexdigest())
