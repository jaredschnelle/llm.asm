"""Check Chevron's final draft mixer, last-row carry, and prefill row selection."""
import argparse
import ctypes
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_mtp_residual import H, WIDTHS, checked, idle, same, sha

RECIPES = Path(__file__).resolve().parents[1] / "recipes"
sys.path.insert(0, str(RECIPES / "sparse-boundary"))
ROW = WIDTHS["residual.f32"]
ACT = WIDTHS["x.bf16"]
WEIGHTS = 6894080
SIZES = {"norm": 20480, "down_q": 3440640, "down_scale": 53760, "up_q": 3276800, "up_scale": 102400}
SYMBOLS = {"copy": "10k_copy_rowE", "down": "7k_hcd_sILi1E", "mid": "12k_hc_mid_decE", "up": "5k_hcuILi1E"}
TRUNK_SHA = "d2c481365568f71fbabb5ed64a789afc3cb253b5057b10f749906ae71b4ab2ee"
DRAFT_SHA = "6a0c5706a3cb7163e7a04627a111d272b8845292ed5e88c2dabb06b43a73d2aa"


def bundles(packed, media):
    manifest = json.loads((packed / "manifest.json").read_bytes())
    layout = json.loads((media / "draft-layout.json").read_bytes())
    data = {}
    for name, digest in (("final", TRUNK_SHA), ("mtp-final", DRAFT_SHA)):
        rec = manifest[name]
        same((rec["file"], rec["inject"], rec["sha256"]), (name+".bin", False, digest), name)
        blob = checked(packed / rec["file"], WEIGHTS, digest)
        cursor = 0
        fields = {}
        for key, size in SIZES.items():
            same(rec["parts"][key], [cursor, size], name+" "+key)
            fields[key] = blob[cursor:cursor+size]
            cursor += size
        same(cursor, len(blob), "final mixer bundle length")
        data[name] = fields
    # Resolve the logical sector against the disk descriptor used by the guest.
    field = layout["fields"]["mtp-final.bin"]
    same((field["bytes"], field["sha256"]), (WEIGHTS, DRAFT_SHA), "disk field")
    sector = field["sector"]
    for line in (media / "draft.vmdk").read_text().splitlines():
        if not line.startswith("RW "):
            continue
        _, count, kind, filename, offset = line.split()
        count = int(count)
        if sector >= count:
            sector -= count
            continue
        same((kind, filename), ("FLAT", '"draft-weights.bin"'), "draft disk extent")
        if sector < 0 or sector*512+WEIGHTS > count*512:
            raise ValueError("Final mixer crosses disk extent")
        with (media / "draft-weights.bin").open("rb") as disk:
            disk.seek((sector+int(offset))*512)
            same(disk.read(WEIGHTS), b"".join(data["mtp-final"].values()), "guest disk mixer")
        break
    else:
        raise ValueError("Missing final mixer extent")
    return data


def archived(trunk):
    before = checked(trunk / "opening.f32", 48*4*ROW)[-4*ROW:]
    rows = [checked(trunk / "trace" / f"L48-r{rank}-head-x.bin", 4*ACT) for rank in range(4)]
    for rank, result in enumerate(rows[1:], 1):
        same(result, rows[0], f"rank {rank} archived final mixer")
    if len({rows[0][n*ACT:(n+1)*ACT] for n in range(4)}) != 4:
        raise ValueError("Row selection requires distinct archived outputs")
    return before, rows[0]


def draft_cases(receipt):
    record = json.loads(receipt.read_bytes())
    for m in range(1, 5):
        def fetch(field, size):
            key = f"rows-{m}/{field}.f32"
            digest = record["output_sha256"][key]
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"Missing hash for {key}")
            return checked(receipt.parent / key, size, digest)
        source = fetch("residual", m*ROW)
        same(fetch("chain-last", ROW), source[-ROW:], f"rows {m} chain input")
        yield m, source


@lru_cache(maxsize=65536)
def rounding_interval(bits, kind):
    def value(word):
        if kind == "bf16":
            return struct.unpack("<f", struct.pack("<I", word << 16))[0]
        return struct.unpack("<e", struct.pack("<H", word))[0] * 16
    center = value(bits)
    return ((value(max(0, bits-1))+center)*0.5, (center+value(bits+1))*0.5)


def check_precisions(bf16, xh):
    """Both views must admit the same pre-rounding magnitude after the stock XH clamp."""
    if len(bf16) != len(xh) or not xh or len(xh) % ACT:
        raise ValueError("Invalid short-row activation lengths")
    halves = struct.unpack(f"<{len(xh)//2}H", xh)
    for i, (bits,) in enumerate(struct.iter_unpack("<H", bf16)):
        pos = (i & ~63) | (i & 1) | ((i >> 2) & 14) | ((i & 6) << 3)
        other = halves[pos]
        if (bits & 0x7f80) == 0x7f80 or (other & 0x7c00) == 0x7c00:
            raise ValueError("Nonfinite head input")
        if (bits ^ other) & 0x8000:
            raise ValueError("Inconsistent head input sign")
        lo, hi = rounding_interval(bits & 0x7fff, "bf16")
        flo, fhi = rounding_interval(other & 0x7fff, "xh")
        if min(lo, 2047.) > fhi or min(hi, 2047.) < flo:
            raise ValueError(f"Inconsistent BF16 and FP16 at column {i % H}")


def archived_precisions(trunk):
    for layer in range(48):
        def field(rank, suffix):
            return checked(trunk/"trace"/f"L{layer:02}-r{rank}-mlp-{suffix}.bin", 4*ACT)
        x, xh = field(0, "x"), field(0, "xh")
        check_precisions(x, xh)
        for rank in (1,2,3):
            same(field(rank,"x"), x, "replicated BF16 activation")
            same(field(rank,"xh"), xh, "replicated FP16 activation")
    return 48*4*H


def audit(args):
    weights = bundles(args.packed, args.media)
    source, expected = archived(args.trunk)
    cubin_sha = json.loads((RECIPES/"mtp/score-check.json").read_bytes())["kernels"]["stock"]
    same(sha(args.cubin), cubin_sha, "Chevron cubin")
    sections = [s.split()[1] for s in subprocess.check_output(["objdump","-h",args.cubin],text=True).splitlines()
                if len(s.split()) > 1 and s.split()[1].startswith(".text.")]
    for symbol in SYMBOLS.values():
        same(sum(symbol in s for s in sections), 1, symbol)
    return dict(archive_rows=4, archive_ranks=4, distinct_head_input_words=4*H,
                archived_dual_precision_values=archived_precisions(args.trunk),
                trunk_residual_sha256=hashlib.sha256(source).hexdigest(),
                trunk_head_input_sha256=hashlib.sha256(expected).hexdigest(),
                trunk_mixer_sha256=TRUNK_SHA, draft_disk_mixer_sha256=DRAFT_SHA,
                stock_cubin_sha256=cubin_sha), weights, source, expected


class FinalMixer:
    def __init__(self, cubin):
        from verify_boundary import Device, call
        call("cuInit", 0)
        self.device = dev = Device("0000:81:00.0")
        dev.load(cubin, SYMBOLS)
        for key, capacity in (("r",4*ROW),("part",4*4*10*336*4),("hh",4*320*2),
                              ("rinv",4*4*4),("x",4*ACT+32),("xh",4*ACT+32),("carry",ROW+32)):
            dev.alloc(key, capacity)

    def run(self, source, m):
        from verify_boundary import U
        if m not in range(1,5) or len(source) != m*ROW:
            raise ValueError("Invalid draft mixer shape")
        dev = self.device
        dev.put("r", source)
        nil = U(0)
        steer = ctypes.create_string_buffer(struct.pack("<5Qi4x", 0,0,0,0,0,-1), 48)
        # Exercise both the default selector and each value of the device-side selector.
        for selected in (None, *range(m)):
            i = m-1 if selected is None else selected
            dev.put("carry", b"\xff"*(ROW+32))
            dev.put("selector", struct.pack("<i", i))
            dev.kernel("copy",(20,1),512,"carry","r",nil if selected is None else "selector",m-1)
            same(dev.get("carry",ROW+32), source[i*ROW:(i+1)*ROW]+b"\xff"*32, "stock carry row")

        def mix(count, first):
            residual = U(dev.mem["r"]+first*ROW)
            poison = b"\xff"*(4*ACT+32)
            for key in ("x","xh"):
                dev.put(key, poison)
            dev.kernel("down",(21,10),128,"down_q","down_scale",residual,"part",count,nil,nil)
            dev.kernel("mid",(count,1),512,"part",residual,"hh","rinv",nil,nil,nil,steer)
            dev.kernel("up",(80,1),256,"up_q","up_scale",nil,nil,residual,"norm",nil,
                       "x","xh",count,nil,"hh","rinv")
            values = {}
            for key in ("x","xh"):
                raw = dev.get(key,len(poison))
                same(raw[count*ACT:],poison[count*ACT:],key+" guard")
                values[key] = raw[:count*ACT]
            check_precisions(values["x"], values["xh"])
            return values

        full = mix(m, 0)
        prefill = mix(1, m-1)
        for key in full:
            same(full[key][-ACT:], prefill[key], f"prefill row {m-1} {key}")
        same(dev.get("r",len(source)), source, "final mixer residual")
        return full, prefill


def capture(args, weights, source, expected):
    if args.output.exists():
        raise FileExistsError(args.output)
    receipt_hash = sha(args.receipt)
    cases = list(draft_cases(args.receipt))
    idle()
    mixer = FinalMixer(args.cubin)
    for key, field in weights["final"].items():
        mixer.device.put(key, field)
    for m in range(1,5):
        full, _ = mixer.run(source[:m*ROW], m)
        same(full["x"], expected[:m*ACT], f"stock trunk mixer rows {m}")

    for key, field in weights["mtp-final"].items():
        mixer.device.put(key, field)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp)/"capture"
        dest.mkdir()
        hashes = {}
        for m, residual in cases:
            full, prefill = mixer.run(residual, m)
            folder = dest/f"rows-{m}"
            folder.mkdir()
            for prefix, outputs in (("",full),("prefill-",prefill)):
                for key, filename in (("x","x.bf16"),("xh","xh.f16")):
                    target = folder/(prefix+filename)
                    target.write_bytes(outputs[key])
                    hashes[str(target.relative_to(dest))] = sha(target)
        same(sha(args.receipt), receipt_hash, "source receipt changed during capture")
        record = dict(expert_residual_sha256=receipt_hash, output_sha256=hashes,
                      trunk_archive="bit-identical BF16 on all four ranks", row_counts=[1,2,3,4],
                      draft_validation="stock CUDA on 8c4c", native_guest="pending")
        (dest/"final-mixer.json").write_text(json.dumps(record,indent=2)+"\n")
        dest.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("audit","capture"):
        cmd = sub.add_parser(mode)
        for arg in ("cubin","packed","media","trunk"):
            cmd.add_argument(arg,type=Path)
        if mode=="capture":
            cmd.add_argument("receipt",type=Path)
            cmd.add_argument("output",type=Path)
    args = parser.parse_args()
    info, weights, source, expected = audit(args)
    if args.mode == "audit":
        print(json.dumps(info,indent=2))
    else:
        capture(args,weights,source,expected)
