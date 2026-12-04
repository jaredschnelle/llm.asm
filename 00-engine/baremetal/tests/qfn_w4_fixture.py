"""Build the layer 0 projection fixture and extract the matching stock SM86 instruction stream."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

STOCK_SHA = "064d0fe86ae0ab7dff91c5c8651211686ae2e5bed73c78faa653cc902a755e8c"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("library", "packed", "golden", "build"):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    with args.library.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != STOCK_SHA:
            raise ValueError("Stock Chevron binary differs from the verified SM86 version")
    manifest = json.loads((args.packed / "manifest.json").read_text())
    chunks = [(args.golden / "embeddings.bin", 4*2560*2, None)]
    for rank in range(4):
        key = f"L00-r{rank}-dn_in"
        mat = manifest["matrices"][key]
        if (mat["rows"], mat["columns"], mat["scale_offset"]) != (4096, 2560, 5242880):
            raise ValueError(f"Unexpected {key} layout")
        chunks.extend([(args.packed / (key+".bin"), 5406720, mat["sha256"]),
                       (args.golden / f"L00-r{rank}-golden.f32", 65536, None)])
    with tempfile.TemporaryDirectory(dir=args.build) as temp:
        work = Path(temp).resolve()
        fixture = work / "qfn_w4_fixture.bin"
        with fixture.open("wb") as out:
            for path, size, digest in chunks:
                data = path.read_bytes()
                if len(data) != size or (digest and hashlib.sha256(data).hexdigest() != digest):
                    raise ValueError(f"Fixture component mismatch: {path}")
                out.write(data)
        cubin = "gemv.sm_86.cubin"
        subprocess.run(["cuobjdump", "-xelf", cubin, args.library.resolve()], cwd=work, check=True)
        sections = subprocess.check_output(["objdump", "-h", "-b", "elf64-little", cubin], cwd=work, text=True)
        names = [field for field in sections.split() if field.startswith(".text.") and "gemv_w4_kernelILi1EE" in field]
        if len(names) != 1:
            raise ValueError("Could not identify the pinned kernel")
        code = work / "qfn_w4.sass"
        subprocess.run(["objcopy","-I","elf64-little","-O","binary","--only-section="+names[0],cubin,code],
                       cwd=work, check=True)
        if code.stat().st_size != 0x2700:
            raise ValueError("Unexpected stock kernel size")
        for output in (fixture, code):
            print(f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output.name}")
            output.replace(args.build / output.name)


if __name__ == "__main__":
    main()
