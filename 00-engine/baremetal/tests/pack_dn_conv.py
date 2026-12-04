"""Package the three-window convolution reference and its pinned Chevron SM86 code."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference","cubin","build"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    sections = subprocess.check_output(["objdump","-h","-b","elf64-little",args.cubin],text=True)
    names = [s for s in sections.split() if s.startswith(".text.") and "11k_dn_conv_dE" in s]
    if len(names) != 1:
        raise ValueError("Expected one deferred convolution kernel")
    with tempfile.TemporaryDirectory(dir=args.build) as tmp:
        root = Path(tmp)
        code = root/"dn_conv.sass"
        subprocess.run(["objcopy","-I","elf64-little","-O","binary","--only-section="+names[0],
                        args.cubin,code],check=True)
        if hashlib.sha256(code.read_bytes()).hexdigest() != "64c91aea4e6635d906f5a40ccf5abff5b3893a2c5fb20c3ba7ea51532f9a6374":
            raise ValueError("Convolution instruction image differs from verified stock Chevron")
        fixture = root/"dn_conv_fixture.bin"
        with fixture.open("xb") as out:
            for rank in range(4):
                for label,length in (("weights",2560*8),("states",28*2560*4)):
                    f = args.reference/f"L00-r{rank}-conv-{label}.bin"
                    data = f.read_bytes()
                    if len(data) != length: raise ValueError(f"Unexpected length for {f}")
                    out.write(data)
        for f in (code,fixture):
            print(hashlib.sha256(f.read_bytes()).hexdigest(),f.name)
            f.replace(args.build/f.name)

if __name__=="__main__":
    main()
