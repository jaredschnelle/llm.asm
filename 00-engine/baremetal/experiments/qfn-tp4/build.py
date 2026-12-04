"""Assemble the tested QFN guest from its source overlay and local binary inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

here = Path(__file__).resolve().parent
base = here.parent.parent
defines = ("GA10X_PAIR", "GA10X_FOUR", "GA10X_REDUCTION", "GA10X_QFN_W4", "QFN_DN_CONV", "FAST_DEV")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(assets, output):
    manifest = json.loads((here / "inputs.json").read_text())
    for name, expected in manifest["inputs"].items():
        file = assets / name
        if not file.is_file() or file.stat().st_size != expected["bytes"] or digest(file) != expected["sha256"]:
            raise ValueError(f"Missing or different build input: {name}")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        temp = Path(temp)
        (temp / "build").symlink_to(assets, target_is_directory=True)
        efi = temp / "BOOTX64.EFI"
        # NASM resolves the snapshot's overrides before the base engine's includes.
        subprocess.run(["nasm", "-Wall", "-Werror", *(f"-D{d}" for d in defines),
                        f"-I{here / 'firmware'}/", f"-I{base}/", "-f", "bin",
                        str(here / "firmware/loader.asm"), "-o", str(efi)], cwd=temp, check=True)
        actual = digest(efi)
        if actual != manifest["efi_sha256"]:
            raise ValueError(f"EFI differs from the tested image: {actual}")
        os.link(efi, output)
        print(f"{actual}  {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Directory of generated assembly includes, kernels and model fixtures")
    parser.add_argument("output", type=Path, help="New EFI file on the desired output filesystem")
    args = parser.parse_args()
    build(args.assets.resolve(), args.output.resolve())
