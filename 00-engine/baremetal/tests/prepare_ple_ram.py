"""Make a verified tmpfs copy for the QEMU PLE test without changing model files."""
import argparse
import filecmp
import os
from pathlib import Path
import shutil
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("link", type=Path, help="new path where the test runner will find the RAM image")
    args = parser.parse_args()
    if os.path.lexists(args.link):
        raise FileExistsError(args.link)
    src = args.table.resolve(strict=True)
    size = src.stat().st_size
    if size != 51840267624:
        raise ValueError("Unexpected size for the QFN INT8 table used by this test")
    ram = Path("/dev/shm")
    if shutil.disk_usage(ram).free < size + (1 << 30):
        raise OSError("Insufficient /dev/shm space for the table")
    directory = Path(tempfile.mkdtemp(prefix="dhd-ple-", dir=ram))
    target = directory / "ngram.bin"
    try:
        shutil.copyfile(src, target)
        if not filecmp.cmp(src, target, shallow=False):
            raise OSError("RAM copy differs from the source table")
        with target.open("r+b") as table:
            table.truncate(64 << 30)
        target.chmod(0o400)
        args.link.symlink_to(target)
    except BaseException:
        target.unlink(missing_ok=True)
        directory.rmdir()
        raise
    print(f"Verified host-RAM copy: {target}")


if __name__ == "__main__":
    main()
