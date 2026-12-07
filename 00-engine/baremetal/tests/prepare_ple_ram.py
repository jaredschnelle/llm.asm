"""Make a verified tmpfs copy for the QEMU PLE test without changing model files."""
import argparse
import fcntl
import filecmp
import os
from pathlib import Path
import shutil
import tempfile


PAYLOAD_BYTES = 51_840_267_624
BAR_BYTES = 64 << 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("link", type=Path, help="runner link to create or restore after a host reboot")
    args = parser.parse_args()
    src = args.table.resolve(strict=True)
    ram = Path("/dev/shm")
    directory_fd = os.open(args.link.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # Serialize preparation and publication, including recovery after a reboot.
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        prepare(src, args.link, ram)
    finally:
        os.close(directory_fd)


def prepare(src, link, ram):
    previous = None
    if os.path.lexists(link):
        if link.is_symlink() and not link.exists():
            previous = link.readlink()
        if (previous is None or previous.parent.parent != ram
                or not previous.parent.name.startswith("dhd-ple-") or previous.name != "ngram.bin"):
            raise FileExistsError(link)
    size = src.stat().st_size
    if size != PAYLOAD_BYTES:
        raise ValueError("Unexpected size for the QFN INT8 table used by this test")
    if shutil.disk_usage(ram).free < size + (1 << 30):
        raise OSError("Insufficient /dev/shm space for the table")
    directory = Path(tempfile.mkdtemp(prefix="dhd-ple-", dir=ram))
    target = directory / "ngram.bin"
    try:
        shutil.copyfile(src, target)
        if not filecmp.cmp(src, target, shallow=False):
            raise OSError("RAM copy differs from the source table")
        with target.open("r+b") as table:
            table.truncate(BAR_BYTES)
        target.chmod(0o400)
        if previous is None:
            link.symlink_to(target)
        else:
            # Publish the replacement only after verification. A failed copy leaves
            # the old link in place and can be retried.
            with tempfile.TemporaryDirectory(dir=link.parent) as pending:
                staged = Path(pending) / "table"
                staged.symlink_to(target)
                if not link.is_symlink() or link.readlink() != previous or link.exists():
                    raise FileExistsError(link)
                os.replace(staged, link)
    except BaseException:
        target.unlink(missing_ok=True)
        directory.rmdir()
        raise
    print(f"Verified host-RAM copy: {target}")


if __name__ == "__main__":
    main()
