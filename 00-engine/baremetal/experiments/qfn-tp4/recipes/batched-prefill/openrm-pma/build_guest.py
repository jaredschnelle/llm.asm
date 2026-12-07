"""Stage the freestanding OpenRM objects used by the resident inference guest."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_probe import build_module


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("openrm",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("pool_bytes",nargs=4,type=int)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        build_module(args.openrm.resolve(), None, args.pool_bytes, directory)
        for name in ("pma-text.bin", "pma-data.bin", "pma-symbols.inc", "pma-pe.inc"):
            shutil.copyfile(directory/name,args.output/name)
