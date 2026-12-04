"""Index the stock four-row residual dump and compare the completed UEFI layer-0 reference."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def inspect(dump, layer_zero):
    rows, width, layers = 4, 10240, 48
    slab = rows * width * 4
    data = dump.read_bytes()
    expected = layer_zero.read_bytes()
    if len(data) != slab*layers or len(expected) != slab:
        raise ValueError("unexpected residual shape")
    digests = [hashlib.sha256(data[i:i+slab]).hexdigest() for i in range(0,len(data),slab)]
    if len(set(digests)) != layers:
        raise ValueError("duplicate residual layer in the stock dump")
    words = struct.Struct(f"<{rows*width}I")
    samples = []
    count = 0
    for i,(got,want) in enumerate(zip(words.unpack_from(data),words.unpack(expected))):
        if got != want:
            count += 1
            if len(samples) < 4:
                samples.append({"row":i//width,"column":i%width,"stock":hex(got),"uefi_reference":hex(want)})
    print(json.dumps({"shape":[layers,rows,width],"sha256":hashlib.sha256(data).hexdigest(),
                      "layer_sha256":digests,"layer_0_mismatched_words":count,"first_differences":samples},indent=2))
    return int(count != 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump",type=Path)
    parser.add_argument("layer_zero",type=Path)
    args = parser.parse_args()
    raise SystemExit(inspect(args.dump,args.layer_zero))
