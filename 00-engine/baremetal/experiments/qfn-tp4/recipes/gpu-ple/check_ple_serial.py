"""Select and validate both complete physical boots of the final layer-1 PLE image."""
import argparse
from pathlib import Path


def verify(data, deltanet=False, moe=False, layers=()):
    header = b"M0 EFI x64 / boot-device filesystem"
    boots = data.split(header)[1:]
    if len(boots) < 2:
        raise ValueError("two guest boots required")
    boots = boots[-2:]
    for boot in boots:
        if b"QFN LIVE PLE PASS 4 tokens, 64 lookups, 10240 BF16 words" not in boot:
            raise ValueError("missing CPU checkpoint gather")
        for rank in range(4):
            marker = (f"QFN L1 PLE rank={rank:016X} PASS live projections, gate, residual, "
                      "pending and committed history").encode()
            if boot.count(marker) != 1:
                raise ValueError(f"missing unique rank {rank} comparison")
            if deltanet or moe:
                marker = (f"QFN L1 DN rank={rank:016X} PASS mixer, QKVZ, gates, convolution, "
                          "recurrence, norm and output projection").encode()
                if boot.count(marker) != 1 or b"QFN L1 DN FAILED" in boot:
                    raise ValueError(f"missing clean layer 1 DeltaNet comparison on rank {rank}")
            if moe:
                marker = (f"QFN LAYER 1 rank={rank:016X} PASS attention reduction, MLP mixer, "
                          "disk experts and final residual").encode()
                if boot.count(marker) != 1 or b"QFN LAYER 1 FAILED" in boot:
                    raise ValueError(f"missing verified layer 1 exit on rank {rank}")
        if layers:
            if tuple(layers)==tuple(range(1,48)):
                for checkpoint in (b"QFN TRUNK DISK PASS first and last packets after ExitBootServices",
                                   b"QFN TRUNK PASS 48 layers, four live opening rows, four ranks"):
                    if boot.count(checkpoint)!=1:
                        raise ValueError("missing or duplicated full-trunk result")
            sections = boot.split(b"QFN OPEN layer=")[1:]
            if len(sections) != len(layers):
                raise ValueError("incorrect number of opening layer sections")
            for layer, section in zip(layers, sections):
                if not section.startswith(f"{layer:016X}\r\n".encode()):
                    raise ValueError(f"unexpected layer order at layer {layer}")
                offset = 0
                attention = (("QSA","live mixer, projections, KV, index, causal attention, output")
                             if (layer+1)%4==0 else
                             ("DN","mixer, QKVZ, gates, convolution, recurrence, norm and output projection"))
                for op, detail in (attention,
                                   ("MOE","attention reduction, MLP mixer, disk experts and final residual")):
                    for rank in range(4):
                        marker = f"QFN {op} rank={rank:016X} PASS {detail}".encode()
                        pos = section.find(marker,offset)
                        if pos < 0 or section.count(marker) != 1:
                            raise ValueError(f"missing or reordered {op} on layer {layer}, rank {rank}")
                        offset = pos+len(marker)
                if b"FAILED" in section:
                    raise ValueError(f"guest failure on layer {layer}")
        if (moe or layers) and boot.count(b"QFN EXPERT DISK PASS after ExitBootServices: 49 layers, 4 group CRCs") != 1:
            raise ValueError("missing expert disk CRC check")
        if b"PAIR FAILED" in boot or b"QFN L1 PLE FAILED" in boot:
            raise ValueError("guest failure in the final two boots")
    if b"m0> reboot" not in boots[0] or b"ACPI S5 shutdown" not in boots[1]:
        raise ValueError("missing clean guest reboot or shutdown")
    return header+header.join(boots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--deltanet", action="store_true")
    parser.add_argument("--moe", action="store_true")
    parser.add_argument("--layers", type=int, nargs="+", default=())
    parser.add_argument("--full-trunk", action="store_true")
    args = parser.parse_args()
    result = verify(args.serial.read_bytes(), args.deltanet, args.moe,
                    range(1,48) if args.full_trunk else args.layers)
    with args.destination.open("xb") as output:
        output.write(result)
