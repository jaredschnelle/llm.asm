"""Check the opening QFN model operations on four GPUs or boot the no-device control."""
import argparse
import math
from pathlib import Path
import re
import shutil
import tempfile

from pexpect import EOF
from pexpect.popen_spawn import PopenSpawn


# NV0000_P2P_CAPS_STATUS_* from the pinned R610 ctrl0000system.h
PCIE_STATUS = ("OK", "chipset unsupported", "GPU unsupported",
               "I/O topology unsupported", "disabled by registry", "unsupported")


def read_peer_caps(guest, slot):
    pattern = (f"PAIR R610 PCIe caps BDF={slot << 3:016X} ".encode()
               + rb"read=([0-9A-F]{16}) write=([0-9A-F]{16})\r?\n")
    if guest.expect([pattern, b"PAIR FAILED", b"PAIR PCIe capability query failed", b"m0> "]) != 0:
        raise RuntimeError(f"Missing or invalid R610 capability report for slot {slot}")
    result = tuple(int(value, 16) for value in guest.match.groups())
    if any(value >= len(PCIE_STATUS) for value in result):
        raise RuntimeError(f"Unknown R610 PCIe status {result}")
    return result


def read_timing(guest):
    def line(pattern):
        if guest.expect([pattern, b"PAIR FAILED", b"m0> "]) != 0:
            raise RuntimeError("Incomplete four-card timing run")
        return guest.match.groups()

    cycles, ticks = (int(x, 16) for x in line(
        rb"FOUR calibration cycles=([0-9A-F]{16}) pm_ticks=([0-9A-F]{16})\r?\n"))
    if cycles == 0 or ticks < 178978:
        raise RuntimeError("Invalid ACPI timer calibration")
    hz = cycles * 3579545 / ticks
    for src in range(4):
        for dst in range(4):
            if src == dst:
                continue
            edge = src * 4 + dst
            for size, count in ((64, 101), (1 << 20, 5)):
                prefix = f"FOUR timing edge={edge:016X} bytes={size:016X} cycles=".encode()
                raw, = line(prefix + rb"((?: [0-9A-F]{16})+)\r?\n")
                samples = sorted(int(x, 16) for x in raw.split())
                if len(samples) != count or samples[0] == 0:
                    raise RuntimeError(f"Invalid sample set for {src}->{dst}, {size} bytes")
                median = samples[count // 2]
                if size == 64:
                    percentiles = [samples[math.ceil(p * count) - 1] * 1e6 / hz for p in (.50, .95, .99)]
                    print(f"  {src}->{dst} 64 B p50/p95/p99 us: " + "/".join(f"{v:.2f}" for v in percentiles))
                else:
                    print(f"  {src}->{dst} 1 MiB median: {hz / median:.1f} MiB/s")
            line(f"FOUR bulk edge={edge:016X} PASS 262144/262144 dwords".encode())


def check_boot(guest, hardware, reduction=False, ranks=2, qfn=False, ple=False, dn_conv=False):
    guest.expect_exact(b"M0 EFI x64 / boot-device filesystem")
    guest.expect_exact(b"verified CRC32=000000000DEF2D78")
    guest.expect_exact(b"QFN HC resident vocabulary ready")
    guest.expect_exact(b"ExitBootServices OK")
    if dn_conv and guest.expect_exact([b"QFN EXPERT DISK PASS after ExitBootServices: 49 layers, 4 group CRCs",b"QFN EXPERT DISK FAILED",b"m0> "]) != 0:
        raise RuntimeError("Native expert disk validation failed")
    if dn_conv and guest.expect_exact([b"QFN TRUNK DISK PASS first and last packets after ExitBootServices",b"QFN EXPERT DISK FAILED",b"m0> "]) != 0:
        raise RuntimeError("Layer packet checksum failed")
    if dn_conv and guest.expect_exact([b"QFN HEAD DISK PASS first and last weight tiles", b"QFN EXPERT DISK FAILED", b"m0> "]) != 0:
        raise RuntimeError("Vocabulary disk validation failed")
    if dn_conv and guest.expect_exact([b"QFN DECODE DISK PASS layer zero and post-boot n-gram gather",b"QFN EXPERT DISK FAILED",b"m0> "]) != 0:
        raise RuntimeError("Dynamic decode disk validation failed")
    failures = [b"PAIR FAILED", b"M2 ERR", b"M2 SASS MISMATCH", b"m0> "]
    if ple or dn_conv:
        if guest.expect_exact([b"QFN LIVE PLE PASS 4 tokens, 64 lookups, 10240 BF16 words",
                               b"QFN PLE FAILED", b"QFN PLE requires", *failures]) != 0:
            raise RuntimeError("Host-RAM PLE output failed before the device test")
    if hardware:
        markers = []
        for rank, slot in enumerate(range(5, 5 + ranks)):
            markers += [f"PAIR rank={rank:016X} guest BDF={slot << 3:016X}".encode(),
                        b"*** M2 PASS: 256/256"]
        if ranks == 4:
            markers += [f"FOUR shared RAM edge={src * 4 + dst:016X} PASS 1024/1024 dwords".encode()
                        for src in range(4) for dst in range(4) if src != dst]
        else:
            markers += [b"PAIR staged 0->1 PASS 1024/1024 dwords",
                    b"PAIR staged 1->0 PASS 1024/1024 dwords", b"PAIR staged control PASS",
                    b"PAIR shared RAM DMA 0->1 PASS 1024/1024 dwords",
                    b"PAIR shared RAM DMA 1->0 PASS 1024/1024 dwords"]
    else:
        count_marker = b"FOUR requires exactly four" if ranks == 4 else b"PAIR requires exactly two"
        if qfn:
            count_marker = b"QFN W4 requires exactly four"
        if dn_conv:
            count_marker = b"QFN LAYER 0 requires exactly four"
        markers = [count_marker + b" GA102 devices, found 0000000000000000"]
    for marker in markers:
        if guest.expect_exact([marker, *failures]) != 0:
            raise RuntimeError(f"Guest failed before {marker!r}")
    caps = tuple(read_peer_caps(guest, slot) for slot in range(5, 5 + ranks)) if hardware else ()
    if reduction and hardware:
        for width in range(1, 5):
            for rank in range(ranks):
                marker = (f"REDUCE width={width:016X} rank={rank:016X} "
                          "PASS 20480/20480 dwords").encode()
                if guest.expect_exact([marker, b"REDUCE FAILED", *failures]) != 0:
                    raise RuntimeError(f"Reduction failed before width {width}, rank {rank}")
    if hardware and ranks == 4:
        read_timing(guest)
    if qfn and hardware:
        for rank in range(4):
            marker = f"QFN HC rank={rank:016X} prompt={0:016X} PASS resident embedding, live mixer, DeltaNet W4h input projection".encode()
            if guest.expect_exact([marker, b"QFN HC FAILED", *failures]) != 0:
                raise RuntimeError(f"Live opening mixer or input projection failed on rank {rank}")
    if dn_conv and hardware:
        for rank in range(4):
            marker = f"QFN DNCONV rank={rank:016X} PASS 71680/71680 FP32 output and state words".encode()
            if guest.expect_exact([marker,b"QFN DNCONV FAILED",*failures]) != 0:
                raise RuntimeError(f"Layer 0 convolution output or history failed before rank {rank}")
            recurrent = f"QFN DNREC rank={rank:016X} PASS 224 gate words, 916368/916368 recurrent output and state words".encode()
            if guest.expect_exact([recurrent,b"QFN DNREC FAILED",*failures]) != 0:
                raise RuntimeError(f"Recurrent matrix or gate comparison failed on rank {rank}")
            output = f"QFN DNOUT rank={rank:016X} PASS 10752/10752 packed FP16 values, 17920/17920 FP32 rank-local output words".encode()
            if guest.expect_exact([output,b"QFN DNOUT FAILED",*failures]) != 0:
                raise RuntimeError(f"Gated norm or local output failed on rank {rank}")
        for window in range(3):
            for rank in range(4):
                marker = f"QFN DNSUM window={window:016X} rank={rank:016X} PASS reduced FP32 rows".encode()
                if guest.expect_exact([marker,b"QFN DNSUM FAILED",*failures]) != 0:
                    raise RuntimeError(f"Collective output differs on window {window}, rank {rank}")
        for rank in range(4):
            mark = f"QFN FFN MIX rank={rank:016X} PASS residual, gates, BF16, FP16, cleared accumulator".encode()
            if guest.expect_exact([mark, b"QFN FFN MIX FAILED", *failures]) != 0:
                raise RuntimeError(f"Feed-forward mixer failed on rank {rank}")
        for rank in range(4):
            mark=f"QFN ROUTE rank={rank:016X} PASS logits, expert IDs, weights and local group jobs".encode()
            if guest.expect_exact([mark,b"QFN ROUTE FAILED",*failures]) != 0:
                raise RuntimeError(f"Expert router failed on rank {rank}")
        for rank, jobs in enumerate([49, 54, 48, 49]):
            mark=f"QFN EXPERT rank={rank:016X} jobs={jobs:016X} PASS live routed/shared expert partial".encode()
            if guest.expect_exact([mark,b"QFN EXPERT FAILED",*failures]) != 0:
                raise RuntimeError(f"Expert arithmetic failed on rank {rank}")
        for rank in range(4):
            mark = f"QFN LAYER 0 rank={rank:016X} PASS expert sum, exit residual, cleared accumulator".encode()
            if guest.expect_exact([mark,b"QFN LAYER 0 FAILED",*failures]) != 0:
                raise RuntimeError(f"Layer exit failed on rank {rank}")
        for rank in range(4):
            mark = f"QFN L1 PLE rank={rank:016X} PASS live projections, gate, residual, pending and committed history".encode()
            if guest.expect_exact([mark,b"QFN L1 PLE FAILED",*failures]) != 0:
                raise RuntimeError(f"PLE integration failed on rank {rank}")
        for layer in range(1,48):
            guest.expect_exact(f"QFN OPEN layer={layer:016X}".encode())
            if layer%4 == 3:
                for rank in range(4):
                    mark=f"QFN QSA rank={rank:016X} PASS live mixer, projections, KV, index, causal attention, output".encode()
                    if guest.expect_exact([mark,b"QFN QSA FAILED",*failures]) != 0:
                        raise RuntimeError(f"Opening sparse attention failed on rank {rank}")
            else:
                for rank in range(4):
                    marker = f"QFN DN rank={rank:016X} PASS mixer, QKVZ, gates, convolution, recurrence, norm and output projection".encode()
                    if guest.expect_exact([marker,b"QFN DN FAILED",*failures]) != 0:
                        raise RuntimeError(f"Opening DeltaNet failed on rank {rank}")
            for rank in range(4):
                marker = f"QFN MOE rank={rank:016X} PASS attention reduction, MLP mixer, disk experts and final residual".encode()
                if guest.expect_exact([marker,b"QFN MOE FAILED",*failures]) != 0:
                    raise RuntimeError(f"Opening MoE failed on rank {rank}")
        if guest.expect_exact([b"QFN TRUNK PASS 48 layers, four live opening rows, four ranks",b"QFN TRUNK FAILED",*failures]) != 0:
            raise RuntimeError("Opening trunk failed")
        for suffix in (" PASS final mixer, 248320 logits and local winners", " next token=000000000003C8EE"):
            for rank in range(4):
                marker = f"QFN HEAD rank={rank:016X}{suffix}".encode()
                if guest.expect_exact([marker, b"QFN HEAD FAILED", *failures]) != 0:
                    raise RuntimeError(f"Vocabulary head failed before {marker!r}")
        if guest.expect_exact([b"QFN HEAD PASS first output from four live input tokens", b"QFN HEAD FAILED", *failures]) != 0:
            raise RuntimeError("Missing output token")
        for visible in (2051,2052):
            for rank in range(4):
                marker=f"QFN BOUNDARY rank={rank:016X} visible={visible:016X} PASS live projections, KV, selected blocks and attention output".encode()
                if guest.expect_exact([marker,b"QFN BOUNDARY FAILED",*failures]) != 0:
                    raise RuntimeError(f"Sparse history boundary failed before {marker!r}")
        if guest.expect_exact([b"QFN BOUNDARY PASS dense 2051 and sparse 2052 with seeded history",*failures]) != 0:
            raise RuntimeError("Missing sparse boundary result")
        markers=[b"QFN DECODE input token=000000000003C8EE PASS live embedding and disk n-gram rows"]
        markers += [f"QFN DECODE layer 0 rank={r:016X} PASS single-row mixer, committed DeltaNet and output projection".encode() for r in range(4)]
        markers.append(b"QFN DECODE PASS self-fed input and layer 0 DeltaNet on four ranks")
        for marker in markers:
            if guest.expect_exact([marker,b"QFN DECODE FAILED",*failures]) != 0:
                raise RuntimeError(f"Self-fed decode failed before {marker!r}")
        markers=[f"QFN CONTINUATION layer={layer:016X} PASS single native row and four-rank residual".encode() for layer in range(48)]
        markers += [f"QFN CONTINUATION rank={rank:016X} next token=00000000000000C6".encode() for rank in range(4)]
        markers.append(b"QFN CONTINUATION PASS second greedy token from retained state")
        for marker in markers:
            if guest.expect_exact([marker,b"QFN CONTINUATION FAILED",*failures]) != 0:
                raise RuntimeError(f"Stock continuation failed before {marker!r}")
        expected = (248045, 74455, 198, 248068, 198, 760)
        for position, token in enumerate(expected, start=5):
            for rank in range(4):
                if guest.expect_exact([b"QFN GREEDY position=", b"QFN DECODE FAILED", *failures]) != 0:
                    raise RuntimeError(f"Greedy sequence failed before position {position} rank {rank}")
                line = guest.readline().strip()
                want = f"{position:016X} rank={rank:016X} next token={token:016X}".encode()
                if line != want:
                    raise RuntimeError(f"Greedy sequence differs: {line!r} versus {want!r}")
        if guest.expect_exact([b"QFN GREEDY finished live sequence",*failures]) != 0:
            raise RuntimeError("Greedy sequence failed before completion")
    if guest.expect_exact([b"m0> ", b"PAIR FAILED", b"REDUCE FAILED"]) != 0:
        raise RuntimeError("Guest failed before reaching the shell")
    return caps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iso", type=Path, required=True)
    parser.add_argument("--expert-disk", type=Path, required=True)
    parser.add_argument("--model-disk", type=Path, required=True)
    parser.add_argument("--ovmf", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--reverse-declarations", action="store_true",
                        help="emit QEMU devices in reverse order while preserving guest BDFs")
    parser.add_argument("--gpus", nargs="+", metavar="BDF")
    parser.add_argument("--four", action="store_true", help="require the four-rank guest, all edges, reduction and timings")
    parser.add_argument("--ple-table", type=Path, help="verified full checkpoint in a 64 GiB RAM-backed file")
    parser.add_argument("--dn-conv", action="store_true", help="check deferred layer 0 convolution and history")
    parser.add_argument("--qfn", action="store_true", help="require the stock layer 0 projection fixture")
    parser.add_argument("--tcg", action="store_true", help="use software emulation for the no-GPU control")
    parser.add_argument("--reduction", action="store_true",
                        help="require all eight width/rank comparisons on each physical boot")
    args = parser.parse_args()
    if args.dn_conv and not args.qfn:
        parser.error("--dn-conv requires --four --qfn and its dedicated diagnostic image")
    if args.ple_table and (not args.qfn or args.ple_table.stat().st_size != 64 << 30):
        parser.error("--ple-table needs a 64 GiB table and --four --qfn")
    if args.qfn and not args.four:
        parser.error("--qfn requires --four")
    if args.tcg and args.gpus:
        parser.error("the physical test requires KVM")
    devices = []
    ranks = 4 if args.four else 2
    if args.gpus:
        if len(args.gpus) != ranks or len(set(args.gpus)) != ranks:
            parser.error(f"expected {ranks} distinct GPUs in rank order")
        assignments = list(enumerate(args.gpus, start=5))
        if args.reverse_declarations:
            assignments.reverse()
        print("QEMU declaration order:", assignments, flush=True)
        for slot, bdf in assignments:
            if not re.fullmatch(r"[a-f0-9]{4}:[a-f0-9]{2}:[01][a-f0-9]\.[0-7]", bdf):
                parser.error(f"invalid PCI address {bdf}")
            dev = Path("/sys/bus/pci/devices") / bdf
            if (dev / "driver").resolve().name != "vfio-pci":
                parser.error(f"{bdf} must be bound to vfio-pci")
            if [(dev / f).read_text().strip() for f in ("vendor", "device")] != ["0x10de", "0x2204"]:
                parser.error(f"{bdf} must be an RTX 3090")
            # OVMF uses emulated VGA. The GA102 probe reads the board's VBIOS
            # via BAR0 after checking both cards; it needs no PCI expansion ROM.
            devices += ["-device", f"vfio-pci,host={bdf},bus=pcie.0,addr={slot},rombar=0"]
    with tempfile.TemporaryDirectory() as tmp, args.log.open("xb", buffering=0) as log:
        variables = Path(tmp) / "vars.fd"
        shutil.copyfile(args.ovmf / "OVMF_VARS_4M.fd", variables)
        accel, cpu = ("tcg", "max") if args.tcg else ("kvm", "host")
        mmio_gib = 256 if args.four else 128
        if args.ple_table:
            mmio_gib = 512
            devices += ["-object", f"memory-backend-file,id=pleram,size=64G,mem-path={args.ple_table},share=on,readonly=on,rom=on,dump=off",
                        "-device", "ivshmem-plain,memdev=pleram,bus=pcie.0,addr=12"]
        cmd = ["qemu-system-x86_64", "-machine", f"q35,accel={accel}", "-cpu", cpu,
               "-smp", "1", "-m", "4G", "-vga", "std", "-display", "none", "-nic", "none",
               "-serial", "stdio", "-monitor", "none", "-boot", "order=d",
               "-global", f"q35-pcihost.pci-hole64-size={mmio_gib}G",
               "-fw_cfg", f"name=opt/ovmf/X-PciMmio64Mb,string={mmio_gib * 1024}",
               "-drive", f"if=pflash,format=raw,readonly=on,file={args.ovmf}/OVMF_CODE_4M.fd",
               "-drive", f"if=pflash,format=raw,file={variables}", "-cdrom", str(args.iso), "-drive",
               f"if=none,id=model,format=vmdk,readonly=on,file={args.model_disk.resolve()}",
               "-device","virtio-blk-pci,drive=model,bus=pcie.0,addr=13",
               "-drive", f"if=none,id=experts,format=vmdk,readonly=on,file={args.expert_disk.resolve()}",
               "-device", "virtio-blk-pci,drive=experts,disable-legacy=on,bus=pcie.0,addr=14", *devices]
        guest = PopenSpawn(cmd, timeout=120)
        guest.logfile_read = log
        try:
            caps = check_boot(guest, bool(args.gpus), args.reduction or args.four, ranks, args.qfn, bool(args.ple_table), args.dn_conv)
            guest.send(b"reboot\r")
            if check_boot(guest, bool(args.gpus), args.reduction or args.four, ranks, args.qfn, bool(args.ple_table), args.dn_conv) != caps:
                raise RuntimeError("PCIe P2P capability changed across guest reboot")
            guest.send(b"shutdown\r")
            guest.expect_exact(b"ACPI S5 shutdown")
            guest.expect(EOF, timeout=10)
            if guest.proc.wait(timeout=10):
                raise RuntimeError("QEMU exited with an error")
        finally:
            if guest.proc.poll() is None:
                guest.proc.kill()
                guest.proc.wait(timeout=10)
    if args.ple_table:
        print("PASS full host-RAM table, four live prompt tokens on both boots")
    if args.gpus:
        if args.four:
            print("PASS two boots: four GPUs, 12 directed shared-RAM edges, four-rank Chevron reduction and timing")
        else:
            print("PASS two boots: both GPUs, private and shared RAM staging in both directions")
        if args.dn_conv:
            print("PASS live opening DeltaNet collective; gated norm and local output; layer 0 gates and recurrence; verified convolution: outputs, committed history and pending rows on all four ranks, two boots")
        if args.qfn:
            print("PASS QFN layer 0 on two boots: 4 embeddings x 4096 outputs x 4 ranks, zero differing FP32 words")
        if args.reduction:
            print("PASS Chevron reduction: widths 1-4, both ranks, 20480 dwords per rank/width on both boots")
        for rank, (read, write) in enumerate(caps):
            print(f"R610 rank {rank} {args.gpus[rank]}: read={PCIE_STATUS[read]}, write={PCIE_STATUS[write]}")
    else:
        print("PASS two boots: absent-pair control")


if __name__ == "__main__":
    main()
