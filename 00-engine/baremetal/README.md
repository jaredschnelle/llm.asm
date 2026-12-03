# Bare-metal UEFI x64 and R610 firmware builders

M0 boots a hand-built AMD64 PE32+ EFI application, loads the Qwen3 ASML v2 model and the GA10x R610 ELF from the boot volume, exits firmware boot services and accepts commands over COM1. Both the El Torito DVD and GPT USB images passed on Q35/KVM with OVMF, 4 GiB of guest RAM and standard VGA. The guest and native test executable run the same NASM firmware-data and page-table code.

| Verified item | Result |
| --- | --- |
| EFI executable | 32,256 bytes, subsystem 10, three sections, DIR64 relocation, empty import directory |
| `MODEL.DAT` | 643,469,504 bytes, ASML v2, CRC32 `2e1495b4` |
| `GSP.DAT` | 84,277,400 bytes, RISC-V ELF64, release `610.43.02`, CRC32 `0def2d78` |
| CPU mappings | 32 GiB synthetic UC aperture, USB controller BAR at `0x800000000`, high virtual alias of the live GOP framebuffer |
| Guest firmware rehearsal | 20,563 allocated frames, 41 leaf tables, one middle and one root. The guest compared all 84,226,048 firmware image bytes after walking the tables. |
| Shutdown and restart | ACPI S5 on both media. Keyboard-controller reset followed by a second complete USB boot. |
| Rejection case | A one-byte model change produced CRC32 `5e65dfb5`. The loader halted before handoff. |

The physical GPU, its ROM, DMA engines and firmware processors were outside the test setup. M1 signed boot and M2 channel execution remain hardware milestones. The VBIOS tests use a synthetic chained ROM and the R610 driver's FRTS declarations.

## Build and reproduce

Run these commands in this directory on x86-64 Linux. The EFI build uses NASM's flat binary output. Host tools are Python 3.10+, GNU binutils, dosfstools, mtools, gdisk, xorriso, QEMU/KVM, OVMF and Clang. The media build requires about 4 GiB of temporary disk space, plus space for the NVIDIA reference checkout. QEMU uses one vCPU and a private copy of the 4 MiB VARS file for each boot.

```sh
make boot
make verify NVIDIA=/path/to/open-gpu-kernel-modules-610.43.02
```

Set `MODEL=/path/to/qwen3-0.6b-q8_0-fp16s.asmbin` and `FIRMWARE=/path/to/gsp_ga10x.bin` on the make command line if needed. The Makefile defaults match the verification machine. The manifest generator checks pinned SHA-256 digests before calculating CRC32. The FAT alias names in the table identify the original files on both media. The large El Torito FAT image contains the EFI executable and both payloads.

For the ABI oracle, use the official source release below. The repository's generated headers are part of the reference input. `make verify` builds a native NASM executable, a shared library from the same objects, and host-only Clang references. The test programs read local files and operate on ordinary memory. [NVIDIA open GPU kernel modules 610.43.02](https://github.com/NVIDIA/open-gpu-kernel-modules/tree/610.43.02)

```sh
mkdir -p build
curl -fsSL https://codeload.github.com/NVIDIA/open-gpu-kernel-modules/tar.gz/refs/tags/610.43.02 |
  tar -xz -C build
make verify
```

Build products are `build/BOOTX64.EFI`, `build/baremetal-m0.iso` and `build/baremetal-m0.img`. The image files contain the model and firmware. Git ignores all three.

## Shell and evidence

`help` lists commands. `memmap` prints the retained EFI descriptor stride, version, type, physical start and page count. `pci` prints packed segment/BDF, device/vendor, BARs and reported memory lengths. `acpi`, `pat` and `payload` show discovery results, cache registers and recomputed CRC32 values. `selftest` tests a high GPU-sized CPU mapping, a high GOP alias, the allocator, a recoverable CPU breakpoint, firmware Radix3 and small/large GPU page translations. `reboot` resets the guest. `shutdown` uses its ACPI S5 controls.

| Evidence | Contents |
| --- | --- |
| [EFI image and media](evidence/image.txt) | PE header dump, section table, media catalog, partition table, sizes and digests |
| [Optical serial transcript](evidence/boot-iso.txt) | OVMF DVD selection, shell commands, complete EFI map and ACPI shutdown |
| [USB serial transcript](evidence/boot-img.txt) | OVMF USB selection, actual high BAR mapping, shell commands and shutdown |
| [Restart transcript](evidence/boot-reboot.txt) | Two USB boots in one QEMU process |
| [Damaged payload](evidence/boot-corrupt.txt) | Expected and observed CRC32 after a controlled one-byte change |
| [Native verification](evidence/offline.txt) | Clang offsets, vendor wire helpers, full-record comparisons, real firmware reconstruction and UVM entry comparisons |

The serial capture removes OVMF screen-control escapes and carriage returns. [Architecture and assembly interfaces](ARCHITECTURE.md)

## RTX 3090 repeatability test

The dense Qwen3-0.6B image exercises the M2 SM86 compute and DMA readback
test, then generates an answer to the built-in M3 prompt. To build its
media, run the upstream model export from the repository root and use the
R610.43.02 firmware and NVIDIA source tree described above.

```sh
bash scripts/ci_fetch_model.sh 0.6b q8_0
cd 00-engine/baremetal
make media MODEL="$(realpath ../../models/qwen3-0.6b-q8_0.asmbin)" NVIDIA=/path/to/open-gpu-kernel-modules-610.43.02
```

Run the serial test as a user with KVM access and Python's `pexpect`
package. Each invocation uses fresh OVMF variables, reboots the guest once
in the same QEMU process, and checks its ACPI shutdown. Give each invocation
a fresh log filename. The control checks both payloads and runs the guest
firmware self-test on each boot.

```sh
python3 tests/repeat_3090.py --iso build/baremetal-m0.iso --log control.serial
```

For the hardware run, supply the full PCI address of an RTX 3090 that the
host administrator has already made available through VFIO. The test needs
read/write access to its VFIO group and enough locked memory for a 4 GiB
guest. It checks the M2 readback, the M3 reply text and its nonzero token
count on both boots. Use `--ovmf DIR` if the 4 MiB OVMF files are installed
outside `/usr/share/OVMF`.

```sh
python3 tests/repeat_3090.py --iso build/baremetal-m0.iso --gpu "$GPU_BDF" --log gpu.serial
```

On December 3, 2026, a headless RTX 3090 (PCI ID 10de:2204, subsystem
10de:147d) passed both boots under QEMU 8.2.2, Q35/KVM and OVMF. Each boot
completed the 256-thread M2 compute and DMA readback test. The guest produced
the same 20-token Qwen3-0.6B answer both times and shut down through ACPI S5.
The guest reported 702.8 and 703.4 tok/s on this short boot prompt.
[Serial transcript](evidence/rtx3090-guest-reset.txt)

## Two-card GA102 bring-up

Build the pair diagnostic with the same pinned inputs as the single-card build.
The optical image contains the EFI application and GSP firmware. It uses one
vCPU and assigns guest slots 5 and 6 to ranks 0 and 1.

```bash
make pair-media MODEL="$MODEL" FIRMWARE="$FIRMWARE" NVIDIA="$NVIDIA"
python3 tests/pair_3090.py --iso build/ga10x-pair.iso --ovmf /usr/share/OVMF --log control.serial
python3 tests/pair_3090.py --iso build/ga10x-pair.iso --ovmf /usr/share/OVMF --gpus "$RANK0_BDF" "$RANK1_BDF" --log pair.serial
```

The physical run expects two RTX 3090s already assigned to VFIO. The guest
checks both PCI identities and BAR0 chip IDs before it initializes either
card. It runs the 256-thread compute and DMA test on each card, then sends
4 KiB in each direction. The first transfer uses two staging pages and a CPU
copy. The second uses a single coherent guest-RAM page mapped into both
GPUs. Each receiver checks all 1,024 words after reading destination VRAM.

The guest also requests PCIe peer read and write capabilities from each
device's R610 GSP with the common-switch flag clear. The runner requires
valid, repeatable status codes on both boots. Direct peer DMA still needs
a verified mapping and its own data check.

The first staged transfer passed in both directions on two physical guest
boots at commit `7e152f2`. On a later handoff, rank 1 returned an all-ones
chip ID and the host restarted before the shared-page and capability tests.
A software-emulated guest with that register value stopped before either
GPU initialized on both boots. The physical cause of the restart is unresolved.
[Serial excerpts](evidence/rtx3090-pair-bringup.txt)
