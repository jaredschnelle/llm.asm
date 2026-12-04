# BAR1 peer access on four RTX 3090s

The guest’s firmware capability RPC checks native PCIe P2P. DHD’s patched
Linux 610.43.02 module also implements an alternate BAR1 path. Each target
publishes a framebuffer range through its PCI aperture. Each issuing GPU maps
the target’s bus address into its own GPU virtual address space as uncached,
noncoherent device memory. Transfers still use the PCIe link.

On DHD the Linux SM test ran all six physical pairs. Both data directions
passed one read and one write, for 24 tests of 1,024 payload words each.
The owner checked the source and the guard words after each operation.
The four headless adapters use PCI addresses 84, 81, 83 and 82 on bus
domain 0000. The desktop card stays with the host.

An initial four-GPU UEFI diagnostic inspected guest ranks 1 and 3, physical
81:00.0 and 82:00.0. On each of two boots, both targets had virtual BAR1
bindings (register 0x1704 read 0x805f2990). The diagnostic exited before
issuing any peer load or store. A PCI aperture address alone cannot identify
the target framebuffer offset in that configuration.

The next probe constructs a private two-page target mapping, initializes
the allocation locally, and compares its BAR1 contents with the owner’s copy.
Only a matching alias advances to the SM read and write. Each destination
starts with a poison pattern and distinct guards. The firmware restores the
previous BAR1 binding after each direction. A diagnostic-complete marker
means the probe returned. Count only explicit per-operation payload passes.

On two physical boots the target-local copy and comparison passed, and the
two-page instance bind completed. The CPU's first BAR1 comparison then
returned 0xbad0fb00. Neither boot issued a peer SM operation. During guest
cleanup the saved binding read back as 0x805f2990, with BAR1 outstanding
still set (status 0x2). Linux subsequently restored all five cards and the
desktop. The open issue is target aperture translation and completion.

The experiment's staged transport uses separate copy-engine transfers via
guest RAM. The historical November auto transport used direct peer SM pulls
for prefill, with release/acquire signaling. For throughput comparisons
retain both the staged and direct measurements, per-rank wait times and
the original two prompt fixtures.

On December 4 the non-privileged Linux RM query
`NV2080_CTRL_CMD_FB_GET_STATIC_BAR1_INFO` reported static mode and write
combining enabled on 81, 82, 83 and 84. All four reported start offset zero
and size `0x5e9a00000`. This is the current host configuration after Linux
driver restoration. The guest must independently establish the translation
for its own allocation. The host driver implements this query using its
kernel-side bus state. Run `query_static_bar1.c` on the patched Linux host
with one PCI address per invocation. Build it against the running driver's
`src/common/sdk/nvidia/inc`, `src/nvidia/arch/nvalloc/unix/include` and
`kernel-open/common/inc` include directories.

November's four-card Gen4 ×8 measurements provide two separate controls.
Receiver SM reads reached 13.3 GB/s on every directed link. The staged path
reached 6.6–6.7 GB/s. On the 82→81 edge, the concurrent local compute workload
took 24.13 times as long with sender SM writes, 1.73 times with receiver SM
reads and 1.02 times with copy-engine transfers. Record both compute and
transfer time when comparing schedules. The baseline's prefill already used
receiver pulls. A separate four-rank test recorded collective medians of
9.48 µs for one row and 11.41 µs for four rows.

Chevron's existing flag exchange gives a concrete control for readiness.
The producer orders its payload stores before publishing a sequence number
in the consumer's sender-specific slot. The consumer polls locally and
acquires that sequence before reading the payload. Reproduce the delayed-rank
and slot-reuse checks before timing changes to the reduction schedule.
The DHD records are `rank-order-20261103/original-four-20261106/llm/screen0-3201/server.log`,
`micro/bench-r0-3201.log` and `llm/communication-gate.log` under that run.

### H12SSL-i BAR1 aperture check

On DHD (H12SSL-i board revision 1.10, BIOS 2.7), the current boot journal
shows a 256 MiB BAR1 on each of the five 3090s at initial PCI enumeration.
The NVIDIA driver's later PCI assignments and the Linux sysfs resource table
show a separate 32 GiB BAR1 per card. With 8bb7 moved to c2:00.0 the four
compute cards use c2/81/83/82 in guest rank order. Each 3090 has 24 GiB of
physical VRAM. The 32 GiB value describes the PCIe address window.

The paired diagnostic that returned 0xbad0fb00 already reported a 32 GiB
BAR1 for each of its four functions on both guest boots. OVMF reported
the same four aperture sizes on the current decode-state run. These checks
establish the available PCI window size independently of a GPU's ability to
translate a particular offset into its own framebuffer allocation.

Supermicro's H12SSL manual lists Above 4G Decoding under Advanced,
PCIe/PCI/PnP Configuration (page 70). For a clean-boot audit, record that
setting and Re-Size BAR Support if exposed. Supermicro identifies BIOS
2.9 as supporting ReBAR for this board. The installed 2.7 menu values
were not read. Linux resource assignment and a direct bare-metal UEFI boot
are distinct observations. [Board manual](https://www.supermicro.com/manuals/motherboard/EPYC7000/MNL-2314.pdf#page=70)
and [Supermicro FAQ 40001](https://www.supermicro.com/en/support/faqs/faq.php?faq=40001).

### Checking the target GPU's BAR1 window

Build the short four-card guest with `stage_peer_check.py --owner-layout`
to exercise ranks 3 and 1. Each target copies a guarded 4,224-byte pattern
to and from its own VRAM. The test walks the live compute mapping and the
proposed two-page BAR1 mapping. Both must resolve to the same framebuffer
bytes, and the BAR1 pages immediately before and after must be unmapped.
This variant leaves the BAR1 binding in place.

Use `--reported-window` in a separate stage to query each target's own
subdevice for static BAR1 information. If the guest firmware reports an
enabled mapping, the test checks the reported offset and size against the
PCI BAR, then compares the whole guarded pattern through that CPU alias.
A disabled mapping or unavailable control is a distinct diagnostic outcome.
A reported span that fails its bounds or contents check fails the test.
The QEMU VFIO listener trace goes alongside the serial log for this variant.
The trace shows mapping attempts and skips. A peer still needs to issue a
load and a store, with distinct payloads and target-owner readback, before
either direction counts as working.

Both images passed two device-absent OVMF boots. Native software tests on
DHD checked the emitted page-table entries at two framebuffer addresses,
including one above 4 GiB, and rejected a mismatched owner address, a system
memory mapping, missing pages and the wrong compute page size. The
reported-window routine accepted a synthetic mapping ending exactly at
the aperture limit, rejected a modified last guard word, and distinguished
unavailable mappings, malformed ranges and overflowing addresses. Physical
results are recorded separately.

The Nouveau GSP client uses the firmware-reported BAR1 page-directory
base. NVIDIA's static BAR1 query documents a BAR-relative start offset.
[Linux GSP BAR1 initialization](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/nouveau/nvkm/subdev/gsp/rm/r535/bar.c#L140-L159)
and [NVIDIA subdevice framebuffer controls](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080fb.h#L2748-L2777).

The `--reported-peer` image exercises ranks 1 and 3 with the SM86 transfer
kernel. Run it after the owner and firmware-window checks succeed and the
VFIO listener trace has been checked for the target BAR ranges. The guest
also checks the reported alias again before each direction. Both complete
pages must be aligned and inside the static mapping. Each operation seeds
a distinct payload, poisons its destination, and requires owner readback
of all 1,024 copied words, both guard regions, and the unchanged source.

For archived hardware serials, run
`python3 check_peer_serial.py {owner,window,transfer} boot-1.serial` with
the applicable mode. This checks both guest boots, ordered rank and
operation results, reboot and S5. A disabled or unavailable static window
is a valid discovery outcome and makes the corresponding peer transfer
ineligible. The transfer image passed both device-absent boots. Native
controls covered bounds, corruption, and the unavailable path. The
checker rejected the earlier physical failure and synthetic missing-edge
and missing-operation transcripts. Physical peer transfer remains open.

On DHD, both physical boots of `pair-vfio-WzadOW` passed the owner-page
check on rank 3 (d09c) and rank 1 (8c4c). The owner copy engine verified
the entire 4,224-byte allocation. Each prepared BAR1 translation resolved
to the same framebuffer page as the live compute translation. The adjacent
pages were unmapped. All five host GPUs returned at 225 W. Raw serial
SHA-256 is `8270c2a2e56f0e7cf8477af253d275625dfbd2844df8364df58bf451cb65a418`.

On both boots of `pair-vfio-CzKeX4` the two target subdevices returned a
successful static BAR1 query with the enabled flag clear. The firmware
returned its BAR1 page-directory base on each GPU. QEMU's VFIO listener
attempted to map the complete 32 GiB BAR of each target. After all five
GPUs were restored, the Linux RM returned enabled, start zero and size
`0x5e9a00000` on the same two GPUs and host boot. No peer kernel was
issued against an unavailable static window.

With `--framebuffer-tables`, the guest takes the next eight aligned pages
from each target's own VRAM allocator and builds the candidate two-page
mapping using framebuffer-resident child tables. The copy engine uploads
and verifies every byte of the five table pages in use. The software walker
matches both data pages to the live compute mapping and checks the vacant
guards. The live BAR1 page directory is unchanged at this point. Both GPUs
passed on both real boots of `pair-vfio-GJgSip`. Run `check_peer_serial.py`
with mode `tables` to verify the saved serial.

For publication, the open NVIDIA RM falls back to its dynamic mapping
allocator when a static mapping is unavailable. It allocates an aperture
range for the requested memory descriptor. NVIDIA's default BAR1 table
placement is framebuffer memory. [Dynamic aperture allocation](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/gpu/bus/arch/maxwell/kern_bus_gm107.c#L3035-L3048),
[Allocation against the BAR VAS](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/gpu/bus/arch/maxwell/kern_bus_gm107.c#L3376-L3403),
and [BAR1 table placement](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/gpu/mmu/kern_gmmu.c#L125-L132).

Serial SHA-256 is `463b1298afecd0c0a2ad2d00ef977ff6fa145c78e071beceff987c4df4e54161`.

The `--bar1-heap` probe acquired a reference to the existing BAR1 VAS
through each guest client's normal RM allocation interface on both boots of
`pair-vfio-hchITr`. It used class FERMI_VASPACE_A with the GPU_HOST index.
All four heap-statistics calls returned NV_ERR_NOT_SUPPORTED (0x56).
All four references were released successfully. This establishes a live
resource-manager handle, without reserving VA or mapping memory. The next
operation is an allocator-selected two-page virtual reservation on that
handle. Use `check_peer_serial.py heap` to inspect the two-boot results.
Serial SHA-256 is `4922bf6390a4a8c263bc66530c3fba05e94a95ebc2f7ba535ad25e6a799c500d`.

The `--bar1-reserve` test asked RM to select an 8192-byte range in each
target's existing BAR1 address space through NV50_MEMORY_VIRTUAL. On both
UEFI boots in `pair-vfio-G05caQ`, each target returned exactly 8192 bytes
at BAR1-relative offset `0x80000`. Each virtual object was freed before
its address-space reference. A future mapping must request a fresh range
and use the returned offset. The test did not attach backing memory.

Run `check_peer_serial.py reserve` on the serial capture to verify both
boots and the release order. The serial SHA-256 is
`e8644b91d6f1aee5cb551accacedbcade9a90946a4e4aa1524d29a967faa8158`.

The `--bar1-alias` experiment requests an ordinary NV01_MEMORY_LOCAL_USER
object limited to the two scratch pages already checked by the owner. If
the firmware grants that exact range, the test requests a read-only BAR1
map and checks two complete 8192-byte patterns from the CPU. On both boots
of `pair-vfio-LsdB6c`, both targets passed the owner and VA checks, then
the backing allocation returned NV_ERR_NO_MEMORY (0x51). No CPU alias
or peer transaction ran. Each reservation was released before its VAS,
and Linux restored all five cards. Run `check_peer_serial.py alias`
to recover each per-target outcome from the two-boot log.

Serial SHA-256 is `ba37a87af055a2127357f0bc12883912f7124a0fa4c309e4a5228fa959db2be7`.

Linux control on the same DHD host boot as the UEFI exact-range test:
`query_static_bar1.c <BDF> --backing-control` requested regular contiguous
VRAM objects with the allocator choosing their physical locations. Linux
returned and freed both 8192 and 65536 bytes on both 81:00.0 and 82:00.0.
The control checked allocation sizes, limits, and release. It did not issue
a CPU mapping or a peer transaction. UEFI had been constrained to the exact
two scratch pages, so the results do not isolate size from placement or the
difference between the two memory managers. Linux evidence SHA-256 is
`d4da2d5a58452b5b69a99a62e4029d70add528fad2ecf4c338ef4bdb30a2de40`.

The [default-branch Linux uploader](https://github.com/Cinderella-Man/llm.asm/blob/cb3d23cc96f0e5e1274bc9c92691125b34b912f4/00-engine/kernels/sm86/dense/gpu_model.asm#L1364-L1401)
tries an ordinary CPU-visible, write-combined VRAM allocation. The CPU copies
weights into the selected GPU. The nine-card Pascal fork demonstrates
[recovery of Linux-created BAR1 mappings after handoff](https://github.com/Cinderella-Man/llm.asm/blob/e0759da53cbbc85b61487bd92fd958e7f7f996c1/p106/docs/resume.md#L111-L132).
Its [GPU-signaled inter-card hop](https://github.com/Cinderella-Man/llm.asm/blob/e0759da53cbbc85b61487bd92fd958e7f7f996c1/p106/docs/hops.md#L11-L31)
uses shared system memory. DHD's cold-start UEFI test must establish its
own backing object and owner alias before separately qualifying peer access.

The `--backing-placement` control ran immediately after RM client/device
creation, before the guest compute allocator used framebuffer memory.
`pair-vfio-0JqDPO` covered both sizes and placement policies on ranks
1 and 3 on two UEFI boots. All eight unrestricted NV01_MEMORY_LOCAL_USER
requests succeeded and were released. RM returned 8192 and 65536 bytes
respectively at card-local offset 0x5efac0000. The eight requests
constrained to the 2 MiB range beginning at 0x06200000 all returned
NV_ERR_NO_MEMORY (0x51). Each object was released before the next request.
The offset is an observation from this run, never an address to reuse.
The control did not map or touch any returned memory.
Use `check_peer_serial.py placement` to verify the 16 outcomes and two
guest exits. Serial SHA-256 is
`9d38955070800db39d6a39bd0f00614226d7fc9b5321b962cce760f39fa5c65c`.

The `--bar1-views` test queried BUS_GET_PCI_BAR_INFO by the enumerated
BAR1 bus address. In pair-vfio-cdms1a, ranks 1 and 3 each reported
0x800000000 bytes (32 GiB) from both PCI and RM on both UEFI boots.
Each target held a verified 8 KiB RM-owned framebuffer object and a
24 KiB BAR1 VA reservation simultaneously. On all four attempts the
writer's MAP_MEMORY_DMA RPC (function 14) returned NV_ERR_INVALID_FUNCTION
(0x2a) in the outer RPC result. The guest stopped before any CPU access
and released all three resources. No GPU peer transaction was issued by
this probe. The separate R610 capability query reported GPU unsupported
for direct reads and writes. All five host GPUs were restored.
Use `check_peer_serial.py views` to classify the guest trace. Serial
SHA-256 is `7ea85396af30eee7d65b103b961f100292c06831522a7f538bb8f3dd4c8c1df4`.

For the Linux CPU mapping control, run the existing query utility with
`--cpu-views` and one target BDF. As an ordinary user on the same host
boot, the test created a fresh local 8192-byte NV01_MEMORY_LOCAL_USER
object, opened one read/write and one read-only CPU view through
NV_ESC_RM_MAP_MEMORY and mmap, and compared two full-buffer generations.
Both 0000:81:00.0 and 0000:82:00.0 passed, including unmap and release.
This is an owner-side CPU mapping control. It measures no peer bandwidth.

Use `--view-placement` to ask FB_GET_BAR1_OFFSET about each live mapping.
The input is the RM token returned by MAP_MEMORY. The result is an
offset in the owning GPU's BAR1 VA. The diagnostic checks the full extent
of each view against the enumerated aperture and the separately reported
static window. On DHD both writers were at 0x6130000 in the static window.
Both read-only views were at 0x5e9a20000, beyond its upper bound of
0x5e9a00000. Two complete payload generations matched through both views
on both cards. This provides a working Linux dynamic mapping reference
for the UEFI owner-side implementation.

The diskless Linux guest control boots DHD's R610 module and matching
Ubuntu kernel under Q35/OVMF. Build with
`bash stage_linux_owner.sh BUILD_DIR MATCHING_KERNEL_IMAGE.deb PINNED_DRIVER_SOURCE`,
then `python3 stage_linux_comparison.py UEFI_PLACEMENT_STAGE BUILD_DIR`.
Run `linux_owner_vm.py` with `--stage`, `--ovmf` and a fresh `--log` for
the no-device control. Add `--expect-missing` for the negative control.
The existing unprivileged VFIO guest runner runs the additional comparison
after the two native UEFI allocation boots in the b7-first fixture.
Its guest receives only the two target cards, in their same slots
06.0 and 08.0, with the same 256 GiB PCI hole and MMIO setting. It has
no network, model disk or host filesystem mount.

In pair-vfio-4dlhz0 both native UEFI placement checks repeated. The
Linux guest then loaded R610 and both GPUs passed two 8 KiB pattern
generations with full unmap and release. Each writer was at BAR1 offset
0x6100000, inside the static window; each reader was at 0x5e9a20000,
outside it. PCI passthrough supported the dynamic owner-side mapping.
No cross-GPU payload was sent in this comparison. All five host GPUs
and the display manager returned. The Linux serial SHA-256 is
`c2a755ac30754d3b8ac8765a46ce21e4e23b34da62043d42126092f2431a6215`.

For the driver comparison, the optional fourth argument of
`stage_linux_owner.sh` selects the guest-only NVIDIA module. The default
is the installed module. Place its reference image in `BUILD_DIR/installed`
and use `stage_linux_comparison.py --compare-installed --linux-first`.
The same two GPUs and PCI slots, kernel, GSP firmware and test executable
serve both guests. The runner checks the loaded module identity for each,
verifies both local CPU views and queries the public
SYSTEM_GET_P2P_CAPS_V2 operation for the pair. It submits no peer work.

In pair-vfio-NS83si, upstream NVIDIA 610.43.02 tag commit
57130a2702d565be81200ea2e114abcb0455e8bb (module srcversion
CF35BFAB788A843184011E5) returned flags=0, read=5, write=5,
pci=5, pci_bar1=5, nvlink=5. Status 5 is NOT_SUPPORTED. DHD's installed
610.43.02 module (8EF52F5D75B91CF7381E7E6) returned flags=0x2043,
read=0, write=0, pci=0, pci_bar1=0, nvlink=5. Status 0 is OK.
Both guests successfully mapped the locally owned buffers, compared two
8 KiB generations per card and released them. The stock static window
began at 0x20000000 on each GPU; the installed module reported zero.
Both had a separate dynamic view. The upstream module ran first after
a host reboot, followed by the installed module on the same slots.
Serial SHA-256: upstream
`5ddde374891b27465c2d722a92fb928819c576a90830117ffb26e685913b9e15`,
installed `74209d94abc34513935ec70cd4c6f6e7625d02b4d57ca158e7e08ec9fc193742`.

In the earlier post-UEFI attempt pair-vfio-duZA5I, Linux enumeration and
upstream module load succeeded, then opening the first card failed with
EIO, before a pair report existed. 8c4c required a host recovery reboot.
The cause of that initial failure was not isolated.

### Native owner mapping and the peer qualification gate

The native guest has an RM client, allocation and control RPCs, a live
8 KiB local framebuffer object and a BAR1 VA reservation. NVIDIA's R610
CPU-side mapping entry point looks up the calling client's memory object.
For local VRAM it requests a unicast mapping from the owning GPU's bus
manager, records the returned range and uses that range for CPU access.
The bus manager implements the dynamic mapping when its static range is
unavailable. Integrating this path into the native guest requires a
CPU-side implementation that owns the mapping's descriptor, address
space, access rights and lifetime. The present guest has no such BAR1
mapping implementation. The offset query can describe an existing
client mapping. It cannot create one.
[NVIDIA CPU map entry](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/rmapi/mapping_cpu.c#L1177-L1245)
· [Local framebuffer map](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/rmapi/mapping_cpu.c#L445-L548)
· [Dynamic mapping](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/gpu/bus/arch/maxwell/kern_bus_gm107.c#L3376-L3404)
· [Offset lookup](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/gpu/mem_mgr/mem_mgr_ctrl.c#L310-L332).

On the December 4 slot layout, sysfs places the four compute cards
under separate root ports. NVML reported all NVLinks inactive.
The pair test covers 8c4c and d09c. A native CPU mapping would provide
an owner-side result only. A direct peer benchmark needs a supported
pair mapping and a separately verified cross-GPU payload.
