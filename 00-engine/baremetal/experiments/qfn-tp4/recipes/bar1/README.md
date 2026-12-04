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
