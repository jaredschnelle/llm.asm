# Warm handoff on the DHD RTX 3090s

The sender is Linux inside a QEMU guest with physical GPU passthrough. Its NVIDIA driver allocates 8 KiB of local VRAM on each assigned card. The test fills each allocation from the guest random generator, checks the bytes through an independently mapped view, and hashes the readback. The sender keeps the allocations and their mappings open until the guest executes kexec.

The second image receives the card assignment, the bounds of each local BAR1 mapping and the expected SHA-256. The challenge bytes are generated after the images have been built. Each receiver computes its own digest from the original device. In the standalone run the receiver is a freestanding x86 Multiboot program. It reads PCI configuration and maps two pages per card for CPU reads. It issues no GPU commands. The Linux diagnostic receiver makes the same observation before loading a GPU driver.

## Building the guest

Use an ordinary DHD account and a new staging directory. The first argument is the matching Linux owner fixture built by the adjacent BAR1 recipe. Its checksums cover the Ubuntu kernel, initramfs and NVIDIA module source identity. The second argument is the pinned R610 OpenRM source tree. The third is the Ubuntu Noble amd64 kexec-tools executable extracted from its package. Both the stock and installed modules are usable as senders. Record the exact module ID for each trial.

```sh
bash build.sh "$linux_owner_fixture" "$openrm_source" "$kexec_binary" "$new_stage"
```

The no-GPU standalone control and malformed-manifest control run without physical passthrough. The latter must stop in the receiver before any PCI memory access.

```sh
python3 "$new_stage/vm.py" --cards 0 --native --ovmf "$ovmf" --log "$new_stage/control.serial"
python3 "$new_stage/vm.py" --cards 0 --bad-manifest --ovmf "$ovmf" --log "$new_stage/rejected.serial"
```

Physical runs use DHD’s existing supervised VFIO handoff. Guest slot 06 is the headless card ending in 8c4c and slot 08 ends in d09c. The runner gates each trial on the expected PCI function, device ID, and host driver binding. The sender verifies the GPU UUID. Each serial log is created exclusively. For paired native trials the host checker independently matches each slot’s readback against its sender hash and rejects identical challenges across the two cards.

The paired sender comparison uses directories named `stock` and `installed` below a common staging directory. Its guest window queries the driver’s peer capability while both allocations are live. Peer permission, retention of local bytes, post-handoff command submission, and direct peer DMA are separate measurements.

## DHD results, December 4, 2026

| Receiver and sender | Physical result |
| --- | --- |
| Freestanding receiver, stock R610, 8c4c | Two fresh trials matched their SHA-256 digests. |
| Freestanding receiver, stock R610, 8c4c and d09c together | Both cards matched on both trials. All four challenges were different. |
| Second Linux kernel, before loading a GPU driver | The one-card and paired runs independently repeated the matches twice. |
| Freestanding receiver, matched installed and stock senders | Both local digests matched in each arm. Installed R610 reported PCI peer read/write status 0/0 before the jump. Upstream R610 reported 5/5. Both receivers saw PCI bus mastering disabled. |
| Stock driver reopen | The driverless CPU read matched first. The subsequent GPU open returned EIO. R610 logged a GSP boot timeout (0x65). A separate receiver reported no function reset method. |

The native tests establish local retention and CPU access to the original device memory. Post-handoff GPU command submission and direct GPU-to-GPU DMA await separate evidence. The first paired standalone attempt stopped at the Linux sender on d09c. DHD recovered after a reboot, completed the paired repeat and sender comparison, and restored all five GPUs. The diagnostic receiver’s `reset methods=none` applies to the guest PCI function in this configuration.

[Standalone serials, driver comparison, diagnostics and image checksums](evidence/)

### Dedicated PCIe root ports and a receiving Linux driver

Placing each GPU and its audio function under a dedicated virtual PCIe root port exposed endpoint FLR. The bridge reset failed and the no-reset control reproduced the GSP timeout. Endpoint FLR allowed the receiving stock R610 driver to reopen the device. After reset, driver initialization and reallocation, the same local 8 KiB range read back as zeros. The trial does not distinguish which operation cleared the bytes.

On the two-card run the receiver verified each sender digest before reset. After per-device FLR, stock R610 and its matching UVM module ran a cubin on both devices. Each GPU transformed and verified 256 fresh 32-bit inputs. The RM pair query returned flags 0 and status 5 for read, write, PCI and BAR1. CUDA reported peer access unavailable in both directions. No direct peer payload was submitted. The five host GPUs returned to Linux.

To repeat, pass the path to the matching stock nvidia-uvm.ko as the fifth argument to `build.sh`. Run `vm.py --port flr --cards 2 --require-compute` in the built stage with its OVMF and fresh log arguments. [Physical serial](evidence/port-pair.serial) · [Guest images](evidence/port-pair-images.sha256) · [Host restoration](evidence/port-pair-restoration.txt).

For a receiving driver that advertises peer access, add `--peer-payload` to the two-card FLR command. Each advertised direction enables access through the CUDA driver API. A kernel on the initiating GPU reads 256 words from a fresh allocation on the other GPU and writes 256 words into a separate allocation there. Each allocation owner checks both sources, all destinations and their guards. A separate CUDA peer-copy call writes 1,024 bytes to a third destination. Its receipt verifies the copied bytes. The driver selects the transport. Directions reporting zero capability skip both operations. This experiment uses allocations created after reset. The sender's original 8 KiB digest is checked before reset.

Run `python3 -B -m unittest discover -p 'test_*.py'` for the CPU driver and serial receipt controls. They exercise both asymmetric capability combinations, both supported, both unavailable, and corruption of sources, destinations and guards.
