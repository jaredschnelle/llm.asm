# Four-GPU Qwen Flash Next UEFI checkpoint

This development image runs four opening prompt tokens through the first
DeltaNet attention sublayer, feed-forward input mixer, router, routed and shared
experts, and final residual update on four physical RTX 3090s under QEMU/OVMF.
Layer 1 uses those live residuals and quantized rows from the stock checkpoint
to compute its learned n-gram injection, attention input mixer and rank-local
DeltaNet output projection.
It checks the live device values against a separate
Chevron Linux run. It also checks deferred recurrent state at widths two and one.
The end-to-end model loop, generated tokens, speculative decoding, and throughput
measurements are pending.

## Assemble the tested image

Use Python 3.11 or newer and NASM on Linux. The `firmware` directory contains
the changed assembly sources. The other includes come from `00-engine/baremetal`
in this repository. Supply the generated input directory from the experiment.
`inputs.json` identifies each kernel, generated include, packed tensor, and
comparison fixture by length and SHA-256. Model and firmware payloads stay on
the build machine.

```sh
python3 build.py /path/to/generated/build /path/to/new/BOOTX64.EFI
bash ../../tests/pair_media.sh /path/to/gsp_ga10x.bin /path/to/new/BOOTX64.EFI /path/to/guest.iso
```

The EFI builder checks the complete artifact against the tested binary. The media
script sizes the FAT image for the actual EFI and GSP files and uses mtools and xorriso.

## Run the serial checks

Use `check_guest.py` with the same read-only checkpoint VMDK and its extent files,
the OVMF directory, and a fresh serial-log path. The hardware path expects the
four chosen GPUs already bound to VFIO. The host supplies its own driver handoff
and restoration. Firmware computes the 64 row addresses for the opening tokens,
reads the quantized rows from the checkpoint disk, and retains them in guest RAM.
After ExitBootServices it rechecks each row ID and converts its 160 values to BF16.
The test boots the guest twice and requests ACPI shutdown.

```sh
python3 check_guest.py --tcg --four --qfn --dn-conv --iso guest.iso \
  --ovmf /path/to/OVMF --model-disk /path/to/checkpoint.vmdk --log control.serial
python3 check_guest.py --four --qfn --dn-conv --reverse-declarations --iso guest.iso \
  --ovmf /path/to/OVMF --model-disk /path/to/checkpoint.vmdk --log physical.serial \
  --gpus 0000:84:00.0 0000:81:00.0 0000:83:00.0 0000:82:00.0
```

The four BDFs are the tested DHD topology. The first command checks image boot
and the zero-device path. The second checks the four-rank data path.

## Reference data and previous checkpoints

`reference/` holds the packers and Linux/CUDA comparators for resident
embeddings, DeltaNet, sparse attention, routing, and the feed-forward mixer.
The CUDA comparators use the corresponding installed Chevron source, library,
and SM86 kernels. `recipes/` preserves the assembly and image-generation steps
used on DHD, including their historical staging paths.

On two physical boots the guest matched all four ranks through the opening
DeltaNet reduction, then matched 40,960 updated feed-forward residual values,
16 gates, 10,240 BF16 activations, 10,240 FP16 activations, and 10,240 cleared
accumulator words per rank and boot. On the same live activations the guest
matched all 2,112 router logits, 40 selected expert IDs and weights, four
shared-expert gates, and the descriptors and row weights for 200 routed/shared
group jobs across the four ranks on each boot. The stock gate/up and down kernels
executed 49, 54, 48, and 49 group jobs on the four ranks, respectively. All
10,240 FP32 partial output words per rank matched Chevron bit for bit on both boots.

The guest exchanges those partials using the GPUs’ copy engines and shared
guest RAM. Each card runs the BF16 wire reduction and stock 512-thread
`k_hc_write` kernel. The verifier checks 10,240 summed FP32 values, 40,960
residual values and 10,240 cleared accumulator words on each GPU. The Linux
reference also checks the stock residual flush against an independent FP32 FMA.

On two consecutive guest boots, all four GPUs matched Chevron through the
layer 1 n-gram key and value projections, gate, and convolution. Each GPU
matched all 40,960 output residual values and 40,960 pending history values.
The nine committed history rows remained zero as required for this deferred
four-token update. A separate stock Chevron run captured all 48 layer outputs
for the same four tokens. Its first layer matched all 40,960 words of the
layer 0 reference used in the guest. Later layer outputs are Linux references.

The DeltaNet runner reads each rank's packed input and output projection matrices
from the model disk by tensor key. The descriptor selects its mixer, local
parameters, and persistent state buffer. For this opening window it initializes
the layer's convolution and recurrent histories and uses sequence step one.
The complete four-card check passed twice after aligning the output projection's
packed FP16 input to the 128-byte boundary required by Chevron's `gemv_w4h`.
Each rank matched nine buffers, including the recurrent output and all 10,240
FP32 words in the partial attention output. Layer 1 reduction and MoE remain pending.

`reference/trace_opening.py` adds intermediate readbacks to a private copy
of the same stock Chevron sources. For the reference run, build Flash-Next
with SM86 and grid-constant kernels, set `QFN_OPENING_TRACE` to a new empty
directory, and use the same eager four-row GEMV settings as the stock run.
`verify_opening_trace.py` compares all 48 full layer outputs against the
unmodified CLI and compares the four post-PLE residuals against the separate
Linux PLE reference. These diagnostic readbacks are excluded from timing.
