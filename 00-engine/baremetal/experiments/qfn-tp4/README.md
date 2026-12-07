# Four-GPU Qwen Flash Next UEFI checkpoint

This development image runs four opening prompt tokens through the first
DeltaNet attention sublayer, feed-forward input mixer, router, routed and shared
experts, and final residual update on four physical RTX 3090s under QEMU/OVMF.
Layer 1 uses those live residuals and quantized rows from the stock checkpoint
to compute its n-gram injection, DeltaNet attention, and routed/shared experts
through the final residual update. Layer 2 uses the same DeltaNet and MoE
driver with its own weights, expert placement and history. Layer 3 runs
sparse attention on that live residual and completes its own MoE update.
It checks the live device values against a separate
Chevron Linux run. It also checks deferred recurrent state at widths two and one.
The current image continues through the complete 48-layer trunk. The output
head, generated tokens, speculative decoding, and throughput measurements
are pending.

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

Use `check_guest.py` with the read-only model and expert VMDKs and their extent
files, the OVMF directory, and a fresh serial-log path. To expose the verified
layer packs, run `python3 recipes/open-moe/expert_disk.py /path/to/packed /new/media`
on the machine that holds their `L00` through `L47` and `mtp` directories.
Then run `recipes/trunk/trunk_media.py` with the stock trace, mixer, DeltaNet,
sparse projection, sparse normalization and expert media directories and a
new output directory. Supply the resulting `trunk.vmdk` as the expert disk.
The hardware path expects the
four chosen GPUs already bound to VFIO. The host supplies its own driver handoff
and restoration. Firmware computes the 64 row addresses for the opening tokens,
reads the quantized rows from the checkpoint disk, and retains them in guest RAM.
After ExitBootServices it rechecks each row ID and converts its 160 values to BF16.
The test boots the guest twice and requests ACPI shutdown.

The expert disk contains 63,707,212,800 bytes of immutable packed weights.
Its header describes 2,565 groups per layer and 506,880 bytes per group. The
guest owns the buffers and descriptors for a polling virtio split queue. It
checks four group CRCs after ExitBootServices, then reads the groups selected
by the GPU router. The QEMU disk is read-only and the guest issues block reads.
The modern PCI transport and block request format follow the
[OASIS Virtio 1.2 specification](https://docs.oasis-open.org/virtio/virtio/v1.2/virtio-v1.2.html).

```sh
python3 check_guest.py --tcg --four --qfn --dn-conv --iso guest.iso \
  --ovmf /path/to/OVMF --model-disk /path/to/checkpoint.vmdk --expert-disk /new/trunk/trunk.vmdk --log control.serial
python3 check_guest.py --four --qfn --dn-conv --reverse-declarations --iso guest.iso \
  --ovmf /path/to/OVMF --model-disk /path/to/checkpoint.vmdk --expert-disk /new/trunk/trunk.vmdk --log physical.serial \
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
FP32 words in the partial attention output.

`reference/trace_opening.py` adds intermediate readbacks to a private copy
of the same stock Chevron sources. For the reference run, build Flash-Next
with SM86 and grid-constant kernels, set `QFN_OPENING_TRACE` to a new empty
directory, and use the same eager four-row GEMV settings as the stock run.
`verify_opening_trace.py` compares all 48 full layer outputs against the
unmodified CLI and compares the four post-PLE residuals against the separate
Linux PLE reference. These diagnostic readbacks are excluded from timing.

On two UEFI boots all four GPUs matched the stock layer 1 attention reduction,
MLP input mixer, router choices, expert partials, expert reduction, and final
residual. Ranks 0–3 issued 35, 36, 35, and 34 expert group reads respectively.
Each rank matched all 40,960 FP32 exit words against the stock model's layer 1
output (SHA-256 `0ad749ea6417960503cfe1136d487fc8026b8277d6a7d6d70f766214c53758bd`).
The host-side `reference/verify_trunk_reductions.cpp` also reproduced 36
DeltaNet and 48 expert wire sums from Linux rank partials and all 1,966,080
Linux layer-exit words from the opening trace using FP32 FMA.

The descriptor-driven guest subsequently completed layers 0 through 2 on
all four GPUs on two consecutive boots. For layer 2, ranks 0–3 requested
42, 42, 40 and 46 expert groups. All 40,960 FP32 residual words on each
card matched stock layer 2 (SHA-256
`febce5d56f3458ff96aad7beabcd6e5c9ec1bbdcfd36534a532c6204f7ac96b0`).
The extended Linux trace includes all 12 sparse-attention output partials
and reproduces their 12 wire sums on each rank.

All four GPUs subsequently matched through layer 3 on two UEFI boots.
The attention mixer and both projections consumed the live layer 2 exit.
The guest checked queries after RoPE, index queries and tail, the pooled
index key, and the first four FP8 key/value rows and scales on their
owner. It exchanged query slices and per-rank softmax partials through
guest RAM and ran the stock FP16 tensor-core arithmetic for the four
causal rows, followed by the output projection and MoE. The final 40,960
FP32 words on each rank matched the stock layer 3 digest
`524ae5371db6a4999853dea5b5af077a4ac9ce3b1f29b50700dfcb5377700b7b`.
The opening fits one 16-key tile. Longer KV histories and sparse block
selection across the 2,051/2,052 boundary remain separate checks.

`recipes/opening-layers/opening_sparse_kernels.py` takes a local Chevron
source checkout, a checkpoint directory and an output directory. It
generates the single-tile decode kernels, keeps each logical rank's six
Q heads, and uses the stock 512-position ownership intervals. The CUDA
control in `verify_sparse_opening.cu` takes the generated kernel directory
and a four-row stock trace. It matched the combined BF16 outputs of all
four logical ranks for all 12 sparse layers.

## Full 48-layer opening

The guest executes layer 0 and its live layer 1 n-gram injection, then uses
a layer schedule for layers 1–47. It reads each packet after ExitBootServices
into a reusable 80,253,440-byte buffer and checks the packet against the
CRC embedded in the tested EFI. The 47 packets total 2,662,663,680 bytes.
The corresponding per-layer model tensors, rank placement maps and stock
comparison tensors occupy separate fields. GPU pointers come from the guest
driver. All four ranks retain distinct per-layer recurrent and sparse histories.

The complete four-token opening matched stock Chevron on every rank across
two UEFI boots, including the 40,960 FP32 residual words at every layer
exit. The final layer's residual SHA-256 is
`d681c01d4cda8acab335d02646db966db39f030f2a4ae93c8b30b3e1315521a0`.
The runner requires the full-trunk marker on both boots. Use
`recipes/gpu-ple/check_ple_serial.py physical.serial verified.serial --full-trunk`
to verify the ordered per-rank comparisons and guest shutdown in the transcript.
Copies between the four GPUs still pass through guest RAM.

### Stock vocabulary-head reference

After applying `reference/trace_opening.py` to a private stock checkout,
`reference/trace_head.py` adds output-head readbacks for the opening.
Run the four-token stock fixture with `QFN_OPENING_HEAD_TRACE=1` and
`QFN_OPENING_TRACE` set to the trace directory.
`reference/check_head_reference.py RUN` reads `RUN/trace` and the CLI
output in `RUN/run.log`. It verifies that the four rank maps cover every
vocabulary ID exactly once, checks 993,280 logits for finiteness, and
independently reconstructs each local and global winner. The Linux CLI
emitted token 248046.

### First stock UEFI output token

For opening IDs 248045, 846, 198 and 74194 the four-GPU guest emitted
248046 on two consecutive physical boots. On every rank the final mixer
consumed the live layer 47 residual and matched the stock BF16 activation.
The guest streamed 40 W8 weight tiles per vocabulary shard, computed all
993,280 logits across four input rows and matched their FP32 bit patterns.
The stock local argmax ran on each GPU. Each received the four ranks'
winners through guest RAM and ran the stock final argmax. The four ranks
reported the same next ID read back from their own device output buffers.

The vocabulary projection uses one warp per block for the full 62,080-row
shard. Retaining that launch width for each streamed tile preserves the
stock accumulation order. A five-warp control differed in the first logit
by one FP32 unit in the last place.

`recipes/output-head/head_media.py` appends the rank-major weights to
the trunk disk and separates the token maps from the Linux comparison
tensors. Its arguments are the trunk media directory, stock trace run,
packed mixers, stock ops cubin and new media directory, in that order.
The verified serial checker takes the hardware log, a new output file,
the trunk checker and `--token 248046`. This opening test emits one
continuation token. Long-history parity, continued generation and the
comparable throughput benchmark are separate checkpoints.

### Stock sparse-history boundary reference

The layer 3 reference uses an archived 2,050-token input and three ordinary
greedy outputs with four GPUs and RAM-backed KV. Both the traced CLI and
the separate control CLI produced 220, 16 and 20 using `FLASH_PF=0`.
The trace captures logical key and value rows through the stock reader's
block mapping, along with projections, pooled index keys, block IDs and
attention outputs. All previous logical KV rows and completed pooled keys
were byte-identical across the transition. At 2,051 visible tokens all
keys were eligible. At 2,052 the selector retained 512 of 513 full blocks
and excluded logical rank 1's local block 22.

Use `reference/trace_sparse_boundary.py` with the instrumented stock
source and a fresh output source file. Compile that file using the stock
target's compiler flags and link it with its other unchanged objects.
`reference/run_sparse_boundary.py` runs the stock and traced CLIs on
DHD. `reference/check_sparse_boundary.py` checks both continuations,
per-rank buffer sizes, retained history and the sparse selection.
An initial capture with bulk prefill produced a different continuation
from its control and was excluded.

### Physical layer 3 sparse-history check

Four passed-through 3090s reproduced the layer 3 projections, updated KV,
block selection and final attention output on two UEFI boots at both 2,051
and 2,052 visible tokens. Each rank matched all 2,560 FP32 output words at
each position. This operator test imports the preceding logical KV history,
index history and two stock layer inputs. The guest projects each input,
adds its own new cache entry and computes attention. Replaying an entire
long prompt in the guest is a separate token-parity test.

`recipes/sparse-boundary/` contains the seven kernels, their Linux control,
fixture builder, guest staging recipe and serial verifier. Run
`check_boundary_serial.py` with the output-head and trunk verifiers and
`--token 248046`. The physical transcript SHA-256 is
`5bedb71b580dbf98621dc1dcd899361c0e872f09e4c1f17ddc8ff53db3783f0e`.

`recipes/trunk/pack_router_head.py` reads the original checkpoint, the
SM86 reciprocal table and the stock trunk and head comparison directories.
Put `reference/` on `PYTHONPATH`. The 48 packed routers, four vocabulary
shards and token maps matched 712,519,680 stock bytes. Pass the packer's
output directory to either media builder with `--packed`. All 47 streamed
trunk packet hashes and the vocabulary disk extents reproduced the guest
test media exactly.

### Stock single-token decode references

`reference/run_decode_reference.py` captures the four-token opening and two
archived 1,094-token prompts using two Linux CLIs with drafting disabled.
The eager configuration produced opening IDs 248046 and 198. Its two long
continuations differed from the archived December stock server. Use
`reference/compare_decode_archive.py` to locate the first divergent ID.

`reference/replay_november_cli.py` loads the pinned November library,
November logical rank order, expert kernel settings and copy-engine
transport. It checks both 512-token continuations against the original
responses preserved in the December pinned-server replay, including exact
retokenization. This is the stock target for the November comparison.
The later December stock0/stock3 server uses different output sequences.
On two four-card boots the guest carried its first emitted ID, 248046, into
ordinary single-row decode. The input embedding and all 16 n-gram lookups
matched the stock run. All ranks matched the layer 0 mixer, committed
convolution and recurrent state, gated normalization and output projection.
The isolated opening diagnostic starts its recurrence at step zero. Its
two pending banks are exchanged when handing state to the stock step counter.
The complete one-row decode then matched the stock residual in all 48 layers
and all 248,320 vocabulary logits across the four shards. All four cards
selected token 198 from the saved state on two boots. The four-rank
reductions in these checks use guest RAM as an intermediate buffer.
Both archived long-prompt token streams and stock MTP3 remain open.

The next image continued the same request for eight greedy outputs. Both
physical boots matched the two independent Linux runs on every rank:
`248046 198 248045 74455 198 248068 198 760`. The guest uses each distributed
prediction as its next input. It advances the absolute position, commits
one row per step, and reuses each layer's KV and recurrent state. Only the
host serial checker receives the expected sequence for the six later rows.

On the two archived 1,094-token prompts a Linux schedule control isolated
which prefill the guest needs. With the pinned November library, launch
settings, rank order and drafting disabled, original batched prefill
reproduced all 512 IDs for each prompt. Processing the first four prompt
tokens together and the remainder individually first diverged at output
21 for rank-0 and output 91 for rank-1 (one-based). Both runs used identical
greedy decode after prefill. See `reference/prompt_schedule_reference.py`.

### First stock batched prefill mixer

The standalone probe in `recipes/batched-prefill/` takes the first 512 IDs
of each November prompt and constructs the input residuals from the resident
checkpoint embedding table. It dispatches the four stock SM86 kernels for
the layer 0 attention hyperconnection mixer. On two guest boots, all four
RTX 3090s matched seven complete Linux arrays for each prompt, including
the BF16 and FP16 projections consumed by the next operator. The run used
the same read-only model and expert disks as the eight-token decode image.

`reference/trace_batch_opening.py` captures the comparison arrays from the
pinned Linux runtime and checks that the full 512-token responses still
match on both prompts. In a fresh staging directory, copy the files from
`recipes/batched-prefill/` and run `python3 stage_batch_mixer.py GREEDY_STAGE
CAPTURE_DIR NOVEMBER_REFERENCE_DIR STOCK_SM86_CUBIN` on DHD. The inputs are
the existing eight-token staging tree, the Linux trace directory, the saved
prompt IDs and the cubin extracted from the pinned build. The recipe writes
a separate EFI image, ISO and guest runner. Use `check_batch_mixer.py SERIAL
DESTINATION` to verify the final two physical guest boots.

The optional quantizer takes the BF16 output of this same mixer. For each
512-by-2,560 input it checks every packed INT8 activation, every tiled
scale/correction record, the stream-K work counter and three trailing
guards. The scalar reference and the November SM86 CUDA kernel agreed on
both prompts. The four-rank UEFI guest then agreed on two physical boots.

To create the inputs, put `reference` and `recipes/sparse-boundary` on
`PYTHONPATH` and run `reference/reference_batch_quant.py` with the Linux
DeltaNet launch capture directory, the pinned `gemm.sm_86.cubin` and a new
output directory, as positional arguments. Pass this new directory and the
same GEMM cubin as the last two arguments to `stage_batch_mixer.py` to build
the extended image. Use the checker's `--quant` flag for its serial log.

The next image feeds the live INT8 values into November's 82-block
stream-K input projection and its reduction kernel. It uses the existing
rank-local checkpoint weights and compares all 512-by-4,096 FP32 elements
on each of the four ranks with the independent Linux trace. Both historical
prompts passed on two guest boots. The compute descriptor includes the
kernel's named barriers and a 128-byte-aligned allocation covering static,
dynamic and driver-reserved shared memory.

`reference/verify_batch_projection.py` replays the same two kernels on
Linux given the DeltaNet capture, checked quantizer directory, guest W4
fixture and pinned GEMM cubin. To build the projection guest, append
the DeltaNet capture directory to the quantizer build arguments, then
use `check_batch_mixer.py --projection` on the resulting physical serial.

To run the rest of the first 512-row DeltaNet batch, append the pinned
`dn_chunk.sm_86.cubin` and the decode image's `media/decode.vmdk` to the
projection build arguments. Use the generated `media/deltanet.vmdk` as
the read-only expert disk with this image. Its extra extents hold nine
stock comparison tensors per prompt and rank. The kernels consume the
live projection, checkpoint parameters and state. The guest reads each
comparison tensor after the corresponding calculation.

The batch includes W16 gates, causal convolution and its history,
normalized Q/K and decay, chunked recurrent state and output,
BF16 gated normalization and the W4A8 rank-local output projection.
The latter uses the compute channel's per-thread local memory for a
32-byte spill frame. Use `check_batch_mixer.py --deltanet SERIAL DESTINATION`
to verify both prompts on all four ranks across a reboot. The subsequent
tensor-parallel sum and residual update have their own checks.

For the batched attention residual, append the directory containing
`layer-exit.json` from `reference/trace_batch_layer_exit.py` to those
arguments. Append `--ffn` to also feed the updated residual into the
checkpoint's feed-forward mixer. Use the newly generated read-only disk.
Each GPU contributes 512 rank-local output rows through the shared guest
RAM transport. On two boots all four GPUs reproduced the 5,242,880 FP32
residual words per prompt. Their 512 rows of FP32 injection gates and
BF16 and FP16 expert inputs also matched on both November prompts.
Use the serial checker's `--residual` or `--ffn` for the matching image.

Use `trace_batch_layer_exit.py --router` to capture the batched expert
choices alongside the existing residuals. Its independent checks cover
the sorted top ten experts and routing weights for every prompt row.
Use this capture as the last positional argument to the guest builder
and append `--router`. After its feed-forward mixer, each GPU runs the
stock row quantizer, W8 router matrix and top-k kernel. The serial checker
accepts `--router`. The first 512 rows of each November prompt matched
all 270,336 logits, 5,120 expert IDs and weights, and 512 shared gates
on every physical GPU across two guest boots.

Append `--experts REPORT` in place of `--router` to include the batched
experts. Generate REPORT with `reference/verify_batch_experts.py --report`.
The builder checks the layer-zero weights, stock GPU code and reference
capture against that report. Each GPU constructs its jobs from the live
router results. The guest checks the count, runs the stock gate/up and down
projections and compares every rank-local output. The four-rank reduction
then consumes those outputs through shared guest RAM. All four GPUs matched
the 5,242,880 FP32 words at the layer-zero exit for the first 512 rows of
each November prompt on two physical boots. Use
`check_batch_mixer.py --experts SERIAL DESTINATION` to check the transcript.

For a two-chunk layer-zero guest, keep the expert arguments and append
`--two-chunks DIRECTORY`. Its second-window references are `mixer-512/`,
`chunk-512/`, `quant-512/` and `experts-512.json`. Build the chunk reference
from the position-aware DeltaNet and mixer captures with
`reference/prepare_chunk_reference.py 512 CAPTURE MIXER DESTINATION`.
The first two 512-row windows run consecutively for each November prompt.
Each rank preserves its own live convolution history and recurrent state
between windows. Each new prompt begins with cleared history and state.
Packed comparison extents allow QEMU to open the disk and all VFIO devices
with its default file descriptor limit. Use
`check_batch_mixer.py --two-chunks SERIAL DESTINATION` to check both guest
boots. DHD reproduced all 1,024 layer-zero output rows on each of four
GPUs for each prompt, including both four-rank reductions.

The Linux references accept the short final 70-row window at offset
1,024. Its projection uses the stock single-part W4A8 kernel and the
DeltaNet launch geometry captured for that window. The router and expert
verifiers take `--row-offset 1024`. The Linux replay matched both prompts'
quantized inputs, projection, recurrence, router selections and rank-local
expert partials. The guest results above cover the first 1,024 rows.

`reference/trace_prompt_layers.py` records SHA-256 digests at the input
of each stock attention mixer during prefill. Supply the pinned runtime,
November launch JSON, prompt reference directory, model, CLI, initial mixer
capture, later mixer directory and a fresh output directory. It checks
four-rank agreement at all 48 layers across 512, 512 and 70 rows and
requires all 512 generated token IDs for each prompt to match the archive.

Use `--full-prompts DIRECTORY` in place of `--two-chunks DIRECTORY` to
process the 70-row tail after both full windows. Add `mixer-1024/`,
`chunk-1024/`, `quant-tail/` and `experts-tail.json` to DIRECTORY.
The guest selects the stock 70-row GEMM schedule and retains the live
convolution and recurrent state from row 1,023. The media keeps a fixed
maximum stride between tensor slots. Transfers and comparisons use their
actual lengths, including the padded INT8 scale records.

On two physical guest boots all four ranks matched both full 1,094-row
layer-zero outputs, including 11,202,560 FP32 words per prompt and rank.
Use `check_batch_mixer.py --full-prompts SERIAL DESTINATION` to validate
both boots and all 48 prompt/window/rank layer-exit markers.

To capture the inputs and outputs of layer one's learned n-gram injection,
pass `--ple-exit-capture LAYER_EXIT_CAPTURE` to `trace_prompt_layers.py`.
The trace checks the layer-zero residual, live convolution history across
all three windows, and agreement across the four GPUs for nine fields.
It also requires the two November token continuations to match.

Append `--ple-inputs TRACE_DIRECTORY` after `--full-prompts DIRECTORY` to
make the guest look up all 35,008 n-gram rows on its read-only model disk.
It retains both prompts' computed BF16 vectors for the subsequent layer.
Two device-absent UEFI control boots matched all 5,601,280 BF16 words against
the stock layer-one inputs. The projection and convolution have separate checks.

Pass `--ple-launches` to the stock layer tracer for per-window launch
dimensions, dynamic shared memory and W4A8 projection plans. It requires
the same schedule on every rank and both prompts. Replay the complete
injection on Linux with `reference/verify_batch_ple.py CAPTURE SCHEDULE
PLE_WEIGHTS GEMM_CUBIN FLASH_CUBIN`. The standalone replay matched both
projections, gate, normalized gate, residual and the live convolution
history for both prompts across all three windows, using the guest's
packed weights. The schedule and the per-field hashes are comparison
data for the batched UEFI implementation.

Use `trace_prompt_layers.py --attention-inputs` to save each checked BF16
attention input on rank zero. All 288 layer/window digests from this run
matched the separate digest-only trace over both November prompts.

Append `--ple-gpu PLE_LAUNCH_JSON ATTENTION_INPUT_DIRECTORY` after
`--ple-inputs` to run the complete batched layer-one n-gram injection in
the guest. It uses the live layer-zero residual, the model-disk gathers,
the packed PLE weights, and each GPU's own nine history rows. Both
projections, the gates, the convolution output and history, and the BF16
output of layer one's attention mixer are checked. DHD matched all 1,094
rows for each November prompt on four GPUs across two guest boots.
Validate with `check_batch_mixer.py --ple-gpu SERIAL DESTINATION`.

For the full-prompt layer-one DeltaNet check, generate a stock reference with
`trace_batch_deltanet.py --all-chunks --launches --layer 1` using the all-layer
attention report as the opening. Prepare and replay each of the three windows
using the layer-one checkpoint packet. Supply the qualified capture directory
to `stage_batch_mixer.py --layer1-deltanet` alongside `--ple-gpu`,
`--ple-inputs` and `--full-prompts`. Layer zero and layer one carry independent
convolution histories and recurrent matrices between windows. On four 3090s
both November prompts matched stock through the layer-one rank-local outputs
on two boots. Use `check_batch_mixer.py --layer1-deltanet SERIAL DESTINATION`
to validate all 48 layer-one DeltaNet markers and the underlying comparisons.

To check the stock sequence-parallel boundary for layer one, use
`trace_prompt_layers.py --owner-layer 1` with the November controls. The
observer captures each rank's owned FP32 residuals and mixer outputs, the
expert choices and rank-local partials. It reconstructs the layer-two BF16
input from the owners' permuted FP16 rows and checks each window against the
actual input observed on all four cards. Then run
`verify_owner_residual.py OWNER_CAPTURE PLE_CAPTURE LAYER1_DELTANET OUT`
to reproduce both residual updates using the four rank partials.

Append `--layer1-ffn OWNER_CAPTURE` to the layer-one DeltaNet recipe to
reduce the actual four rank partials, update the FP32 residual and run the
layer-one FFN input mixer. The comparison media reassemble Chevron's owner
slices in token order. Each card compares the full residual, FFN injection,
BF16 hidden rows and the permuted FP16 rows. Both complete November prompts
passed all six windows on two four-card UEFI boots. Verify a saved transcript
with `check_batch_mixer.py --layer1-ffn SERIAL DESTINATION`.

For the layer-one expert reference, add `--owner-router` to
`trace_prompt_layers.py --owner-layer 1`. The observer reads the real owner
logits and the BF16 router input after the FP16 conversion and before the
compressed all-gather. Replay all three offsets with `verify_batch_router.py
--owners` and `verify_batch_experts.py --owners`, using the layer-one
packet and packed groups. Run `prepare_owner_experts.py CAPTURE NORMALIZED`
and save each expert verifier report to `NORMALIZED/counts-OFFSET.json`.
Both prompts matched all router logits, top-10 selections and weights,
shared gates, job lists and four rank-local partials at all three offsets.

Append `--layer1-experts NORMALIZED` after `--layer1-ffn OWNER_CAPTURE`
to verify the full layer-one expert path. The firmware converts the live
permuted FP16 rows to the BF16 values seen by the router, loads the active
layer's expert groups, checks the local partials and reduces them. It also
runs the layer-two attention mixer on the resulting live four-stream residual.
Both 1,094-token prompts matched the archived layer-two attention input
on all four cards across two UEFI boots. Check the saved transcript with
`check_batch_mixer.py --layer1-experts SERIAL DESTINATION`.

Use `trace_prompt_layers.py --sparse-launches` to capture the stock forward
and deferred CUDA dispatches for all twelve sparse layers. Each of the three
windows had one common 20-launch schedule across layers, ranks and both
November prompts. These runs used the tensor-core prefill attention kernel
and completed their combine in the forward call. The pinned CLI reproduced
both 512-token continuations with the passive launch observer enabled.

To stream layer two, append `--stream-layer2 CAPTURE`, where CAPTURE is the
qualified three-window `trace_batch_deltanet.py --all-chunks --launches
--layer 2` output. The guest carries independent recurrent state, requantizes
the gathered BF16 input, runs the ordinary router and experts with layer-two
weights, and checks the live rank-local DeltaNet partials and the gathered
input to sparse layer three. The compact boundary reference avoids another
full set of per-kernel comparison tensors. Both complete November prompts
passed on all four cards twice. Use `check_batch_mixer.py --stream-layer2`.

To check the first sparse layer, capture the completed stock rank-local
tensors with `trace_prompt_layers.py --sparse-launches --sparse-layer 3`.
Use `verify_sparse_projections.py CAPTURE PACKET CONSTANTS FLASH_CUBIN`
to reproduce QKV and index projections from each real input window, and
the output projection from each rank's recorded combined attention rows.
All three projections matched on both full prompts and every rank.

For the Linux half of the full-prompt throughput comparison, run
`reference/paired_linux_baseline.py RUNTIME LAUNCH REFERENCE MODEL OUT` on DHD.
It links a timed copy of the stock CLI against the pinned Chevron library and
runs five fresh-process trials per prompt and decode mode (greedy and MTP3).
The four 225 W cards use guest rank order 84, 81, 83, 82. Each trial times the
first prefill and three warm prefills with prefix caching disabled, then 511
decode tokens following the first output. The JSON includes raw durations,
output hashes, the selected prefill transfers and per-condition medians.

Add `--sparse-internals` to the layer-three launch capture to record each
rank's rotary-normalized Q/K/V rows and local softmax accumulators. Replay
them with `reference/verify_sparse_attention.py CAPTURE PACKET CONSTANTS FLASH_CUBIN`.
This uses four logical ranks in one Linux GPU context. Gathering the six query
heads computed by each owner reproduced every prepared row, local attention
partial and combined BF16 row on both 1,094-token prompts. This verifies the
arithmetic when reusing owner-computed queries. Measure the exchange cost
separately on the four physical cards.

To extend the physical four-GPU full-prompt guest through the first two
sparse projections, append `--sparse-projections CAPTURE` to the
`--stream-layer2` recipe. Each rank projects its live gathered BF16 input
using the stock W8 QKV and W16 index kernels. Both 1,094-token fixtures
passed every output comparison on all four cards on two UEFI boots.
Validate the serial with `check_batch_mixer.py --sparse-projections`.

For a physical row-by-row check of the owner query exchange, use the
seven-field sparse capture with `--sparse-projections CAPTURE --sparse-prepare`.
Each card produces six of the 24 query heads, packs and sends its slice via
the shared guest RAM transport, and retains its own K/V rows. The assembled
rows matched stock on every rank, two full prompts and two physical boots.
Check the serial with `check_batch_mixer.py --sparse-prepare`. For a Linux
preflight use `verify_sparse_attention.py --guest-prep BOUNDARY_CUBIN
--head-copy SPARSE_HEADS_CUBIN --staged` with the usual positional inputs.
It checks the guest preparation and packing kernels, valid FP8 cache rows,
compact sender mailboxes, and all local and combined attention results.

### Four-GPU staged sparse prefill

The four-card guest computes six query heads per card and gathers them before
causal attention. The attention kernel retains Chevron's tensor-core math.
The guest checks sender flags, uses ring slot zero and addresses flat KV storage.
The following stock kernels combine the staged FP16 partials and project the output.
The check compares every rank against the captured FP32 attention, BF16 combined
rows and FP32 projection, including the 70-token tail.

From the batched-prefill recipe directory, run
`python3 build_staged_attention.py CHEVRON_CHECKOUT staged.cubin` with the
configured c3f8ca7 Chevron source tree. The helper checks its input header hash.
Then append `--sparse-attention --through-layer 6` to the sparse-prepare build.
The next three DeltaNet layers use independent states. The guest compares the
actual inputs to layers 4 through 7 with their stock captures.
`check_batch_mixer.py --through-layer 6` verifies both complete physical boots.

The initial four-GPU physical run passed attention, combination and projection
on all four ranks for all 1,094 rows of the first prompt. An absolute marker
pointer corrupted the printed names of the later layer checks. The recipe
uses boot-image-relative label offsets for those messages.

The corrected image passed two UEFI boots in one four-card assignment.
On each boot, all four cards matched the sparse attention, combined rows,
output projection and inputs to layers 4, 5, 6 and 7 in all six windows.
The two 1,094-token prompts each included a 70-token tail. The serial checker
also validates the optional per-rank attention launch diagnostics when present.
After shutdown, all five cards returned to Linux at 225 W with persistence
enabled and the display manager active. This run measures correctness. Full
48-layer throughput is still pending.

The repeated-layer recipe also passed through layer 10 on four physical GPUs.
Both 1,094-token inputs matched Chevron at every layer boundary through the
input to layer 11 on two guest boots. Each sparse layer uses its own KV state,
and each DeltaNet layer retains independent history across prompt windows.
Pass `--through-layer 10` to the firmware builder and the serial checker to
repeat that check. Higher boundaries through the input to layer 47 use the
same per-window comparisons. Full-model token generation and throughput are
separate validation steps.

The four-GPU build with `--through-layer 46` passed two consecutive UEFI
boots in one physical assignment. Both 1,094-token prompts matched Chevron
bit for bit through the input to layer 47. Each boot produced 24 layer-47
input checks across four ranks and the 512-, 512- and 70-row windows.
The guest rebooted after the first pass and shut down after the second.
Linux recovered all five GPU UUIDs at their expected addresses, each at
225 W with persistence enabled, and the display manager was active.
The checked serial transcript for run `pair-vfio-waEj5d` has SHA-256
`318147a22f26da1f373b82f3ecec4076f1767f1b14abec7f3fb20d4bf0190493`.

With `--through-layer 47`, the four GPUs finish all 48 layers and apply the
stock vocabulary head to the last live prompt row. For each of two 1,094-token
prompts the offline checker found a first-token pass on both guest boots.
The four ranks reported token ID 71093 for the first prompt and 2 for the
second on both boots. The default evidence is a correctness trace with
intermediate comparisons enabled. The 512-token decode comparison and
throughput measurements remain pending. Run `pair-vfio-B6O0qw` ended with
a clean guest shutdown and Linux restored all five GPUs. The checked serial
transcript has SHA-256
`b4816cc3f8db75b968d1c9a4b89c6c42276697d506831822b30be49b513a534c`.

After the PCIe slot move, 20 stock Linux timing runs on the same GPU UUIDs
all reproduced the archived 512 output IDs. Median warm prefill and total
decode rates in tokens/s, respectively, were 4908.75/174.69 and
4900.96/174.70 for greedy prompts A and B. With three draft tokens they
were 4733.43/332.35 and 4723.06/374.43. Each cell covers five independent
runs. Linux selected 12 direct peer pulls for prefill in all 20 runs.

The separate diagnostic `reference/trace_full_prompt_decode.py` runs the
two prompts with graphs off and retains the stock library. Supply the
runtime, November launch JSON, reference directory, matched timing
results JSON (alongside its timing CLI), model and a fresh output directory.
On each prompt it records 496 reference tensors across four ranks for
the first ordinary decode row at position 1094. These include all 48
attention inputs per rank, the 36 DeltaNet convolution histories and
recurrent matrices, and the layer-one n-gram row and PLE history. The
observed token transitions were 71093 to 12305 and 2 to 417. The manifest
has SHA-256 `9e8c1e95171bb51985dfa1b4f38da59825321fb82c83803452e4fb1d57b234ae`.

Both four-GPU UEFI boots passed the prefill-to-decode state check for the
two 1,094-token prompts. For each rank the guest compared the live token
embedding, n-gram input, PLE convolution history and all 36 DeltaNet
states and convolution histories against the captured Chevron values.
The distributed first greedy token was 71093 for prompt A and 2 for
prompt B on each boot. Use the full-prompt state recipe and
`check_full_prompt_state.py` to validate the 16 ordered handoff records.
The complete second decode row and the 512-token streams remain open.

### First self-fed decode layers on four GPUs

After each 1,094-token prefill, the native guest fed its distributed greedy
prediction back into the model at position 1,094. The attention inputs to
layers 0–3 matched Chevron on all four GPUs for both prompts on each of
two boots. Each comparison covered 2,560 BF16 values, with 163,840 values
checked in total. Reaching the layer-three mixer exercised the intervening
DeltaNet, MoE reductions and layer-one PLE injection using live model state.
The full second-token prediction is a separate test.

Build this probe with `stage_full_prompt_state.py --decode-prefix`. Decompress
the [two-boot serial](recipes/batched-prefill/evidence/decode-prefix.serial.gz)
and pass it to `check_decode_prefix.py`. The serial SHA-256 is
`328cd2d2d545f316b0057271585ef09877e3617c9e5753258a638bb1d0a34ddb`.
The [restoration record](recipes/batched-prefill/evidence/decode-prefix-restoration.txt)
lists all five GPUs after the test.

The first all-layer attempt matched the attention inputs through layer five
of prompt A. Its first BF16 mismatch was at layer six. A comparison of eight
intermediate buffers located an earlier FP32 discrepancy in layer zero's
rank-local mixture-of-experts output. Disabling the one-warp down projection
in the November Linux runtime reproduced all 24 recorded first differing
expert words across layers zero through five. The original archive enables
both `FLASH_MOE_DN_1W` and `STARGATE_MOE_DN32`. The full-prompt decode
recipe now launches the archived one-warp SM86 kernel for these rows.
The physical two-boot result for that change is tracked separately.
[Intermediate comparisons](recipes/batched-prefill/evidence/decode-expert-legacy.serial.gz)
and [Linux control receipt](recipes/batched-prefill/evidence/decode-expert-control.txt).

### Second greedy token from the full prompts

On each of two UEFI boots, all four RTX 3090s agreed on the first two
tokens for both 1,094-token prompts. Prompt A produced 71093 followed by
12305. Prompt B produced 2 followed by 417. Both pairs match the archived
Chevron continuations. Each second token was computed from the preceding
prediction and the live prefill state.

On each boot, 384 layer/rank comparisons covered the 2,560 BF16 attention
inputs at every layer. All 448 intermediate buffer comparisons in layers
0 through 6 also matched, including every rank's local expert output.
Decompress the [physical serial](recipes/batched-prefill/evidence/decode-row.serial.gz)
and run `check_decode_row.py --details <serial>` to verify both boots.
DHD then restored all five GPUs at 225 W with GNOME on the card ending in
6369. [Host restoration record](recipes/batched-prefill/evidence/decode-row-restoration.txt).

### Fast two-boot verification

The default four-rank verifier compares every FP32 value in all four final vocabulary shards after trunk layer 47. It runs two archived prompts on two guest boots. Each rank issues one fenced C7B5 copy of its 62,080 logits into preallocated coherent guest RAM. The host reads the same RAM pages through a read-only mapping while the guest holds the buffer. A passing prediction transfers 993,280 bytes across the four cards. The check rejects missing, repeated, truncated or nonfinite output. Set both tolerances to zero for exact numerical equality. The report also records how many shards are byte-identical.

The 64-token smoke uses the first 64 IDs of each archived prompt, executes all 48 layers and evaluates its own Chevron reference at position 63. The full test uses all 1,094 IDs and by default compares predictions at positions 1,093 and 1,094. The output position and vocabulary permutation are local to the pinned rank order.

Prepare stock fixtures on the four headless Linux cards. The runtime directory, launch JSON, November reference directory, paired baseline JSON and model directory are the same inputs used by the historical replay.

```bash
nvcc -std=c++17 -O2 -arch=sm_86 --expt-relaxed-constexpr -shared -Xcompiler=-fPIC \
  -cudart shared -I"$runtime/src/flash" -I"$runtime/src" stock_capture.cu -ldl -o stock_capture.so
python3 capture_logits.py "$runtime" "$launch" "$archive" "$baseline" "$model" \
  "$PWD/stock_capture.so" "$work/ref64" --length 64 --outputs 1
python3 capture_logits.py "$runtime" "$launch" "$archive" "$baseline" "$model" \
  "$PWD/stock_capture.so" "$work/ref1094" --length 1094 --outputs 2
```

Build each image through the existing staging entry point. A previously staged four-rank decode image can serve as the parent for both builds.

```bash
python3 stage_full_prompt_state.py --smoke --logits-reference "$work/ref64" \
  "$parent" "$decode_capture" "$work/smoke"
python3 stage_full_prompt_state.py --logits-reference "$work/ref1094" \
  "$parent" "$decode_capture" "$work/full"
```

Use each output’s `reload` directory with the existing DHD four-card supervisor and its `--dn-conv-b7-first` rank map. The serial log’s sibling `.verification.json` records forward wall time, copy submission through fence, opening the host view, and host numerical comparison in seconds per prompt and boot. The forward timer includes PLE gathering, weight loads, compute and functional collectives. GPU initialization and waiting for verification acknowledgements fall outside that timer.

A failed logit check triggers diagnostic reboots for the affected prompt. Depths 0 through 47 compare row fingerprints at the attention inputs. Depth 48 checks the normalized input to the vocabulary head. The stock fixture contains one CRC32 per BF16 row at each checkpoint. The guest reads intermediate tensors only at the selected depth on diagnostic boots. Bisection reports adjacent matching and mismatching boundaries. A CRC32 match is a fingerprint, and an earlier numerical discrepancy can reconverge. For exhaustive inspection the older verifier is available with `--exhaustive --decode-row`.

The no-GPU integration control can also inject a wrong non-winning logit. Run `python3 protocol_control.py SMOKE_STAGE NEW_CONTROL_DIR` to exercise two passing boots and an automatic search for the injected boundary between layers 36 and 37.

## Chevron weight placement and the resident UEFI path

The November DHD benchmark used four-way tensor parallelism. Every rank participated in every target layer, the vocabulary head and the MTP draft layer. At startup Chevron split each expert into five groups and assigned those groups to rank-local slots. Calling the November library's own `make_plan` and comparing it with the UEFI image confirmed the same owner and local index for all 125,685 groups. The packed expert shards require 14.83–14.85 GiB per rank across all 49 layers. The [expert layout](recipes/batched-prefill/evidence/4a-expert-residency-layout.json) records the byte offsets.

The server startup logs for both November transports record all 30,720 routed trunk groups per rank in VRAM and zero host-backed experts. The copy-engine run used 19.79–19.81 GB per rank for weights and state and had 4.29–4.38 GiB free. These are measured Linux allocations. The guest must account for its own state, scratch and driver allocations on each card. The [source and run evidence](recipes/batched-prefill/evidence/4a-chevron-weight-residency.json) identifies the local November source files by hash, since that checkout includes changes beyond its Git revision.

| Data | Chevron startup and inference | UEFI port |
| --- | --- | --- |
| Target and draft experts | `flash.cu` implements `Worker::load`, `load_deferred_groups` and `load_groups`. Each layer retains its packed weights and group map. Decode dispatches jobs using that layer’s pointers. | Load the existing packed groups once into persistent, rank-local pools through supported allocations. Use the layer base and local slot in prefill, target decode and draft decode. Retire the shared `BJ_GROUPS` weight window and the per-job `vb_group` uploads on this path. |
| Attention, mixers, routers and vocabulary heads | The worker stores rank-specific packed projections, router weights, head weights and layer-one PLE projections during load. | Bind permanent device addresses in the kernel descriptors. Move immutable reads and checksums in `tr_load`, `hd_load` and the draft-head loader into startup. Separate packed weights from mutable KV/DeltaNet histories, activation buffers and comparison fixtures. |
| Token embeddings and PLE | The token embedding table is host-accessible. The November server used `FLASH_NGRAM_PIN=0` and an INT8 file mapping. All 12,656,316 PLE pages were resident after preload. Prefill gathers from the host table. Speculative decode requests 162-byte rows, and `Worker::start_ngram_stage` copies the requested rows into a small mapped buffer. | Keep the existing guest-resident token embeddings. The verifier’s `--resident-ple` build option routes dynamic lookups through a read-only 64 GiB QEMU shared-memory device holding the 51,840,267,624-byte table. The guest keeps its existing hash, BF16 conversion and GPU projection math. |

For a resident PLE image, supply `--resident-ple` to `stage_full_prompt_state.py` in final-logit mode. Use the repository’s `00-engine/baremetal/tests/prepare_ple_ram.py` to prepare the verified tmpfs table. The generated pair wrapper expects the table at `reload/table`. A direct `pair_3090.py` invocation requires `--ple-table`. The same table can serve both boots. The complete timing-image EFI passed two software-emulated boots without assigned GPUs, including its live post-boot lookup. The separately assembled gather matched all 5,601,280 Chevron BF16 values across both 1,094-token prompts and all 128 shards.

Full target/draft resident-PLE builds also compile a startup expert loader. Given a boot-lifetime allocation for a rank, it reads each owned group once into guest RAM, stages the complete 506,880 bytes, submits one fenced copy, and publishes the layer bases after the last successful copy. Running the loader again with the same bound allocation submits zero copies. The host harness checked all 125,685 source sectors and 64-bit destinations against November's four-rank planner, with failures injected into disk reads and copy completion. Six real groups from the first target layer, last target layer, and draft matched the staging buffer byte for byte. Physical startup still needs to supply the allocations, call the loader, and pass its returned layer bases into the prefill and decode job builders. The currently running physical image streams weights.

The next hardware milestone is a short resident-weight decode on the four headless GPUs. Record actual allocated bytes by rank, complete and fence all preload copies, then measure from the first generated token. Require correct logits and emitted IDs, zero reads on both guest model devices, and zero uploads of immutable weights through prefill and decode. Count activation transfers, PLE rows and cross-rank reductions separately. Report the number of generated tokens and elapsed decode time before repeating the full November benchmark.

For the first resident performance measurement, build with `--mtp-prefill-reply-tokens 16`, the existing full November reply archive, and one prefill pass. Each prompt still has 1,094 input tokens. The verifier checks the 16-token archived prefix and the final logit shards. The decode interval covers 15 tokens after the seed. Warm timing begins at the acceptance boundary after four further tokens, and the report records the actual number skipped. The 512-token benchmark keeps its 32-token warm-up. Short runs also capture QEMU read bytes and read operations on both guest model devices from the verifier's ready handshake through completion of both prompts on each boot. A zero read count can coexist with weight uploads from RAM. Require an independent zero immutable-weight upload count and persistent allocations throughout inference before accepting a resident speed.

The local VRAM capacity control runs before compute initialization on each headless GPU. Build it with `stage_resident_capacity.py PLACEMENT_IMAGE MODEL_IMAGE OUTPUT`. It asks the existing resource-manager client for three ordinary, allocator-placed local objects in succession. The sizes are 64 KiB, the largest packed expert layer on that rank, and the complete target-plus-draft expert pool on that rank. Every successful request must release its handle before the next one. The guest exits after the fourth GPU and reports the allocation outcomes as well as the original framebuffer region attributes. This measures single-object capacity. An explicit refusal at one size leaves multi-allocation capacity unresolved.

NVIDIA's corresponding R610 host memory manager marks regions with nonzero reserved size as reserved and omits reserved and internal regions when registering pages with its physical memory allocator. The region output preserves those fields for evaluating the host-managed allocation path. [GSP region import](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/gpu/mem_mgr/mem_mgr_gsp_client.c#L79-L105) · [Host framebuffer allocator](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/gpu/mem_mgr/mem_mgr.c#L3471-L3598)
