# Draft input weights

Chevron's November MTP worker opens `mtp.safetensors` and then
`mtp-int4.safetensors`. Its input projection matrices come from the BF16
checkpoint and are repacked as W8 for inference. The two pre-projection
normalization vectors are also BF16. The embedding branch normalizes
2,560 values and the hidden branch normalizes 10,240 values, covering four
residual channels. Each projection has 2,560 rows and 2,560 columns.

Use the offline packer with the same SM86 reciprocal table as the trunk
QSA packer. The resulting files total 13,337,600 bytes. Two independent
packs produced the same [file and source hashes](input-weights.json).

```sh
python3 reference/pack_mtp_inputs.py MODEL NEW_OUTPUT sm86-rcp.f32
```

To compare the entire pack with the November CUDA implementation, build
`reference/check_attention.cu` against that runtime and select a headless
3090 by PCI address. The checker calls the stock quantizer for both matrices
and reads the normalization bytes through the stock checkpoint loader.

```sh
./check-attention --mtp-inputs MODEL OUTPUT 0000:81:00.0
```

## Checking draft FC rows during prefill

The final-logit guest can also compare the first and last rows of each draft
FC tile against a Chevron projection capture. Pass these options to
`recipes/batched-prefill/stage_full_prompt_state.py` alongside the prompt
and logit reference arguments. Staging the capture requires NumPy.

```sh
--mtp-prefill-inputs NORM_AND_FC_WEIGHTS PROJECTION_BUILD \
--mtp-prefill-fc --mtp-projection-reference STOCK_CAPTURE \
--mtp-replay-library NOVEMBER_RUNTIME/build/libqflash.so
```

Replay follows the captured rank, token range, launch shape and FP32
destination for each matrix. It supports direct W8 GEMV for up to eight rows, FP16 activation packing
and W8 GEMV for 9–32 rows, the 32-row W8 GEMM, and W8A8 GEMM with its
activation quantizer. Staging reports unsupported
launches or tiles crossing a guest window. Omit `--mtp-replay-library` to
exercise uniform W8A8. The verifier records the policy and the reference
hash with the numerical result. Four-GPU parity requires a physical run.

## Draft attention projections

Use `reference/pack_attention.py --mtp MODEL NEW_OUTPUT sm86-rcp.f32`
to prepare one rank-local QKV/gate matrix and one output projection for
each of four tensor-parallel ranks, plus the indexer shared by those ranks.
The draft uses the same QSA-B head ordering as the trunk. Each rank owns six
query heads. The stock checkpoint load order selects the BF16 projections
from the dense file and the indexer from the compact file.

Two CPU builds reproduced all nine [packed file hashes](attention-weights.json).
The original trunk command also reproduced its 108 previously verified
files. With the GPU checker built as above, compare all four logical slices
to the stock SM86 quantizer on an available headless GPU.

```sh
./check-attention --mtp-qsa MODEL OUTPUT 0000:81:00.0
```

The stock draft attention input can be captured after the draft input
projection has produced `rows-{1,2,3,4}/draft-residual.f32`. The first
command below runs the stock decode hyperconnection and saves its BF16
and FP16 mixed rows and FP32 injection coefficients. The second uses the
BF16 rows to run all four logical QKV/gate projections and the replicated
indexer on the same headless card. Both commands require new output directories.

```sh
./check-hyper --mtp-attention MODEL PACKED_MIXERS STOCK_FLASH_CUBIN PROJECTION_OUTPUT BDF MIXED_OUTPUT
./check-attention --mtp-qsa-rows MODEL PACKED_ATTENTION MIXED_OUTPUT BDF ATTENTION_OUTPUT
```

Each tensor-parallel rank owns six query and gate heads. The K, V and index
outputs must agree bit for bit across ranks for each input row. The checker
passed on archived Chevron layer 47 data for row counts 1 through 4. It
detected single-bit changes to K, V and index in the last row and rejected
a NaN and a truncated output. These checks establish the rank layout.
The draft GPU reference capture and its native guest comparison are pending.
[Archived comparison results](attention-rank-check.json)

## Balanced draft vocabulary head

With Chevron’s default balanced draft head, rank `r` takes entries `r, r+4, …`
from the first 65,536 IDs in `token_rank.bin` and uses their rows from the
shared target `lm_head.weight`. Each of the four ranks gets 16,384 rows. A
rank with a non-aligned row count repeats its last token to fill the final
16-row W8 tile. The map records the original token ID for each local row.

```sh
python3 reference/pack_mtp_head.py MODEL sm86-rcp.f32 NEW_OUTPUT
python3 reference/check_mtp_head_pack.py MODEL TARGET_HEAD_TRACE NEW_OUTPUT
```

The row check used the four rank-local maps, packed weights and scales from
the existing Chevron CUDA target-head trace. It located the stock row by
token ID and compared every packed weight and scale for that row. Two CPU
builds reproduced the [balanced-head hashes](balanced-head-weights.json).
A 67-token control exercised padding and rejected changes to a padded
token ID, a packed weight and a scale. Draft scoring and token acceptance
have their own execution checks.

## Draft expert router

The replicated W8 router scores 512 experts and one shared gate for each draft
row. Chevron packs these into a 528 × 2,560 matrix, with 15 zero rows after the
shared gate. The trimmed checkpoint supplies both BF16 source tensors when it
contains the same names as the dense draft checkpoint.

```sh
python3 reference/pack_router.py MODEL NEW_OUTPUT sm86-rcp.f32
./check-attention --mtp-router MODEL NEW_OUTPUT HEADLESS_PCI_ADDRESS
```

Two CPU builds reproduced the [source and output hashes](router-weights.json).
A row-wise CPU check covered all 1,372,800 weight and scale bytes using the
stock CUDA fragment address equations and calibrated SM86 reciprocal table.
The same packing code reproduced the saved Chevron GPU traces for all 48 trunk
routers. The second command compares the draft matrix with the stock quantizer
on a selected device. Its physical check is pending.

## Read-only guest media

Build a separate VMDK descriptor using the verified trunk disk as its prefix.
The command retains every original sector address, including the existing MTP
expert groups. Its appended extent contains the input projections and norms,
draft attention projections and norms, expert router, three hyperconnections,
and four balanced vocabulary heads and token maps.

```sh
python3 reference/build_mtp_media.py TRUNK_VMDK MODEL INPUTS ATTENTION ROUTER HEAD MIXERS NEW_OUTPUT
```

Attach `NEW_OUTPUT/draft.vmdk` read-only. For a firmware build that consumes
these weights, `draft_media.inc` gives each field's absolute 512-byte sector
and logical byte length. `draft-layout.json` records the same addresses with
SHA-256 hashes and identifies the inherited expert extent. The draft QSA norm
field stores BF16 vectors for query, key, indexer query and indexer key, in
that order, with 256, 256, 128 and 128 elements respectively.

On DHD, QEMU's VMDK block driver read the entire appended extent back on the
CPU. All 26 field hashes and the sector padding matched. The 203 original
extent records resolved to the original files at the original offsets, and
sampled sectors on each side of the inherited draft expert data matched the
trunk disk. The 26 fields contain 267,899,520 bytes. A flipped router byte
caused the packer to reject the build before publication. Native guest
projection and token acceptance require execution tests. [Media verification](media-verification.json)

## Guest reader check

The native virtio-blk reader can load a sector-aligned slice of a draft field
into guest RAM after ExitBootServices. It accepts the exact logical byte count
for a final partial sector. The next read reuses the same buffer.

Build the probe from the staged 512-output verifier and the separate draft
disk. Run it using the verifier's CPU-only runner. The runner reboots the VM
once and shuts it down after the second boot.

```sh
python3 recipes/mtp/stage_draft_probe.py "$PARENT" "$MTP_MEDIA" "$PROBE"
python3 "$PARENT/reload/pair_3090.py" --tcg --four --qfn --dn-conv \
  --iso "$PROBE/draft-probe.iso" --expert-disk "$MTP_MEDIA/draft.vmdk" \
  --ovmf "$OVMF" --log "$PROBE/guest.serial"
```

Both boots read all 26 fields through the native virtio queue. Each boot
verified 267,899,520 bytes in 547 CRC-checked reads and rejected five invalid
range requests. In a separate control the same firmware rejected chunk 159
when the last logical byte of the router changed. QEMU used zero physical
GPUs for these checks. [Guest execution record](guest-media-check.json)

## Draft input projection

Chevron starts a draft from the target token and its saved layer-47 residual.
For each token it independently RMS-normalizes the embedding and four residual
channels. Two W8 projections produce one embedding vector and four hidden
vectors. Adding the embedding vector to each hidden vector produces the draft
block's four-channel input.

The four-row control uses the saved Chevron target trace. It verifies the head
maps and 993,280 target logits to recover the per-row greedy IDs, checks the
last residual slab, and fetches the corresponding checkpoint embeddings. The
resulting [input hashes](projection-inputs.json) were reproduced in two builds.
The stock checkpoint loader also checked every embedding byte.

```sh
python3 reference/prepare_mtp_projection.py HEAD_TRACE MODEL NEW_INPUTS
cuobjdump --extract-elf flash.sm_86.cubin "$RUNTIME/build/libqflash.so"
python3 recipes/mtp/build_projection_kernels.py "$RUNTIME" flash.sm_86.cubin NEW_KERNELS
nvcc -O2 -std=c++17 -arch=sm_86 -Ireference -I"$RUNTIME/src" \
  reference/mtp_projection_reference.cu -L"$RUNTIME/build" \
  -Xlinker -rpath -Xlinker "$RUNTIME/build" -lqflash -lcuda -o projection-reference
./projection-reference --check-inputs MODEL NEW_INPUTS
```

The text kernel uses the stock normalization arithmetic on compact, gathered
embedding rows. The stock kernel also supports image tokens through a separate
constant bank. The text variant and combine kernel use constant bank zero.
Two builds reproduced their [machine-code hashes and launch parameters](projection-kernels.json).
The combine kernel's instructions matched the original SM86 cubin byte for byte.

After the four-card stream releases the headless GPUs, the following comparison
can run on one headless card. It uses the original token IDs for the stock
kernel and compact row IDs for the text kernel, then compares the two normalized
buffers and the combined residual bit for bit at row counts one through four.
It saves both projections, both normalized inputs and the final sum for guest
comparison. Hardware parity and chained drafting are pending.

```sh
./projection-reference MODEL NEW_INPUTS flash.sm_86.cubin NEW_KERNELS/draft.sm_86.cubin HEADLESS_BDF NEW_REFERENCE
```

## Native projection guest

The diagnostic guest stages both W8 matrices and the two normalization vectors
from the draft disk into each rank's local scratch allocation. It runs the
embedding and hidden projections at one, two, three and four input rows. At
three and four rows the hidden branch has 12 and 16 activation rows. Chevron
uses an FP16 activation packing kernel and its two-tile W8 kernel for those
sizes. The embedding branch uses the original W8 GEMV at all four sizes.

Pass the existing runner that has the verified QEMU attachment order. A build
without stock reference outputs supports the no-GPU control. The physical
comparison build takes the directory written by `mtp_projection_reference`.

```sh
python3 recipes/mtp/stage_projection_guest.py "$READER_GUEST" "$RUNTIME" "$KERNELS" "$INPUTS" "$CONTROL" --runner "$PAIR_RUNNER"
python3 "$CONTROL/pair_3090.py" --tcg --four --qfn --dn-conv --iso "$CONTROL/draft-projection.iso" \
  --expert-disk "$MTP_MEDIA/draft.vmdk" --ovmf "$OVMF" --log "$CONTROL/guest.serial"

python3 recipes/mtp/stage_projection_guest.py "$READER_GUEST" "$RUNTIME" "$KERNELS" "$INPUTS" "$PHYSICAL" \
  --runner "$PAIR_RUNNER" --reference "$STOCK_PROJECTION_OUTPUT" --media "$MTP_MEDIA/draft.vmdk"
```

Before each calculation the guest poisons the output buffers. For each row
count it transfers the two normalized inputs, both projected outputs and the
combined residual into guest RAM with five fenced copy-engine requests. It
compares every logical byte against the supplied stock capture. A successful
physical run requires all 16 rank/row reports in order on both boots. The
CPU-only boots exercised disk access, the firmware boot path and shutdown.
Physical projection parity is pending.

The x86 launch builder can also be checked on the CPU. The following command
assembles the staged guest's routines and records the descriptors just before
submission. It checks each kernel's instructions, grid, thread count, register
and shared-memory settings, and arguments against the four expected schedules.

```sh
python3 recipes/mtp/check_projection_launches.py "$CONTROL"
```

All 18 launches matched. The check rejected six changes, including a wrong
hidden-row multiplier, activation type and combine operand. The physical test
still needs to establish numerical parity. [Launch checks](projection-launch-check.json)

For the DHD service, the physical build writes an unprivileged
`pair-window.sh`. It verifies the staged inputs, preserves the four headless
ranks and the runner's attachment order, and returns the runner exit status
to the existing host restoration service. Each run saves its guest slot map,
image and runner hashes, and hashes of all 20 stock reference tensors alongside
the serial log. Before counting projection passes the runner checks the four
guest slots and their local compute and DMA bring-up reports on each boot.

## Native draft attention projections

With `--attention-control`, the projection guest also builds the draft
attention mixer, W8 QKV and W16 index launches. On a headless GPU the
mixer consumes the live four-channel result from the preceding projection.
Each rank loads its own QKV weights from the draft disk. Its three mixer
outputs and two projection outputs are compared byte for byte by copy
engine readback. Each rank must pass at row counts 1, 2, 3 and 4 on both
boots before the physical comparison succeeds.

The CPU-only guest booted twice. Its x86 launch builder emitted all 20
expected attention descriptors, and its rank selector selected the expected
12 disk extents. A synthetic fixture exercised all 80 rank/row/field
reference slots. Five kernels matched the November binary byte for byte.
[Control results](attention-guest-check.json)

```sh
python3 recipes/mtp/check_projection_launches.py --attention "$CONTROL"
```

For physical validation, build with `--reference PROJECTION_OUTPUT`,
`--attention-receipt ATTENTION_COMPLETE_JSON` and `--media DRAFT_VMDK`.
The builder checks that both captures used the same projection and verifies
all 44 attention tensor sizes and hashes. Physical draft attention parity
is pending.

## Draft attention cache preparation

The draft disk contains the four BF16 normalization vectors needed after
QKV and index projection. The stock QSA kernel uses the first 1,024 bytes
for query and key normalization. The indexer uses the next 512 bytes.
The draft worker supplies the first logical position separately. Each
group of 512 positions belongs to one rank, cycling through all four ranks
every 2,048 positions. Every rank keeps the last 32 raw index keys. At
the fourth position of each block, its owner stores the pooled key.

The cache-write check uses one through four rows at position zero and
four rows beginning at 510, 1,094 and 2,046. The latter cases use a
seeded index ring to exercise pooling across calls. The two boundary
crossings exercise a change of owner. Full attention scoring needs the
actual preceding K/V cache and pooled index keys for the sequence.

```sh
python3 reference/verify_mtp_cache.py audit TRUNK_TRACE BOUNDARY_RUN MODEL MEDIA STOCK_CUBIN BOUNDARY_CUBIN GUEST
python3 reference/verify_mtp_cache.py capture ATTENTION_COMPLETE_JSON NEW_OUTPUT MODEL MEDIA STOCK_CUBIN BOUNDARY_CUBIN GUEST
```

The CPU audit reproduced the FP8 values and FP32 scales for all 12 stock
trunk attention layers in the four-row opening. It also reproduced the
index tail update on each rank at position 2,051 using the archived ring
from the previous position. Synthetic write checks covered all 28 combinations
of position, row count and rank. The one-card capture will run the stock
batched kernels and the guest’s single-row kernels against the same draft
inputs, compare the full output buffers and save references for UEFI.
[Cache checks](cache-prep-check.json)

### Native draft cache check

Build the cache diagnostic with `--cache-control` for CPU-only testing.
For a hardware build, add `--cache-receipt CACHE_OUTPUT/cache.json` to
the physical attention build. The builder verifies all 140 reference fields,
the attention receipt, norm bytes and kernel hashes. The guest loads the
four draft norms and consumes the QKV and index projections already in each
rank’s VRAM.

For each case, the guest copies 712,704 bytes back to preallocated system
RAM with one fenced copy-engine transfer. On the CPU it compares every byte
of the five output buffers, their guards and unused space against the
reference. Identical 4 KiB reference pages share storage in the image.
The page comparison runs entirely in system RAM.

```sh
python3 recipes/mtp/check_cache_guest.py "$CONTROL"
```

The x86 test ran all 28 rank/position cases with simulated VRAM. The 176
kernel launch descriptors matched. Flipping a byte in each field or guard,
or at the end of the transfer, produced the exact mismatch offset. The
firmware also booted twice with zero physical cards. The four-GPU numerical
comparison awaits the stock draft cache capture. [Guest checks](cache-guest-check.json)

## Opening draft attention scores

At positions zero through three, rank 0 owns the entire causal K/V history.
Each of the four ranks supplies six query heads and a distinct gate vector.
The stock replay runs eight decode splits, merges the softmax partials and
combines them using the four rank slices. The firmware kernels consume
the same rows through their own gather and combine layouts. The replay uses
one headless GPU and checks every FP32 partial and BF16 output for exact
agreement. It first requires both kernels to reproduce the archived layer
47 outputs from the original four-card Chevron run.

```sh
python3 reference/verify_mtp_scores.py audit TRUNK_TRACE STOCK_CUBIN OPENING_CUBIN GUEST
python3 reference/verify_mtp_scores.py capture TRUNK_TRACE STOCK_CUBIN OPENING_CUBIN GUEST CACHE_JSON ATTENTION_JSON NEW_SCORES
./check-attention --mtp-out-rows MODEL DRAFT_WEIGHTS NEW_SCORES TRUNK_WEIGHTS TRUNK_TRACE BDF NEW_OUTPUT
```

The last command checks the archived layer 47 output projections, verifies
each packed draft output matrix against the stock quantizer, and captures
the rank-local FP32 results for batches of one through four rows.

In an independent CPU replay of all 12 archived trunk attention layers,
the largest absolute error in the maximum score was 0.00001526. Of
294,912 gated BF16 outputs, 294,908 matched exactly and four differed by
one BF16 step. The one-card draft replay and four-card UEFI score comparison
are pending. [Numerical checks and launch coverage](score-check.json)

### Four-rank UEFI opening attention check

After the four rank-local cache checks finish, the guest reruns the draft
projection and cache preparation for each batch of one through four opening
rows. Each rank contributes its six live query heads. The copy engines gather
the queries through shared guest RAM. The guest repacks the K, V and scale
planes at a four-row stride for the opening score kernel. All four ranks finish
their partials before any rank combines them and applies its own W8 output
projection. The guest checks all 48 outputs, their unused row capacity and
their guards against the stock capture. Reference bytes enter only the
comparison.

Add `--score-control` to the CPU-only projection build, or add
`--output-receipt OUTPUT_JSON` to the physical cache build after the stock
captures complete. The physical runner requires all 16 cache reports and four
ordered score reports on each boot. `python3 check_score_guest.py GUEST`
exercises the assembly exchange and checker with simulated devices.

The CPU checks covered all 48 launch descriptors and detected stale or
misplaced data in each exchange. The image booted twice without GPUs.
Physical numerical parity and direct peer DMA are pending.
[Verification results](score-guest-check.json)

### Attention residual and feed-forward mixer

The four-card collective rounds each output projection to BF16, adds the
four values in rank order in FP32, and rounds the sum back to BF16. Each
residual stream then applies its own injection coefficient with a single
FP32 fused multiply-add. An audit of all 12 sparse trunk layers matched
Chevron on 122,880 reduced values and 491,520 updated residual values per
rank across four opening rows. Splitting the multiply and add changed
34,945 residual words. Reversing rank order preserved these particular
archived outputs. A separate cancellation case distinguished the two orders.
[Arithmetic checks and kernel hashes](residual-check.json)

Build the CPU reducer and run the archive check first.

```sh
c++ -O2 -std=c++20 reference/verify_batch_residual.cpp -o reduce
python3 reference/verify_mtp_residual.py audit ./reduce TRACED_RUN
```

For a stock draft capture on 8c4c, compile the mixer check against the
November runtime and supply the receipts from the earlier captures.

```sh
nvcc -O2 -std=c++17 -arch=sm_86 -Ireference -I"$RUNTIME/src" \
  reference/verify_ffn_mixer.cu -L"$RUNTIME/build" \
  -Xlinker -rpath -Xlinker "$RUNTIME/build" -lqflash -lcuda -o check-ffn
python3 reference/verify_mtp_residual.py capture ./reduce TRACED_RUN \
  ./check-ffn FLASH_CUBIN PACKED_HYPER_DIR PROJECTION_READY ATTENTION_JSON OUTPUT_JSON NEW_CAPTURE
```

The capture first compares the stock layer 47 mixer against all four archived
ranks. For the draft it feeds the independently reduced sum into both the
standalone stock residual write and the fused stock feed-forward mixer. It
checks the updated residual, cleared accumulator and mixer outputs for each
row count, then publishes the sums, residuals, gates, BF16 activations and
FP16 activations. The collective in this reference runs on the CPU. The
physical four-card guest comparison and timed inference are pending.

### Four-rank UEFI attention residual and feed-forward mixer

The guest retains each rank’s live W8 output projection after its verification
readback. Once all four producers finish, the copy engines distribute the
four rank slots through guest RAM. Each card runs the existing four-rank
reduction and applies the stock residual write to its local draft state.
The feed-forward mixer uses the MLP weights from draft media. Its weights
and the attention mixer weights stay resident in separate GPU allocations.

Use `--residual-control` for a CPU-only boot or add `--residual-receipt
RESIDUAL_JSON` to the physical score build. The guest compares the reduced
sum, updated residual, cleared accumulator, injection gates and both sets
of mixed activations for every rank and row count. Success requires 16
cache reports followed by four ordered pairs of attention and residual
reports on each boot.

`python3 check_residual_guest.py GUEST` exercises the x86 exchange and
descriptor code with simulated devices. Across 16 rank and row-count
combinations it checked all 16 reduction descriptors, the 64 residual and
mixer launches, and the earlier 48 attention launches. The CPU comparator
detected every injected active-row, unused-row and guard change. A separate
replay with the archived layer 47 projections reproduced the stock sums
and residuals for all four ranks. The EFI booted twice without GPUs.
Physical draft parity and timed inference are pending.
[Guest verification results](residual-guest-check.json)

### Short-row router and expert jobs

For one to four decode rows, Chevron’s default W8 router calls
`k_route_f` once. The kernel receives the mixer’s BF16 activations,
computes 528 logits, selects ten of the 512 routed experts, computes the
shared gate from logit 512, and builds rank-local jobs. The 15 padding
logits are zero. A job names one of five groups within an expert and
carries one weight per active row. The expert gate/up kernel consumes the
FP16 mixer activations later.

An independent CPU replay across all 48 archived trunk layers matched
all 1,920 selected IDs and all 192 rank-local job counts. On layer zero,
1,034 of 2,112 logits were bit-identical and the largest absolute difference
was 0.00000191. The stock capture therefore uses the original SM86 kernel
for exact UEFI references. It first reproduces the archived layer-zero
logits and the layer-zero and layer-47 selections, weights and shared gates.
[Archive and launch checks](router-check.json)

```sh
python3 reference/verify_mtp_router.py audit TRUNK_TRACE LAYER0_EXPERT_PLACEMENT
python3 reference/check_mtp_router.py TRUNK_TRACE LAYER0_EXPERT_PLACEMENT FLASH_CUBIN GUEST
python3 reference/verify_mtp_router.py capture TRUNK_TRACE LAYER0_EXPERT_PLACEMENT \
  MTP-router.bin FLASH_CUBIN GUEST RESIDUAL_JSON OUTPUT_JSON NEW_CAPTURE
python3 reference/prepare_mtp_jobs.py NEW_CAPTURE/router.json DRAFT_MEDIA_DIR NEW_JOB_LAYOUT
```

The capture runs the four logical rank maps on 8c4c and checks each job
pointer against its own allocated expert region. It saves logical keys,
local slots and per-row weights. The layout command resolves the selected
keys to the existing draft disk and densely numbered memory slots. With
the balanced placement, a rank can own at most two groups per expert,
including the shared expert. Four rows therefore require at most 82
slots, or 39.64 MiB. A disk-layout control selected 160 groups using
archived layer-47 routes, then reproduced all 81,100,800 selected bytes
from the draft checkpoint. The draft router GPU capture, four-card guest
routing and expert execution are pending.

### Four-rank UEFI draft router

For each of one, two, three and four rows, the guest routes the live BF16
output of the draft feed-forward mixer on every rank. The router weights
start at 10 MiB in each rank’s allocation. The stock kernel emits job
pointers into the existing expert region at 640 MiB. This region covers all
642 possible local slots within the 960 MiB rank allocation. A later expert
loader can fill only the selected slots and keep these pointer values.

One copy-engine transfer reads 41,748 bytes per rank and row count. The
guest compares logits, selected IDs, weights, the shared gate, every job
pointer, strided job weights, counters and untouched guards against the
stock capture. Each physical boot must emit 16 cache reports followed by
four groups of attention, residual and router reports in that order.

Add `--router-receipt ROUTER_JSON` to the physical residual build or use
`--router-control` for the no-device guest. Run
`python3 check_router_guest.py GUEST LAYER0_EXPERT_PLACEMENT` to exercise
the actual x86 launch and comparison code using archived layer-zero output
bytes. That replay checked 16 router descriptors, including the stock
kernel bytes and all arguments, and rejected 13 injected output errors.
The control EFI booted twice under TCG. A physical comparison against the
stock draft router and the four-card throughput benchmark are pending.
[Router guest checks](router-guest-check.json)

### Short-row draft expert reference

Chevron selects the same eight-row kernel specialization for each opening
batch of one through four rows. Its gate/up kernel reads the mixer's
permuted FP16 input, produces 128 weighted FP16 activations per job and
active row, and stores them at a stride of 32 rows per job. The November
decode settings select the 32-thread down projection, which accumulates
in job order. The archived four-row trunk control used the eight-warp
job partition. The stock capture checks both schedules.

The CPU implementation unpacks W4 fragments and models the four half
accumulation steps and FP32 scale updates per 64-column chunk. Across
40,960 archived layer-zero output values its largest rank-relative L2
error was 0.0761%. The sparse analytic control checked 215,040 values.
A separate disk test used archived layer-47 routes with real draft
expert weights. All 30,720 comparisons of the first output row across
the longer batch sizes matched under ordered accumulation.
[Expert arithmetic and disk controls](expert-check.json)

```sh
python3 reference/check_mtp_experts.py
python3 reference/verify_mtp_experts.py audit FLASH_CUBIN GUEST TRUNK_TRACE L0_PLACEMENT L0_GROUP_DIR
python3 reference/verify_mtp_experts.py capture FLASH_CUBIN GUEST TRUNK_TRACE L0_PLACEMENT L0_GROUP_DIR \
    RESIDUAL_JSON ROUTER_JSON JOBS_JSON DRAFT_MEDIA_DIR NEW_CAPTURE
```

After host restoration, the stock capture runs the four logical ranks on
8c4c. It checks the archived eight-warp result byte for byte, then compares
the specialized 32-thread result with the general kernel configured for
one-warp accumulation. Each genuine draft case reads its own router jobs
and model group bytes. The receipt records gate/up activations, both
FP32 partials, their CPU comparison errors and input hashes. The four-card
guest comparison uses `rank-R-down.f32` for the November setting. Stock
draft capture, guest parity and throughput measurements are pending.

### Four-rank UEFI draft experts

The staged guest saves each rank's selected jobs directly from the
router readback. It validates all four pointers per job and uses the
original local slot to find the corresponding group on the model disk.
Only selected groups are loaded. The GPU keeps its job list, row weights
and FP16 mixer activations across the disk reads. The guest then launches
the stock gate/up kernel and the November 32-thread down projection. Each
output gets one fenced copy into coherent RAM for comparison with Chevron.

Add `--expert-receipt EXPERTS_JSON` to the router build for the physical
test. The no-device build uses `--expert-control`. Each physical boot
must report attention, residual, routing and expert results in order for
each of the four row counts. The expert check covers the live FP16
activations, FP32 partials, inactive capacity and guards.

```sh
python3 check_expert_guest.py GUEST LAYER0_EXPERT_PLACEMENT DRAFT_MEDIA_DIR
```

The x86 replay used archived routes to exercise 515 actual draft-file reads
across 16 rank and row-count cases. It verified 261,043,200 bytes at their
expected simulated upload addresses and checked the 32 emitted expert
launch descriptors. Simulated kernel outputs tested the byte comparisons.
The EFI booted twice without GPUs. Physical draft expert parity, peer DMA
and four-card throughput still require hardware results.
[Guest checks](expert-guest-check.json)

### Residual after the expert down projection

After the four expert partials return, Chevron reduces them and updates all
four residual channels with the feed-forward injection gates. On the default
draft path it copies the last updated row into the next chain input. A CPU
audit reproduced the archived expert sum and layer exit at all 48 trunk
layers for row counts one through four. Across the distinct rows, 491,520
sum words and 1,966,080 residual words matched bit for bit.

```sh
python3 reference/verify_mtp_expert_residual.py audit REDUCER TRACED_TRUNK
python3 reference/verify_mtp_expert_residual.py emit REDUCER EXPERTS_JSON RESIDUAL_JSON NEW_OUTPUT
```

The draft command takes each rank's matched DN32 output, saves the four-rank
sum, updated residual, and default last-row chain input for each batch size.
These are CPU references for the next guest comparison.
[Residual checks](expert-residual-check.json)

### Final mixer and last-row draft input

Chevron applies its final draft mixer with the injection output disabled.
Decode sends all active rows to the draft head. Prefill sends the last row.
The next draft step also receives a copy of the selected FP32 residual row.

```sh
python3 reference/verify_mtp_final.py audit FLASH_CUBIN PACKED_HYPER DRAFT_MEDIA TRACED_HEAD
python3 reference/verify_mtp_final.py capture FLASH_CUBIN PACKED_HYPER DRAFT_MEDIA TRACED_HEAD EXPERT_RESIDUAL_JSON NEW_OUTPUT
```

The offline check reads the final weights from the guest disk and checks the
FP16 scale and column permutation against 491,520 archived BF16/FP16 value
pairs. On an idle reference GPU, the capture first replays the trunk mixer
against all four archived head inputs. It then runs the draft weights on
the authenticated post-expert residuals for one through four rows. Each
case checks the stock row-copy kernel, compares the separate prefill launch
with the last decode row, and saves both activation formats for the head.
The stock GPU capture and the physical UEFI comparison are pending.
[Final mixer controls](final-mixer-check.json)

### Four-rank UEFI reduction after the experts

Each rank saves its live DN32 partial immediately after its copy-engine
readback. After all four producers finish, each GPU receives the four
rank-ordered partials through guest RAM. It runs the same BF16 reduction
kernel as the trunk, then applies its local MLP injection gates to the
FP32 residual. The guest checks the sum, updated residual, cleared
accumulator, unused rows and guards against the post-expert receipt.
Chevron's stock row-copy kernel then saves the last active 40,960-byte
residual row in a separate rank-local VRAM buffer. The guest compares the
copied row to the stock-derived reference and checks its trailing guard.

Add `--post-expert-receipt EXPERT_RESIDUAL_JSON` to the physical expert
guest build or use `--post-expert-control` for the no-device build.
The x86 replay checks the submitted descriptors and moves distinct
fixture bytes through all four producer slots for one through four rows.

```sh
python3 check_post_expert_guest.py GUEST LAYER0_EXPERT_PLACEMENT DRAFT_MEDIA_DIR
```

The assembled guest passed its x86 replay and two no-device boots. The
stock comparison on four physical GPUs is pending.
[Post-expert guest controls](post-expert-guest-check.json)

### Four-rank UEFI final draft mixer

The guest keeps final mixer weights resident on each GPU. After the expert
residual update, it mixes every active row for decode. A second launch reads
the carried row for prefill. Both calls disable injection and keep their BF16
and packed FP16 head inputs in separate buffers. One fenced copy per rank
checks the four outputs, inactive capacity and padding.

Add `--final-mixer-receipt FINAL_MIXER_JSON` to the build with post-expert
references. Use `--final-mixer-control` for the no-device build.

```sh
python3 check_final_mixer_guest.py GUEST LAYER0_EXPERT_PLACEMENT DRAFT_MEDIA_DIR TRUNK_TRACE
```

The x86 check injects archived layer 47 activations into the output buffers.
It verifies the 96 final mixer dispatches, including the pointer for the
single prefill row and both output formats. The physical comparison against
stock draft activations is pending. [Guest controls](final-mixer-guest-check.json)

### Stock balanced draft vocabulary head

The draft head scores 16,384 vocabulary rows per rank from BF16 head inputs.
The pinned Chevron runtime uses two warps per W8 tile here. Its full target
head uses one. The offline control gathers 262,144 archived target logits
by token ID and replays the two-warp arithmetic using the guest disk's
actual weights. The largest observed error was 3.82e-6, and all four
greedy IDs matched. These inputs come from the archived trunk.

```sh
python3 reference/verify_mtp_head.py audit GEMV_CUBIN OPS_CUBIN TRACED_HEAD DRAFT_MEDIA_DIR
python3 reference/verify_mtp_head.py capture GEMV_CUBIN OPS_CUBIN TRACED_HEAD DRAFT_MEDIA_DIR FINAL_MIXER_JSON NEW_OUTPUT
```

The stock GPU command checks the archived subset with the original one-warp
order, then captures the two-warp draft head for one to four decode rows
and the separate prefill row. It compares a full launch with split output
tiles, checks each local pair and the global ID, and records the logits and
candidates needed by the UEFI guest. [Archived draft vocabulary control](balanced-head-check.json)

### Four-rank UEFI balanced draft vocabulary head

Each rank loads 16,384 W8 vocabulary rows and their token map. The guest
scores the active decode rows and separately scores the last prefill row.
It checks each logit shard and its local winning score and token in a single
fenced readback, gathers the four actual candidate buffers through guest
RAM, and verifies the global token IDs on all four ranks. Decode and prefill
IDs remain available in separate local VRAM buffers.

Add `--draft-head-receipt DRAFT_HEAD_JSON` to the build with final mixer
references. Use `--draft-head-control` for the no-device build.

```sh
python3 check_draft_head_guest.py GUEST LAYER0_EXPERT_PLACEMENT DRAFT_MEDIA_DIR TRUNK_TRACE
```

The x86 replay checked 917,504 logits across the decode and prefill cases.
It used archived layer 47 activations and a CPU projection with the actual
draft weights. The firmware booted twice without devices. Physical GPU
execution and speculative decode performance are pending.
[Balanced head guest checks](draft-head-guest-check.json)

### MTP acceptance and feedback controls

Chevron verifies the previous token plus up to three draft tokens. It emits
the target outputs through the first mismatch or end token, saves the old
position for the draft fill, and advances by the number emitted. The
accepted row selects both the first next draft and the residual to carry.
Each additional draft requires a one-row chained model call.

```sh
python3 reference/verify_mtp_accept.py NOVEMBER_RUNTIME FLASH_CUBIN NOVEMBER_REFERENCE NEW_OUTPUT
```

The check compiles the original scalar kernel bodies for CPU execution,
validates the five stock SM86 kernels and their argument layouts, and tests
the feedback state with guarded buffers. Scheduled proposals reproduce
both archived 512-token outputs and exercise zero through three accepted
drafts. Thirty directed cases cover each mismatch position and both end
tokens. These proposal schedules measure correctness only. The
`--stock-gpu` option repeats the cases on idle 8c4c. Native guest feedback,
model-generated draft chains and acceptance rates remain pending.
[Acceptance controls](accept-check.json)

### Runtime token embeddings for the draft projection

The projection guest takes one to four token IDs, looks up their BF16 rows
in the resident checkpoint, and submits a single host-to-device copy of the
compact batch. The opening check uses the four archived target IDs. Each
boot compares their 20,480 bytes against Chevron’s reference before GPU
bring-up. A no-device run also exercises this lookup after ExitBootServices.

The CPU replay uses the same assembled lookup and upload routine. It compares
both 512-token archives with direct reads from the checkpoint, checks the
copy arguments and rejects invalid IDs and batch sizes. To repeat it, place
NASM on PATH and run the following from this directory.

```sh
python3 check_embedding_rows.py GUEST_DIR MODEL_DIR/base.safetensors NOVEMBER_REFERENCE_DIR
```

The next chained draft pass needs the model-selected token and its matching
residual row. Physical execution and acceptance measurements are pending.
[Embedding verification results](embedding-rows-check.json)

### Select the speculative token and carry

The four-rank draft-head diagnostic exercises Chevron’s acceptance kernel
after the balanced head produces its candidate IDs. Each rank checks both
end tokens and every possible accepted-prefix length for batches of one
to four rows. The GPU uses the accepted index to select a live head ID and
copy its matching 40,960-byte residual into the carry buffer. The guest
checks the emitted span, positions, history, selected ID, residual and guard
bytes. Inputs to the acceptance test are directed proposals.

The CPU replay executes the assembled guest and the original scalar kernel
bodies against modelled device buffers. Native GPU execution awaits the
stock captures. [Selected-token and carry checks](feedback-guest-check.json)

### Reference for the first chained projection

For a verification batch of width `m`, each accepted prefix selects a token
from the balanced draft head and the same row from the post-expert residual.
The next draft projects that single pair. The capture below runs ten
one-row cases across widths one through four. It verifies that the head,
final mixer and post-expert residual receipts came from the same run.

```sh
python3 reference/verify_mtp_chain_projection.py check-inputs PROJECTION_REFERENCE MODEL POST_JSON FINAL_JSON HEAD_JSON NEW_OUTPUT
python3 reference/verify_mtp_chain_projection.py capture PROJECTION_REFERENCE MODEL POST_JSON FINAL_JSON HEAD_JSON NEW_OUTPUT STOCK_FLASH_CUBIN TEXT_CUBIN HEADLESS_BDF
```

The CPU control checked all ten pairs with the stock checkpoint loader. The
GPU capture will produce both normalization outputs, both projection outputs
and the combined residual for comparison with the guest.
[Single-row input checks](chain-projection-input-check.json)

### Project the next draft from live guest state

After the GPU selects a draft token and its matching residual, the guest
looks up the token in the resident checkpoint. It runs one row through the
embedding and hidden normalizations, both W8 projections and the combine
kernel. Each rank stores these outputs apart from the original batch.
One copy-engine transfer returns the five outputs and their guards.

Use `--chain-control` for the no-device build. For the physical comparison,
add `--chain-receipt` and its matching draft-head, final-mixer and
post-expert receipts to the existing four-card builder. The CPU replay
exercised 64 selections using checkpoint embeddings, the actual projection
weights and finite test residuals. It checked buffer selection, launch
arguments, outputs and guards. The numerical comparison with stock CUDA
on DHD awaits the hardware run. [Chained projection checks](chain-guest-check.json)

### Trace consecutive stock MTP3 steps

The eager Linux collector observes the first two verification steps on each
archived prompt. For the four-row fill and both single-row drafts it records
positions, input tokens, combined projections, final residuals, carried rows
and head IDs. It checks each accepted prefix against the archived output
and follows its proposals into the next verification step.

The trace includes logical K/V rows near the prompt boundary and the 32-slot
index tail before and after each call. The validator reconstructs the FP8
key/value bytes, scales and index-tail writes. It checks that prior rows
outside the active range retain their contents. The manifest records which
ranks used the mapped host mirror for KV streaming.

```sh
python3 reference/trace_mtp_steps.py build RUNTIME NEW_TRACE_SO
python3 reference/check_mtp_step_trace.py NOVEMBER_REFERENCE
python3 reference/trace_mtp_steps.py capture RUNTIME LAUNCH_JSON NOVEMBER_REFERENCE BASELINE_JSON MODEL NEW_OUTPUT
```

Capture uses the matched four headless ranks, the original Chevron library,
MTP width three and two 1,094-token prompts. Run it after host restoration.
The trace adds synchronization and readbacks. Use the separate untraced
baseline for throughput. [Collector checks](step-trace-check.json)

Add `--prefill-mixer` to the capture command to sample the first and last
row of each draft prefill tile. The collector records the two input
projections, then follows the stream that consumes their sum. Each tile
includes launch geometry, the BF16 activation and, when requested by the
stock kernel, the FP32 injection coefficients and packed FP16 activation.
The validator checks the two activation encodings and compares replicated
tiles across ranks. The manifest records the fixed-point or floating-point
PF2 dispatch when observed. [CPU sampler controls](prefill-mixer-trace-check.json)

For guest replay, pass the resulting capture directory to
`--mtp-projection-reference` and the matched library to
`--mtp-replay-library`. Add `--mtp-prefill-mixer PATH/mtp-attn.bin` to
`stage_full_prompt_state.py` with the existing draft FC options. The
guest runs the captured PF2 mixer on each rank’s combined rows. It uses
the observed tile length, accumulator type and output buffers. The CPU
controls cover launch arguments, DMA payloads and error propagation for
64- and 1,094-token inputs. Hardware output parity is pending.
[Guest mixer checks](prefill-mixer-replay-check.json)

The same guest option compares the first and last mixer rows from each
captured tile. It reads BF16 activations, FP32 injection coefficients and
packed FP16 activations when the corresponding outputs exist. Each row
uses one fenced copy-engine transfer. The host reports the first differing
element with its prompt, token, rank and field. Mixer DMA and comparison
timings are recorded separately from final logits. [Sample readback checks](prefill-mixer-sample-check.json)

Add `--mtp-gather-xh` to the mixer replay to prepare the input for draft
attention on all four ranks. For each contiguous span of rows owned by
one rank, its copy engine sends the packed FP16 activations to shared
guest RAM once. The other three ranks copy the span into local VRAM.
All four then run Chevron’s FP16-to-BF16 conversion over the gathered
rows. Replicated rows already have the local BF16 output from the mixer.
The CPU controls compare every destination row, check bounds and exercise
retries after a failed copy or conversion. The hardware comparison at the
attention input is pending. [Packed activation gather checks](prefill-gather-check.json)

The stock reference collector accepts `--prefill-qsa-inputs` to sample the
first and last rows of each draft attention call on all four ranks. It reads
the token position and activations on the calling CUDA stream. The validator
checks chunk coverage and compares sampled BF16 and packed FP16 rows across
ranks. For rank-owned mixer rows it also checks the FP16-to-BF16 conversion.
Where a sampled attention row coincides with a sampled mixer output, it checks
the producer's bytes and records how many endpoints matched. The report stores
these counts separately for rank-owned and replicated rows. [Attention input observer controls](prefill-qsa-input-trace-check.json)

Use `--mtp-verify-qsa-inputs` with `--mtp-gather-xh` and a matching stock
capture to compare the guest inputs at the same point. After all four ranks
finish the gather and conversion, the verifier reads the sampled BF16 rows
and any captured packed FP16 rows using fenced copy-engine transfers. Each
mismatch identifies its prompt, token, rank, field and first differing
element. The report records attention-input transfer bytes, submissions, DMA
time and host comparison time. The 64-token and 1,094-token CPU fixtures
exercise the gather, sampled addresses and serial comparison together.
[Guest attention input checks](prefill-guest-qsa-input-check.json)

The stock collector’s `--prefill-qkv` flag also saves the first and last
FP32 QKV rows of each draft attention chunk, immediately after the stock
matrix operation. Each record includes the rank’s query-head range, the
BF16 input digest, and the kernels and output rows observed on its CUDA
stream. The four checkpoint shards have rank-local query and gate weights
in columns 0–3071 and identical key and value weights in columns 3072–4095.
For matching inputs and dispatches, the validator compares the sampled key
and value columns bit for bit across ranks. The grouped comparison count
and the total sampled row count are reported independently. [Stock QKV observer checks](prefill-qkv-trace-check.json)

Use `--mtp-prefill-qkv WEIGHTS_DIR` to run the captured draft QKV projection
in the guest after the four ranks gather their packed activations through
shared guest RAM. The weights directory supplies the four pinned
`MTP-r*-qkv.bin` shards. The replay accepts the observed W8A8 quantizer and
matrix kernel with supported geometry. Staging rejects other dispatches.
For each stock chunk, the verifier copies the first and last 4,096-element
FP32 output rows from each rank with the copy engine and compares them
bit for bit. It records QKV readback bytes and time separately from host
comparison time. The diagnostic uploads each rank's weights per guest
window, so its elapsed time includes weight staging. Physical output
parity and throughput require a matched four-card run. [Guest draft QKV controls](prefill-guest-qkv-check.json)

Use the stock collector’s `--prefill-index` flag to capture the draft
attention indexer alongside QKV. The indexer projects the 2,560-element
BF16 input into 640 FP32 values with replicated W16 weights. The collector
checks the weight and activation pointers, row strides and output offsets
at each stock launch. It also checks that the index preparation kernel
reads that output on the same stream. Before QSA returns its temporary
storage to the caller, the collector saves the first and last row of the
chunk. The report compares all 640 columns across ranks with matching
sampled inputs and dispatches. [Stock draft index observer controls](prefill-index-trace-check.json)

Add `--mtp-prefill-index` to a guest `--mtp-prefill-qkv WEIGHTS_DIR` build
to replay the observed stock W16 index GEMM. Each rank loads the same
3,276,800-byte checkpoint once per guest window. For each captured chunk
it projects the gathered BF16 rows into a separate 640-column FP32 buffer
after QKV. Staging checks the captured input, kernel, geometry and row
coverage. The verifier transfers the first and last index rows with the
copy engine and reports index readback and host comparison times. The
64- and 1,094-token controls exercise the assembled guest, including
nonzero chunk offsets and retries. Physical numerical parity is pending.
[Guest draft index controls](prefill-guest-index-check.json)

The stock collector’s `--prefill-prepared` flag samples the first and last
rows of each draft attention chunk after query and key preparation. Each
rank contributes its six owned query heads and the two key and two value
heads. The collector checks the producer’s projection, norm and position
pointers, output buffer, head range and launch geometry. It also records
whether Chevron prepared other ranks’ queries locally. The validator
checks each sampled V against the original projection bit for bit and
compares prepared K/V across ranks that started from identical K/V at the
same position. The rank-local query samples provide the reference for a
guest comparison. [Prepared head observer controls](prefill-prepared-trace-check.json)

Build the SM86 guest kernel for that comparison with
`build_full_score_kernels.py BOUNDARY_CU OUTPUT --prefill-prepare`. It
writes the six owned query heads and four prepared K/V heads into a
28-head row. It also encodes the tokens assigned to the rank into four
FP8 data and scale planes using the request’s cache capacity. The kernel
accepts the same argument layout as the draft decode cache update.
[Prefill preparation kernel receipt](prefill-prepare-kernel.json)


To enable this stage in the guest, pass
`--mtp-prefill-prepare KERNEL_DIR DRAFT_MEDIA` alongside `--mtp-prefill-qkv WEIGHTS_DIR`. After QKV and
index projection, each rank prepares its own part of every captured chunk.
The cache is cleared at the beginning of each request. All windows of
that request use the same four plane offsets. The verifier samples the
six local query heads and four K/V heads from each selected row with two
fenced copy-engine transfers. It reports the transfer and host comparison
times separately. The default final-logit verifier is unaffected.

The CPU dispatch controls checked eight preparation launches for the
64-token fixture and forty for the 1,094-token fixture across two requests.
Physical prepared-head parity, the contents of the GPU-written cache
planes and four-card throughput still require hardware measurements.
[Guest prepared-head controls](prefill-guest-prepared-check.json)

Add `--mtp-verify-prefill-cache` to a prepared-head guest to compare the
completed draft cache with Chevron. Each rank makes one fenced transfer
from VRAM to guest RAM after the final prefill window. The host compares
the two FP8 data planes, both FP32 scale planes and any spare slots.
The reference comes from Chevron's cache before its first speculative
call. Staging also re-encodes the observed K/V endpoints to check that
they agree with the corresponding stock cache rows. A discrepancy names
the rank, plane, token or spare slot, and byte within the row.

On CPU-backed fixtures, the two requests accounted for 146,640 bytes
across eight transfers at 64 prompt tokens and 2,289,040 bytes across
eight transfers at 1,094 tokens. These counts include the unused slots
reserved for each reply. The host records cache DMA and comparison times
separately. The physical guest comparison awaits the matched stock capture.
[Prefill cache controls](prefill-guest-cache-check.json)

The stock collector's `--prefill-query-receive` option samples the query
slots read by the two-head tensor-core attention kernel (TC2). It records
the producer and consumer launch, the chunk's absolute position, and
the receiver's ring slot and sequence. On the consumer stream it checks
that the local sequence advanced once and that all three owner flags
match before and after the endpoint copies. Each slot reserves FP32
capacity even when it carries packed FP16 values.

For FP32 sends the validator compares each received endpoint with the
owner's prepared bytes. For FP16 sends it divides the owner's FP32 query
by 16, rounds to binary16 and compares the resulting bytes. When a rank
computes the other heads locally, its local FP32 query is the packing
reference. The report also counts how many of those local endpoints
agree with the owner's packed query. A locally recomputed query can
differ. The CPU controls deliberately introduce one such difference per
prompt and detect it separately. Actual stock dispatch and receiver
bytes await the physical capture. [Query receive controls](prefill-query-receive-check.json)

Build the guest query packer with
`build_full_score_kernels.py prefill_query_pack.cu KERNEL_DIR --pack-query`.
Add `--mtp-verify-query-receive KERNEL_DIR` to a prepared-head guest
build using a matched stock query-receive capture. Staging checks the
capture and its digests. A difference between a locally recomputed
endpoint and its owner's packed endpoint prevents using this replay.

Each owner packs its six queries from the live 28-head rows. For each
guest transfer, its copy engine reads into shared guest RAM and the three
other ranks' copy engines write the payload into local VRAM. A transfer
carries at most 1,572,864 bytes. The guest addresses the payload by owner
and chunk position within the current window. The host compares the
first and last received row for all three foreign owners on each rank
and reports query readback and comparison times separately.

The 64- and 1,094-token CPU fixtures reproduced all destination bytes
and untouched slot regions. A 512-row FP32 fixture exercised a payload
larger than the coherent buffer and retries after partial writes. Physical
query exchange, direct peer DMA and four-card timing still require
separate measurements. [Guest query exchange controls](prefill-guest-query-check.json)

The stock collector accepts `--prefill-attention-partials` to capture the
first and last TC2 output row of each draft prefill chunk. Each sampled row
contains 24 heads. Each head contributes 256 weighted-value accumulators,
a local score maximum and a softmax sum. The observer matches the kernel's
output pointer to the selected worker buffer and to the partial exchange on
the same stream. It handles immediate and deferred FP16 combines and the
immediate FP32 combine. It copies 49,536 bytes per rank and chunk before
the next chunk can reuse that buffer.

The reference checker uses the cache stripe recorded in the same stock run
to count visible keys separately for each rank and endpoint. With zero
visible keys it expects zero accumulators, negative infinity for the
maximum, and a zero sum. Each populated head must have a finite maximum,
finite accumulators and a sum between one and the visible key count within
rounding tolerance.

The staged SM86 builder accepts `--query-precision fp32` for full-precision
peer queries. Its default FP16 build produces the same guest instructions
as before. Both variants were built on DHD. The first four-card comparison
against physical stock partials is pending.
[CPU fixture and kernel build results](prefill-attention-partials-check.json)

Add `--mtp-verify-attention-partials FP16_SASS FP32_SASS` to a guest build
that already uses `--mtp-verify-query-receive`. Supply the two SM86 code
sections recorded in the stock TC2 control. Each chunk uses the observed
peer-query precision. Each rank reads the six local query heads and the
18 heads received in its own VRAM, then scores the keys in its causal
cache stripe. The guest uses that request's cache capacity to locate the
key, value and scale planes.

For each endpoint the copy engine reads 24,768 bytes of FP32 partials
into coherent guest RAM. The verifier compares their bits with the
stock capture. A mismatch identifies the prompt, token, rank, head and
accumulator, maximum or sum. The 64-token fixture checked 16 endpoint
rows across both prompts. The 1,094-token fixture checked 80. The
assembled launch and copy descriptors passed CPU controls, and each
image booted twice in QEMU with the cards absent. Four-card numerical
parity awaits the physical run.
[Guest attention controls](prefill-guest-attention-partials-check.json)

The stock collector's `--prefill-attention-output` option samples the
input and output of the draft attention output projection. On each rank
it matches the six-head combine to its scored partials, QKV gate buffer,
stream, strides and gate offset. It reads the first and last BF16 row on
entry to the layer's W8 projection and the corresponding FP32 rows when
that call returns. The receipt records the stock projection dispatches
and verifies coverage of the chunk's rows. For deferred FP16 combines,
the observer tracks both pending slots and checks the saved producer
pointers when the matching slot resumes.

For each sampled token, the projection takes 1,536 BF16 values and writes
2,560 rank-local FP32 values before reduction. CPU fixtures checked all
sampled bytes on both prompts, both combine widths, and immediate and
deferred execution. The hardware capture awaits completion of the
four-card stream check. [Observer controls](prefill-attention-output-check.json)

With the stock output capture available, add
`--mtp-verify-attention-combine KERNEL_DIR` to the guest partial-score
build. The directory supplies the pinned SM86 `bp_send16.sass`,
`bp_send32.sass`, `bp_combine16.sass` and `bp_combine32.sass` programs.
The guest replays each chunk synchronously using its observed partial
exchange precision. Each sender packs the six heads owned by each
destination. The copy engine transfers those records through coherent
guest RAM into the sender's slot on the destination. FP16 wire records
occupy 528 bytes per head and FP32 records occupy 1,032 bytes. The slot
stride stays fixed for both formats.

After all twelve directed transfers complete, each rank applies the stock
gated combine and stores 1,536 BF16 values per token. The guest compares
the first and last rows of each chunk with the stock input to the output
projection. Two controlled prompt lengths exercised all routes, both
wire formats and the split transfer for a full FP32 window. Physical
four-card numerical parity and the output projection remain pending.
[Guest combine controls](prefill-guest-attention-combine-check.json)

Add `--mtp-verify-attention-projection` to a guest combine build to
compare each rank's output with the stock capture before the all-reduce.
The guest reads 1,536 BF16 values per row and applies the rank's
`MTP-r*-out.bin` checkpoint shard. It replays the captured quantization
and W8A8 matrix launches, or the stock 32-row BF16-input GEMM. Staging
checks the program names, launch geometry and row coverage. It reports
unsupported kernels with their rank and token position.

Each sampled row contains 2,560 FP32 values (10,240 bytes). The verifier
compares all bits and reports the first differing element. In CPU
controls, the 64-token fixture checked 16 rows and the 1,094-token
fixture checked 80. Four-card numerical parity awaits the physical
capture and guest run. [Guest projection controls](prefill-guest-attention-projection-check.json)
