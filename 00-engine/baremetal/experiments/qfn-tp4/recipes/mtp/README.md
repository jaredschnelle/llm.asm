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
