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
