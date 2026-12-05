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
