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
