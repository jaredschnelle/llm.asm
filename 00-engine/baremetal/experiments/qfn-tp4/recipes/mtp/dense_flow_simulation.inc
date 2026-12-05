; Reuse the score harness's four-rank selection, DMA and kernel callbacks.
section .text
%macro say 1
%endmacro
%include "dense_transfer_ops.inc"
global run_dense_flow, md_case, md_buffers
run_dense_flow:
    mov [event_fn],rdi
    jmp md_run
%include "dense_score_guest.inc"
section .data.rel.ro
md_buffers: dq MD_KV,MD_BOUNDS,MD_WARP,MD_SPLIT
