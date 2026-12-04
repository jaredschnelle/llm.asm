; Each device owns its GSP buffers, GMMU, channels, fences and VRAM allocator.
; In the pair test a single CPU submits sequentially to either GPU. GS holds
; the active context for scalar accesses. Materialize a linear (DMA-capable)
; pointer explicitly when passing buffers to the firmware or copy engine.
%ifdef GA10X_PAIR
%ifdef GA10X_FOUR
%define GA10X_RANKS 4
%else
%define GA10X_RANKS 2
%endif
%define GPU_FIELD(x) gs:abs (x - ga10x_state_begin)
%macro gpu_addr 2
    mov %1,[rel active_ga10x_context]
    lea %1,[%1 + (%2 - ga10x_state_begin)]
%endmacro
%else
%define pair_fw_count fw_frame_count
%define pair_fw_frames fw_frames
%define pair_fw_tables fw_tables
%define GPU_FIELD(x) rel x
%macro gpu_addr 2
    lea %1,[rel %2]
%endmacro
%endif
