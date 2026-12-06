%macro md_grid 2
    mov eax,%1
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    mov eax,%2
    mov [rbx+14*4],eax
    mov [rdi+0x14],eax
%endmacro

%macro md_score_dispatch 3
    hc_launch md_warp,md_warp_end,MTP_DENSE_WARPS_REGS,MTP_DENSE_WARPS_SHARED,2,1,32,0x4d4401
    md_grid [md_warp_count],%3
    rec_ptr 0x160,%1
%ifidni %2,CT_CACHE
%ifdef MD_TARGET_TRUNK
    ct_cache_ptr 0x168,0
%else
    rec_ptr 0x168,%2
%endif
%else
    rec_ptr 0x168,%2
%endif
    rec_ptr 0x170,MD_WARP
    mov eax,[md_slots]
    mov [rdi+0x178],eax
    rec_ptr 0x180,MD_BOUNDS
    qs_submit
    hc_launch md_merge_w,md_merge_w_end,MTP_DENSE_MERGE_WARPS_REGS,MTP_DENSE_MERGE_WARPS_SHARED,24,1,256,0x4d4402
    md_grid [md_splits],%3
    rec_ptr 0x160,MD_WARP
    mov rax,MS_PART
    cmp dword [md_splits],1
    je .warp_dest
    mov rax,MD_SPLIT
.warp_dest:
    mov [rdi+0x168],rax
    qs_submit
    cmp dword [md_splits],1
    je .done
    hc_launch md_merge_s,md_merge_s_end,MTP_DENSE_MERGE_SPLITS_REGS,MTP_DENSE_MERGE_SPLITS_SHARED,24,1,256,0x4d4403
    md_grid %3,1
    rec_ptr 0x160,MD_SPLIT
    rec_ptr 0x168,MS_PART
    mov eax,[md_splits]
    mov [rdi+0x170],eax
    qs_submit
.done:
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

%endmacro
