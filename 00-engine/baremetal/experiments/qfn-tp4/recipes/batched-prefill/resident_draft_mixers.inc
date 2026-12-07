; The three immutable draft mixers follow the target vocabulary head.
; rsi = first available byte in the owning rank's allocation.
DM_BYTES_PER_MIXER equ 6894080
DM_BYTES           equ 3*DM_BYTES_PER_MIXER

dm_preload_rank:
    push r12
    mov r12,rsi
%macro dm_upload 2
    lea rdi,[r12+%2*DM_BYTES_PER_MIXER]
    lea rsi,[%1]
    mov edx,DM_BYTES_PER_MIXER
    call pm_upload
    test eax,eax
    jz .done
%endmacro
    dm_upload pm_weights,0
    dm_upload pf_weights,1
    dm_upload zm_weights,2
%unmacro dm_upload 2
.done:
    pop r12
    ret

; r15d selects the headless rank. ht_bound is published after all uploads succeed.
; Keep the address in callee-saved r14 across the three mixer launches.
%macro dm_bind 2
    cmp r15d,4
    jae %2
    lea rax,[ht_bound]
    mov r14,[rax+r15*8]
    test r14,r14
    jz %2
%ifidni %1,pm_weights
    add r14,HT_BYTES
%elifidni %1,pf_weights
    add r14,HT_BYTES+DM_BYTES_PER_MIXER
%elifidni %1,zm_weights
    add r14,HT_BYTES+2*DM_BYTES_PER_MIXER
%else
    %error "Unknown draft mixer weight source"
%endif
%endmacro

%macro dm_weight_ptr 2
    lea rax,[r14+%2]
    mov [rdi+%1],rax
%endmacro
