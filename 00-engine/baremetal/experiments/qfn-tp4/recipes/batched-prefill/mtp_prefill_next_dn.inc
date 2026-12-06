; Run layer zero at the second target opening using the same private state
; that the first opening populated. Each new prompt arms this transition once.
s2_next_dn:
    push r15
    mov eax,[fm_desc]
    push rax
    cmp dword [s2_next_dn_armed],1
    jne .failed
    mov dword [s2_next_dn_armed],0
    cmp dword [s2_rows_valid],1
    jne .failed
    mov ecx,[s2_next_position]
    sub ecx,PW_LENGTH
    lea eax,[rcx-1]
    cmp eax,3
    ja .failed
    mov dword [s2_dn_step],2
    mov [s2_dn_step+4],ecx
    mov dword [fm_desc],0
    xor edi,edi
    call tr_load
    test eax,eax
    jz .failed
    call tr_dn_descriptors
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    bd_copy HC_R,S2_RESIDUAL,4*HC_ROW
    s2_forward_dn_slot 0
    zh_sample OD_PART,4*OUT_N*4,259,PW_LENGTH
    zh_sample S2_DN_STATE+OD_PEND,4*DN_ROW,260,PW_LENGTH
    ; The second target call writes the even bank after consuming the odd one.
    zh_sample S2_DN_STATE+OD_RP,4*12*258*4,261,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    mov dword [s2_dn_step],1
    mov dword [s2_dn_step+4],0
    pop rcx
    mov [fm_desc],ecx
    pop r15
    ret

align 4,db 0
s2_next_dn_armed: dd 0
