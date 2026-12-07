; One-row chained projection. ZH_ID and EC_CARRY are live guest results.
%define ZC_EM ((ZH_ID+12+255)&~255)
%ifdef S2_VERIFY_DRAFT_HEAD
%define ZC_INPUT_ID(position) (ZH_ID+4*((position)-PW_LENGTH))
%else
%define ZC_INPUT_ID(position) ZH_ID
%endif
%define ZC_WE (ZC_EM+5120)
%define ZC_WH (ZC_WE+5120)
%define ZC_IDS (ZC_WH+20480)
%define ZC_POS (ZC_IDS+8)
%define ZC_EW ((ZC_POS+8+255)&~255)
%define ZC_HW (ZC_EW+PC_WEIGHT)
%define ZC_EN (ZC_HW+PC_WEIGHT)
%define ZC_HN (ZC_EN+5120)
%define ZC_FE (ZC_HN+20480)
%define ZC_FH (ZC_FE+10240)
%define ZC_SUM (ZC_FH+40960)
%if ZC_SUM+40960 > M2_VA_SMOKE_VRAM+PF_ARENA_MIB*1024*1024
%error "Chained draft projection exceeds rank-local VRAM"
%endif

%macro zc_gemv 5-6
    hc_launch zh_gemv,zh_gemv_end,40,4096,160,1,160,%5
    rec_ptr 0x160,%1
%if %0 == 6
    rec_ptr 0x168,%6
%else
    rec_ptr 0x168,%1+PC_QBYTES
%endif
    mov dword [rdi+0x170],2560
    rec_ptr 0x178,%2
    mov dword [rdi+0x180],2560
    rec_ptr 0x188,%3
    mov dword [rdi+0x190],2560
    mov dword [rdi+0x194],%4
    qs_submit
%endmacro

; A sixth argument supplies the live token buffer for a post-acceptance draft.
; In that mode the third argument is the offset from the current target position.
%macro chained_projection 4-7
%assign %%read_position 0
%ifdef S2_FOLLOWUP_PREPARED
%assign %%read_position (%0 >= 6)
%endif
%if %0 >= 6
    %define %%token %6
%else
    %define %%token ZC_INPUT_ID(%2)
%endif
%1:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,0x1100000000
%if %%read_position
    ; The CPU already needs this token for the embedding lookup. Fetch the
    ; target position in the same copy for the scalar preparation-kernel ABI.
    mov rsi,S2_ACCEPT+16
    mov edx,%%token-(S2_ACCEPT+16)+4
%else
    mov rsi,%%token
    mov edx,4
%endif
    call m2_dma_copy
    test eax,eax
    jz .failed
    lfence
%if %%read_position
    mov eax,[vf_buffer]
    mov edi,[vf_buffer+%%token-(S2_ACCEPT+16)]
    ; The current target window contains four candidate rows. A bad position
    ; must fail before any following kernel can use it to address the cache.
%ifdef S2_ACCEPT_STREAM
    cmp eax,[as_position]
    jne .failed
%else
    lea edx,[rax-(PW_LENGTH+1)]
    cmp edx,3
    ja .failed
%endif
%if %3 != 0
    add eax,%3
%endif
    test r15d,r15d
    jnz .check_position
    mov [s2_followup_position],eax
.check_position:
    cmp eax,[s2_followup_position]
    jne .failed
%else
    mov edi,[vf_buffer]
%endif
    test r15d,r15d
    jnz .compare_id
    mov r14d,edi
.compare_id:
    cmp edi,r14d
    jne .failed
    call qfn_text_embedding
    test rax,rax
    jz .failed
    mov rsi,rax
    mov rdi,ZC_EM
    mov edx,5120
    call pm_upload
    test eax,eax
    jz .failed
    ; The packed normalization parameters end immediately before the local
    ; identity token table. The first entry selects row zero of ZC_EM.
%ifdef QFN_RESIDENT_DRAFT_FC
    fc_bind rbp,.failed
%else
    mov rdi,ZC_WE
    lea rsi,[pw_config]
    mov edx,25600+8
    call pm_upload
    test eax,eax
    jz .failed
%endif
%if %0 >= 6
    hc_launch zc_setpos,zc_setpos_end,10,0,1,1,1,%4
    rec_ptr 0x160,ZC_POS
    rec_ptr 0x168,S2_ACCEPT+16
    mov dword [rdi+0x170],%3
    qs_submit
%else
    mov rdi,ZC_POS
    lea rsi,[%3]
    mov edx,8
    call pm_upload
    test eax,eax
    jz .failed
%endif
%ifndef QFN_RESIDENT_DRAFT_FC
    mov rdi,ZC_EW
    lea rsi,[pc_weights]
    mov edx,2*PC_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
%endif
    hc_launch pw_code,pw_code_end,32,128,1,5,256,%4+1
    rec_ptr 0x160,ZC_EM
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x168,[rbp+48]
%else
    rec_ptr 0x168,ZC_IDS
%endif
    rec_ptr 0x170,EC_CARRY
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x178,[rbp+32]
%else
    rec_ptr 0x178,ZC_WE
%endif
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x180,[rbp+40]
%else
    rec_ptr 0x180,ZC_WH
%endif
    rec_ptr 0x188,ZC_EN
    rec_ptr 0x190,ZC_HN
    qs_submit
%ifdef QFN_RESIDENT_DRAFT_FC
    zc_gemv [rbp],ZC_EN,ZC_FE,1,%4+2,[rbp+8]
%else
    zc_gemv ZC_EW,ZC_EN,ZC_FE,1,%4+2
%endif
%ifdef QFN_RESIDENT_DRAFT_FC
    zc_gemv [rbp+16],ZC_HN,ZC_FH,4,%4+3,[rbp+24]
%else
    zc_gemv ZC_HW,ZC_HN,ZC_FH,4,%4+3
%endif
    mp_merge ZC_FE,ZC_FH,ZC_SUM,1,%4+4
%if %0 >= 6
%if %0 == 7
    %assign %%sample %7
%else
    %assign %%sample 214
%endif
    zh_sample %%token,4,%%sample,%2
    zh_sample ZC_POS,4,%%sample+1,%2
    zh_sample EC_CARRY,40960,%%sample+2,%2
    zh_sample ZC_SUM,40960,%%sample+3,%2
%else
    zh_sample %%token,4,96,%2
    zh_sample ZC_POS,4,97,%2
    zh_sample ZC_EM,5120,98,%2
    zh_sample EC_CARRY,40960,99,%2
    zh_sample ZC_EN,5120,100,%2
    zh_sample ZC_HN,20480,101,%2
    zh_sample ZC_FE,10240,102,%2
    zh_sample ZC_FH,40960,103,%2
    zh_sample ZC_SUM,40960,104,%2
%endif
    inc r15d
    cmp r15d,4
    jb .rank
%if %0 >= 5
    call %5
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%if %0 < 6
align 8, db 0
%3: dd %2,0
%endif
%endmacro

%ifdef CM_VERIFY_MIXER
chained_projection zc_project,PW_LENGTH,zc_position,0x5a4300,cm_run
%else
chained_projection zc_project,PW_LENGTH,zc_position,0x5a4300
%endif

%ifdef S2_VERIFY_HEADS
zc_sequence:
    call zc_project
    test eax,eax
    jz .done
    jmp z2_project
.done:
    ret
chained_projection z2_project,PW_LENGTH+1,z2_position,0x5a3200,c2_mixer
%endif

%ifdef CM_VERIFY_MIXER
%include "drivers/nvidia_ga10x/mtp_prefill_chain_mixer.inc"
%endif
