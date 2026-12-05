%macro mp_dense 5-6 [mp_rows]
    hc_launch mp_gemv,mp_gemv_end,40,4096,160,1,160,%5
    rec_ptr 0x160,%1
    rec_ptr 0x168,%1+MP_QSIZE
    mov dword [rdi+0x170],MP_H
    rec_ptr 0x178,%2
    mov dword [rdi+0x180],MP_H
    rec_ptr 0x188,%3
    mov dword [rdi+0x190],MP_H
    mov eax,%6
    imul eax,%4
    mov [rdi+0x194],eax
    qs_submit
%endmacro

%macro mp_prepare 6
    hc_launch mp_prep,mp_prep_end,32,128,1,5,256,%6
    mov eax,%5
    mov [rbx+12*4],eax
    mov [rdi+0x0c],eax
    rec_ptr 0x160,%1
    rec_ptr 0x168,MP_IDS
    rec_ptr 0x170,%2
    rec_ptr 0x178,MP_WE
    rec_ptr 0x180,MP_WH
    rec_ptr 0x188,%3
    rec_ptr 0x190,%4
    qs_submit
%endmacro

%macro mp_merge 5
    hc_launch mp_combine,mp_combine_end,22,0,1,1,512,%5
    mov eax,%4
    mov [rbx+12*4],eax
    mov [rdi+0x0c],eax
    rec_ptr 0x160,%1
    rec_ptr 0x168,%2
    rec_ptr 0x170,%3
    qs_submit
%endmacro
