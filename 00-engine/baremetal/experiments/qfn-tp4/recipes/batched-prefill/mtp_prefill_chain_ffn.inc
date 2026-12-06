; The attention projection and index rows above CM_XH are retired.
; Keep the earlier injection and the updated ZC_SUM available for verification.
%define CF_INJ ((CM_XH+5120+255)&~255)
%define CF_X (CF_INJ+256)
%define CF_XH (CF_X+5120)
%if CF_XH+5120 > ZC_EN
%error "Chained FFN output overlaps draft projection data"
%endif

%ifdef CT_VERIFY_ROUTER
chain_mixer_run cf_run,pf_weights,0x434600,CF_INJ,CF_X,CF_XH,119,PW_LENGTH,ct_route
%include "drivers/nvidia_ga10x/mtp_prefill_chain_router.inc"
%else
chain_mixer_run cf_run,pf_weights,0x434600,CF_INJ,CF_X,CF_XH,119,PW_LENGTH
%endif

%ifdef S2_VERIFY_ROUTER
chain_mixer_run c2_ffn,pf_weights,0x434700,CF_INJ,CF_X,CF_XH,119,PW_LENGTH+1,c2_router
%elifdef S2_VERIFY_FFN
chain_mixer_run c2_ffn,pf_weights,0x434700,CF_INJ,CF_X,CF_XH,119,PW_LENGTH+1
%endif
