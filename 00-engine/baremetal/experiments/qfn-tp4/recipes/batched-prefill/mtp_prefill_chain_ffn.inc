; The attention projection and index rows above CM_XH are retired.
; Keep the earlier injection and the updated ZC_SUM available for verification.
%define CF_INJ ((CM_XH+5120+255)&~255)
%define CF_X (CF_INJ+256)
%define CF_XH (CF_X+5120)
%if CF_XH+5120 > ZC_EN
%error "Chained FFN output overlaps draft projection data"
%endif

chain_mixer_run cf_run,pf_weights,0x434600,CF_INJ,CF_X,CF_XH,119
