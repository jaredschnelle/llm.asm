; The target's 642 expert slots extend furthest into the existing 960 MiB
; rank-local allocation. The ranges below must survive both target and draft.
%define HT_BEGIN ((BJ_GROUPS+BJ_MAX_GROUPS*VB_GROUP_BYTES+4095)&~4095)
%define HT_RES HT_BEGIN
%define HT_IDS (HT_RES+4*40960)
%define HT_STATE ((HT_IDS+16+255)&~255)
%define HT_CACHE ((HT_STATE+128+4095)&~4095)
%define HT_END (HT_CACHE+1106*1040+16)
