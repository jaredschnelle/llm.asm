"""Add output-head readbacks to a private stock checkout with opening_trace."""
from pathlib import Path
import sys


source=Path(sys.argv[1])/"src/flash/flash.cu"
code=source.read_text()
if "static void opening_trace(" not in code:
    raise ValueError("apply trace_opening.py to a private stock checkout first")


def after(anchor,extra):
    global code
    if code.count(anchor)!=1:
        raise ValueError(anchor)
    code=code.replace(anchor,anchor+"\n"+extra)


def capture(w,map_name,guard):
    return f'''    if (m==4 && {guard} && getenv("QFN_OPENING_HEAD_TRACE")) {{
        opening_trace(p_.rank,48,m,"head-x",x_,size_t(m)*H*2,st_);
        opening_trace(p_.rank,48,m,"head-q",{w}.q,size_t({w}.n)*H,st_);
        opening_trace(p_.rank,48,m,"head-s",{w}.s,size_t({w}.n)*H/64,st_);
        opening_trace(p_.rank,48,m,"head-map",{map_name},size_t({w}.n)*4,st_);
        opening_trace(p_.rank,48,m,"head-logits",logits_,size_t(m)*{w}.n*4,st_);
    }}'''


after("    gemv_w8(w, x_, H, logits_, w.n, m, st_);",capture("w","map","!draft"))
start=code.index("void Worker::head_sample(int m, int* dst)")
finish=code.index("\n}",start)
sampled=code[start:finish]
projection="    gemv_w8(lm_, x_, H, logits_, nv, m, st_);"
if sampled.count(projection)!=1:
    raise ValueError("stock sampled output projection changed")
code=code[:start]+sampled.replace(projection,projection+"\n"+capture("lm_","lmap_","!con_"))+code[finish:]
# Scope the final check to the non-draft greedy head. The stock sampling
# path uses the same logits, but makes its own selection.
end="    argmax_final(pairs_all_, p_.ngpu, m, dst, st_);\n}\n\nvoid Worker::body_mtp"
if code.count(end)!=1:
    raise ValueError("stock greedy head finalization changed")
code=code.replace(end,end.replace("\n}",'''
    if (m==4 && !draft && getenv("QFN_OPENING_HEAD_TRACE")) {
        opening_trace(p_.rank,48,m,"head-pairs",pairs_,size_t(m)*8,st_);
        opening_trace(p_.rank,48,m,"head-ids",dst,size_t(m)*4,st_);
    }
}''',1))
source.write_text(code)
