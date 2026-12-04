"""Add readbacks of the first ordinary self-fed row to the stock opening-trace build."""
from pathlib import Path
import sys


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(old)
    return src.replace(old, new)


source, output = map(Path, sys.argv[1:])
code = source.read_text()
code = replace(code, 'const char* dir = getenv("QFN_OPENING_TRACE");\n    if (!dir || rows != 4) return;',
'''const char* dir = getenv("QFN_CONTINUATION_TRACE");
    if (!dir || rows != 1 || !continuation_active) return;
    if (!strncmp(label, "weight-", 7) || !strncmp(label, "router-", 7)
        || !strcmp(label, "group-map") || !strcmp(label, "head-q") || !strcmp(label, "head-s")
        || !strcmp(label, "head-map")) return;''')
code = replace(code, "static void opening_trace(", "static thread_local bool continuation_active;\nstatic void opening_trace(")
code = replace(code, "    curpos_ = posd_;\n    k_step_bump", '''    curpos_ = posd_;
    continuation_active = false;
    if (m == 1 && getenv("QFN_CONTINUATION_TRACE")) {
        int position;
        CUDA_CHECK(cudaMemcpyAsync(&position, posd_, 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        continuation_active = position == 4;
    }
    k_step_bump''')
code = replace(code, '        KCHK("k_embed");\n    }\n    for (int li', '''        KCHK("k_embed");
        opening_trace(p_.rank, 0, m, "embedding", R_, size_t(m)*RW*4, st_);
        opening_trace(p_.rank, 0, m, "token", toks, size_t(m)*4, st_);
    }
    for (int li''')
code = replace(code, "            ple(L, 0, m, nullptr);", '''            opening_trace(p_.rank, li, m, "ple-input", pler_, size_t(m)*H*2, st_);
            ple(L, 0, m, nullptr);''')
code = replace(code, "        if (dump_) {  // debug (eager only): residual after every layer ([48][m][10240])",
'''        if (continuation_active && !dump_) {
            flush_y(m);
            opening_trace(p_.rank, li, m, "exit", R_, size_t(m)*RW*4, st_);
        }
        if (dump_) {  // debug (eager only): residual after every layer ([48][m][10240])''')
code = code.replace('m==4 && !draft && getenv("QFN_OPENING_HEAD_TRACE")','continuation_active && !draft')
code = code.replace('m==4 && !con_ && getenv("QFN_OPENING_HEAD_TRACE")','continuation_active && !con_')
with output.open("x") as out:
    out.write(code)
