"""Instrument a private Chevron checkout to capture four-row decode comparisons."""
from pathlib import Path
import sys

source = Path(sys.argv[1])/"src/flash/flash.cu"
code = source.read_text()


def insert(before, addition):
    global code
    if code.count(before) != 1:
        raise ValueError(before)
    code = code.replace(before, addition + before)


insert("void Worker::gdn(", r'''
// This correctness executable writes the first four-token opening only.
static void opening_trace(int rank, int layer, int rows, const char* label,
                          const void* src, size_t bytes, cudaStream_t stream) {
    const char* dir = getenv("QFN_OPENING_TRACE");
    if (!dir || rows != 4) return;
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/L%02d-r%d-%s.bin", dir, layer, rank, label);
    if (n < 0 || size_t(n) >= sizeof(path)) abort();
    std::vector<unsigned char> host(bytes);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), src, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    FILE* fp = fopen(path, "wbx");
    if (!fp || fwrite(host.data(), 1, bytes, fp) != bytes || fclose(fp)) abort();
}
''')
insert("        if (L.full) qsa(L, li, 0, m);", r'''        if (li == 1)
            opening_trace(p_.rank, li, m, "after-ple", R_, size_t(m)*RW*4, st_);
        opening_trace(p_.rank, li, m, "attn-x", x_, size_t(m)*H*2, st_);
        opening_trace(p_.rank, li, m, "attn-xh", xh_, size_t(m)*H*2, st_);
        opening_trace(p_.rank, li, m, "attn-inj", inj_, size_t(m)*HC*4, st_);
''')
insert('    KCHK("dn_out gemv");', r'''    opening_trace(p_.rank, li, m, "dn-proj", proj_, size_t(m)*ld*4, st_);
    {
        opening_trace(p_.rank, li, m, "weight-ab", L.dn_ab.w, size_t(L.dn_ab.n)*H*2, st_);
        opening_trace(p_.rank, li, m, "weight-conv", L.conv_w, size_t(ch)*8, st_);
        opening_trace(p_.rank, li, m, "weight-A", L.A, size_t(vl)*4, st_);
        opening_trace(p_.rank, li, m, "weight-dt", L.dtb, size_t(vl)*4, st_);
        opening_trace(p_.rank, li, m, "weight-norm", L.dn_norm, size_t(DV)*2, st_);
        opening_trace(p_.rank, li, m, "step", stepc_, 4, st_);
        opening_trace(p_.rank, li, m, "accepted", posd_+1, 4, st_);
    }
    opening_trace(p_.rank, li, m, "dn-ab", proj2_, size_t(m)*2*vl*4, st_);
    opening_trace(p_.rank, li, m, "dn-conv", cv, size_t(m)*ch*4, st_);
    opening_trace(p_.rank, li, m, "dn-recurrent", o, size_t(m)*vl*DV*4, st_);
    opening_trace(p_.rank, li, m, "dn-normalized", ah_, size_t(m)*vl*DV*2, st_);
    opening_trace(p_.rank, li, m, "dn-part", part_, size_t(m)*H*4, st_);
''')
insert("        hc_read(L.hcm, m, true);\n        moe(L, m);",r'''        opening_trace(p_.rank, li, m, "attn-sum", y_, size_t(m)*H*4, st_);
''')
insert("        moe(L, m);\n        next_hc_ = li + 1",r'''        opening_trace(p_.rank, li, m, "mlp-r", R_, size_t(m)*RW*4, st_);
        opening_trace(p_.rank, li, m, "mlp-x", x_, size_t(m)*H*2, st_);
        opening_trace(p_.rank, li, m, "mlp-xh", xh_, size_t(m)*H*2, st_);
        opening_trace(p_.rank, li, m, "mlp-inj", inj_, size_t(m)*HC*4, st_);
''')
insert("        next_hc_ = li + 1 < p_.l1 ? &L_[li + 1].hca : p_.last() ? &mixer_ : nullptr;\n        hc_write(m);",r'''        opening_trace(p_.rank, li, m, "expert-part", part_, size_t(m)*H*4, st_);
        opening_trace(p_.rank, li, m, "expert-ids", gsel_, size_t(m)*TOPK*4, st_);
        opening_trace(p_.rank, li, m, "expert-weights", gw_, size_t(m)*TOPK*4, st_);
        opening_trace(p_.rank, li, m, "expert-shared", gsh_, size_t(m)*4, st_);
        {
            opening_trace(p_.rank, li, m, "group-map", L.gmap, size_t(NE+1)*NGRP*4, st_);
            opening_trace(p_.rank, li, m, "job-count", njobs_, 4, st_);
        }
        if (p_.rank == 0) {
            opening_trace(0, li, m, "router-q", L.router8.q, size_t(528)*H, st_);
            opening_trace(0, li, m, "router-s", L.router8.s, size_t(528)*H/64, st_);
        }
''')
insert("        steer_mark(li, nullptr);  // the layer output:",r'''        opening_trace(p_.rank, li, m, "expert-sum", y_, size_t(m)*H*4, st_);
''')
insert("    if (dh) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(part_), (size_t)m * H, dh + 11);", r'''    opening_trace(p_.rank, li, m, "qsa-proj", proj_, size_t(m)*ld*4, st_);
    opening_trace(p_.rank, li, m, "qsa-index", proj2_, size_t(m)*(IDX_NH+1)*IDX_HD*4, st_);
    opening_trace(p_.rank, li, m, "qsa-combined", ab_, size_t(m)*ql*HD*2, st_);
    opening_trace(p_.rank, li, m, "qsa-part", part_, size_t(m)*H*4, st_);
    if (li == 3) {
        for (int t=0; t<m; ++t) {
            char label[32];
            snprintf(label,sizeof(label),"qsa-q-row%d",t);
            opening_trace(p_.rank,li,m,label,qbuf_+(size_t(t)*(NQ+4)+p_.q0)*HD,size_t(ql)*HD*4,st_);
        }
        opening_trace(p_.rank,li,m,"qsa-softmax-part",attn_x_,size_t(m)*NQ*(HD+2)*4,st_);
        opening_trace(p_.rank,li,m,"qsa-index-query",gates_,size_t(m)*IDX_NH*IDX_HD*4,st_);
        opening_trace(p_.rank,li,m,"qsa-index-tail",L.ik_tail,size_t(m)*IDX_HD*4,st_);
        if (p_.own0 == 0) {
            opening_trace(p_.rank,li,m,"qsa-k",L.kc,size_t(m)*NKV*HD,st_);
            opening_trace(p_.rank,li,m,"qsa-v",L.vc,size_t(m)*NKV*HD,st_);
            opening_trace(p_.rank,li,m,"qsa-ks",L.ks,size_t(m)*NKV*4,st_);
            opening_trace(p_.rank,li,m,"qsa-vs",L.vs,size_t(m)*NKV*4,st_);
            opening_trace(p_.rank,li,m,"qsa-index-pooled",L.ikb,IDX_HD*2,st_);
        }
    }
''')
source.write_text(code)
