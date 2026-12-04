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
    if (li == 1) {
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
source.write_text(code)
