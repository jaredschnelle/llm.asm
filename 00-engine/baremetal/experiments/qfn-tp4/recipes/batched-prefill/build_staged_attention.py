"""Build Chevron's two-head attention kernel for the synchronous flat-KV guest."""
import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

EXPECTED_HEADER = "116f5a15ddcdf1dac19ef34714c7e6e7116277d22c51cba34b0b3c566a2db8f0"

def kernel_source(header):
    if hashlib.sha256(header.read_bytes()).hexdigest() != EXPECTED_HEADER:
        raise ValueError("Expected the pinned Chevron attention header from c3f8ca7")
    source = header.read_text()
    signature = "__global__ void __launch_bounds__(64 * RG) k_qsa_attn_tc2("
    start = source.index(signature)
    end = source.index("\n// merge the key splits", start)
    kernel = source[start:end].replace(signature, 'extern "C" __global__ void __launch_bounds__(128) bsa_staged_tc2(')
    kernel = kernel.replace("    extern __shared__", "    constexpr int RG=2; constexpr bool Q16=true;\n    extern __shared__")
    kernel = kernel.replace("    __shared__ unsigned s_s;", "    constexpr unsigned s_s=2;")
    start = kernel.index("    if (threadIdx.x == 0)")
    end = kernel.index("    const int owner", start)
    kernel = kernel[:start] + kernel[end:]
    start = kernel.index("    const size_t rb0")
    end = kernel.index("    __half* Ks", start)
    kernel = kernel[:start] + "    constexpr size_t rb0=0;\n" + kernel[end:]
    kernel = kernel.replace("kv_rowp(km,", "kv_rowp(KvMap{},")
    kernel = kernel.replace("xq.recv[p.rank]", "xq.recv[0]").replace("dst.o[z]", "dst.o[0]")
    return '#include "flash_kernels.cuh"\nnamespace flash {\n' + kernel + '\n}\n'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chevron", type=Path, help="configured Chevron checkout containing src/ and build/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--nvcc", default="/usr/local/cuda/bin/nvcc")
    args = parser.parse_args()
    root = args.chevron.resolve()
    flash = root / "src/flash"
    includes = root / "build/CMakeFiles/flash_run.dir/includes_CUDA.rsp"
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "staged_tc2.cu").write_text(kernel_source(flash / "flash_kernels.cuh"))
        subprocess.run([args.nvcc, "-std=c++20", "--expt-relaxed-constexpr", "-O3", "--use_fast_math",
                        "-DNDEBUG", "-arch=sm_86", "--cubin", "--entries", "bsa_staged_tc2",
                        "-I" + str(flash), "-I" + str(root / "src"), "--options-file", str(includes),
                        "staged_tc2.cu", "-o", str(args.output.resolve())], cwd=work, check=True)

if __name__ == "__main__":
    main()
