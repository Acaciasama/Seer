"""Build the CUDA extensions used by Seer."""
from itertools import product
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
DTYPES = [("f16", "u8", "u16")]
SPLITS = [16, 32, 64, 80, 96, 128]


def specializations():
    """Yield every compiled kernel specialization."""
    return product(DTYPES, SPLITS, [512], [128], [128], [64], [256])


def generate_sources():
    """Generate registration units from their checked-in templates."""
    cuda = (ROOT / "Interface.template.cu").read_text()
    cpp = (ROOT / "bindings.template.cpp").read_text()
    specs = list(specializations())
    for dtypes, ns, nlist, head_dim, tile, pq_dim, codebook in specs:
        args = ", ".join(map(str, (*dtypes, ns, nlist, tile, head_dim, pq_dim, codebook)))
        cuda += f"register_flash_decoding_allocated_buffer({args});\n"
        cpp += f"declare_flash_decoding_allocated_buffer({args});\n"
    cpp += "PYBIND11_MODULE(bindings, module) {\n"
    for (float_type, code_type, index_type), ns, nlist, head_dim, tile, pq_dim, codebook in specs:
        symbol = (f"flash_decoding_allocated_buffer_{float_type}{code_type}{index_type}_"
                  f"Ns{ns}Nls{nlist}Lt{tile}d{head_dim}M{pq_dim}C{codebook}")
        cpp += f'    module.def("{symbol}", &{symbol});\n'
    cpp += "}\n"
    (ROOT / "Interface.cu").write_text(cuda)
    (ROOT / "bindings.cpp").write_text(cpp)


generate_sources()
NVCC_FLAGS = ["-O3", "--use_fast_math", "-ftz=true", "--threads=8"]
setup(
    name="seer-kernels",
    version="0.1.0",
    description="CUDA kernels for Seer sparse attention",
    ext_modules=[
        CUDAExtension(name="ivf", sources=[str(ROOT / "ivf_cal.cu")],
                      include_dirs=[str(ROOT), str(ROOT / "core")],
                      extra_compile_args={"cxx": ["-O3"], "nvcc": NVCC_FLAGS}),
        CUDAExtension(name="bindings", sources=[str(ROOT / "Interface.cu"), str(ROOT / "bindings.cpp")],
                      include_dirs=[str(ROOT), str(ROOT / "core")],
                      extra_compile_args={"cxx": ["-O3"], "nvcc": NVCC_FLAGS}),
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.10",
)
