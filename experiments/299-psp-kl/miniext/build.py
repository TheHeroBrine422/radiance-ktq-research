import os, sys
sys.path[:0] = [sys.argv[1]]            # the exllamav3 fork (for util.cuda_flags only; the package __init__ must not import the real ext: use the stub path first)
import importlib.util
spec = importlib.util.spec_from_file_location("cuda_flags", os.path.join(sys.argv[1], "exllamav3", "util", "cuda_flags.py")); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
import torch
from torch.utils import cpp_extension as C
src = os.path.join(sys.argv[1], "exllamav3", "exllamav3_ext"); here = os.path.dirname(os.path.abspath(__file__))
hip = bool(torch.version.hip)
cflags, cuda = ["-O3"], F.cuda_cflags(cuda_home=C.CUDA_HOME, hip=hip)
if hip:
    F.use_rocm_sdk_devel(C); inc = F.hip_include_flags(src); cflags += inc; cuda += inc; F.patch_hip_ninja_file_writer(C)
m = C.load(name="exllamav3_ext", sources=[os.path.join(here, "mini_bind.cpp"), os.path.join(src, "quant", "pack.cu")], extra_include_paths=[src], extra_cflags=cflags, extra_cuda_cflags=cuda, verbose=False)
print("built", m.__file__)
