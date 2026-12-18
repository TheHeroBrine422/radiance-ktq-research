// minimal stand-in for exllamav3's base extension (w299): only what the quantizer pipeline calls on the base module (pack_trellis, unpack_trellis,
// pack_signs; quantize_tiles* / pack_trellis_frac are swapped by exl3cb / exl3frac / exl3frac2, test_distribution is never called). Built as `exllamav3_ext`.
#include <torch/extension.h>
#include "quant/pack.cuh"
#include <stdexcept>
static void unavailable() { throw std::runtime_error("exllamav3_ext (w299 mini build): this function is not part of the minimal extension"); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("pack_trellis", &pack_trellis, "pack_trellis");
    m.def("unpack_trellis", &unpack_trellis, "unpack_trellis");
    m.def("pack_signs", &pack_signs, "pack_signs");
    for (const char* n : {"quantize_tiles", "quantize_tiles_scratch", "quantize_tiles_frac", "test_distribution", "pack_trellis_frac", "unpack_trellis_frac"})
        m.def(n, [](py::args, py::kwargs) { unavailable(); });
}
