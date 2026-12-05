#include "quantize_tiles_instances.cuh"
#include "../quantize_tiles_fast.cuh"

// Build identity emitted into the binary: strings exllamav3_ext*.so | grep exl3-fast-quant-port
extern "C" const char exl3_fast_quant_id[] = EXL3_FAST_QUANT_ID;

fp_quantize_tiles_kernel quantize_tiles_fast_kernel_k2_cb0() { return quantize_tiles_fast_kernel<2, 0>; }
fp_quantize_tiles_kernel quantize_tiles_fast_kernel_k2_cb1() { return quantize_tiles_fast_kernel<2, 1>; }
fp_quantize_tiles_kernel quantize_tiles_fast_kernel_k2_cb2() { return quantize_tiles_fast_kernel<2, 2>; }
fp_quantize_tiles_kernel quantize_tiles_fast_kernel_k3_cb0() { return quantize_tiles_fast_kernel<3, 0>; }
fp_quantize_tiles_kernel quantize_tiles_fast_kernel_k3_cb1() { return quantize_tiles_fast_kernel<3, 1>; }
fp_quantize_tiles_kernel quantize_tiles_fast_kernel_k3_cb2() { return quantize_tiles_fast_kernel<3, 2>; }
fp_quantize_tiles_kernel quantize_tiles_fast_kernel_k4_cb0() { return quantize_tiles_fast_kernel<4, 0>; }
fp_quantize_tiles_kernel quantize_tiles_fast_kernel_k4_cb1() { return quantize_tiles_fast_kernel<4, 1>; }
fp_quantize_tiles_kernel quantize_tiles_fast_kernel_k4_cb2() { return quantize_tiles_fast_kernel<4, 2>; }