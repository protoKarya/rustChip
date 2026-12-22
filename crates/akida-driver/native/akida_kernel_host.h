/* C ABI for KernelBackend: map a FlatBuffer model and return class vectors. */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int akida_k_ensure_device(char* err, size_t err_len);

int akida_k_load(const uint8_t* fb, size_t fb_len, uint32_t* in_elems,
                 uint32_t* out_elems, char* err, size_t err_len);

int akida_k_infer(const uint8_t* input, size_t input_len, float* output,
                  size_t output_len, size_t* written, char* err, size_t err_len);

uint32_t akida_k_inference_clk(void);

void akida_k_unload(void);

#ifdef __cplusplus
}
#endif
