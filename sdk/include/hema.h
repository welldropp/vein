/*
 * hema.h - C99 interface to libhema.
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *
 * Every function that returns int32_t returns a hema_status. Success is HEMA_OK, which is 1.
 * HEMA_TRAPPED is 0 because the Blood runtime returns zero from any exported function that traps
 * (a bounds check, an overflow, no memory). So test `status == HEMA_OK`, never `status == 0` or
 * `if (!status)`.
 *
 * Buffers are always (pointer, element count) and always belong to the caller. An output buffer
 * must not overlap any other argument. libhema keeps no pointer after a call returns.
 */
#ifndef HEMA_H
#define HEMA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The version this header describes: major in the high 16 bits, minor in the low 16. A library
 * works with this header if the majors are equal and its minor is not lower. */
#define HEMA_ABI_VERSION UINT32_C(0x00000001)

typedef enum hema_status {
    HEMA_TRAPPED = 0,         /* the call was abandoned; see blood_last_trap_msg() */
    HEMA_OK = 1,
    HEMA_E_ARGUMENT = -1,     /* a size or count does not fit the model or the limits */
    HEMA_E_HANDLE = -2,       /* unknown or freed model, or one in use on another thread */
    HEMA_E_BUFFER = -3,       /* an output buffer is too small */
    HEMA_E_GRAPH = -4,        /* hema.input or hema.graph is missing or not understood */
    HEMA_E_SHAPE = -5,        /* a tensor's shape does not fit its layer */
    HEMA_E_TENSOR = -6,       /* the graph names a tensor that is not in the file */
    HEMA_E_WEIGHTS = -7,      /* not a valid safetensors file, or not F32, F16 or BF16 */
    HEMA_E_IMAGE = -8,        /* damaged image */
    HEMA_E_UNSUPPORTED = -9,  /* image format or feature not supported */
    HEMA_E_LIMIT = -10        /* over the pixel limit, or no free model handle */
} hema_status;

/* An opaque model handle. 0 is never a valid model. Any thread may use it, one at a time: a call
 * that finds the model busy returns HEMA_E_HANDLE at once. For parallel inference, load the file
 * once per thread. */
typedef uint64_t hema_model;

/* The library's own version. This one returns a version, not a status. */
uint32_t hema_abi_version(void);

/* Loads a safetensors file from memory. Tensors keep PyTorch names and layout; the metadata
 * entries hema.input ("H W C") and hema.graph describe the network. The bytes are copied, so
 * `file` may be freed afterwards. On failure *model is 0. */
int32_t hema_model_load(const uint8_t *file, size_t file_len, hema_model *model);

/* Writes six values: input height, width, channels, then output height, width, channels. */
int32_t hema_model_shape(hema_model model, uint32_t *dims, size_t dims_len);

/* Runs `batch` images. `input` is float, NHWC, and input_len must be exactly batch * H * W * C.
 * Writes batch * (output height * width * channels) values; `output` may be larger. */
int32_t hema_model_run(hema_model model, const float *input, size_t input_len, uint32_t batch,
                       float *output, size_t output_len);

int32_t hema_model_free(hema_model model);

/* ---- Images. In libhema only; the WebAssembly module leaves these out. ---- */

/* Reads the size from the file header. A valid header does not prove the pixels are intact.
 * JPEG EXIF rotation is not applied. */
int32_t hema_image_size(const uint8_t *file, size_t file_len, uint32_t *width, uint32_t *height);

/* Decodes PNG, JPEG, GIF (first frame), WebP, BMP, QOI, PPM, TGA or TIFF to straight-alpha RGBA8,
 * resized to width x height with bilinear filtering. `rgba` needs width * height * 4 bytes. */
int32_t hema_image_decode_rgba(const uint8_t *file, size_t file_len, uint32_t width,
                               uint32_t height, uint8_t *rgba, size_t rgba_len);

/* ---- From the Blood runtime inside libhema. ---- */

/* The last trap on the calling thread. Read these before making another call. */
int32_t blood_last_trap_code(void);
const char *blood_last_trap_msg(void);

#ifdef __cplusplus
}
#endif

#endif /* HEMA_H */
