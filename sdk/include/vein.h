/*
 * vein.h - C99 interface to libvein.
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *
 * Every function that returns int32_t returns a vein_status. Success is VEIN_OK, which is 1.
 * VEIN_TRAPPED is 0 because the Blood runtime returns zero from any exported function that traps
 * (a bounds check, an overflow, no memory). So test `status == VEIN_OK`, never `status == 0` or
 * `if (!status)`.
 *
 * Buffers are always (pointer, element count) and always belong to the caller. An output buffer
 * must not overlap any other argument. libvein keeps no pointer after a call returns.
 */
#ifndef VEIN_H
#define VEIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The version this header describes: major in the high 16 bits, minor in the low 16. A library
 * works with this header if the majors are equal and its minor is not lower. */
#define VEIN_ABI_VERSION UINT32_C(0x00000003)

typedef enum vein_status {
    VEIN_TRAPPED = 0,         /* the call was abandoned; see blood_last_trap_msg() */
    VEIN_OK = 1,
    VEIN_E_ARGUMENT = -1,     /* a size or count does not fit the model or the limits */
    VEIN_E_HANDLE = -2,       /* unknown or freed model, or one in use on another thread */
    VEIN_E_BUFFER = -3,       /* an output buffer is too small */
    VEIN_E_GRAPH = -4,        /* vein.input, vein.graph or vein.pre is missing or not understood */
    VEIN_E_SHAPE = -5,        /* a tensor's shape does not fit its layer */
    VEIN_E_TENSOR = -6,       /* the graph names a tensor that is not in the file */
    VEIN_E_WEIGHTS = -7,      /* not a valid safetensors file, or not F32, F16 or BF16 */
    VEIN_E_IMAGE = -8,        /* damaged image */
    VEIN_E_UNSUPPORTED = -9,  /* image format or feature not supported */
    VEIN_E_LIMIT = -10        /* over the pixel limit, or no free model handle */
} vein_status;

/* An opaque model handle. 0 is never a valid model. Any thread may use it, one at a time: a call
 * that finds the model busy returns VEIN_E_HANDLE at once. For parallel inference, load the file
 * once per thread. */
typedef uint64_t vein_model;

/* The library's own version. This one returns a version, not a status. */
uint32_t vein_abi_version(void);

/* Loads a safetensors file from memory. Tensors keep PyTorch names and layout; the metadata
 * entries vein.input ("H W C") and vein.graph describe the network. The bytes are copied, so
 * `file` may be freed afterwards. On failure *model is 0. */
int32_t vein_model_load(const uint8_t *file, size_t file_len, vein_model *model);

/* Which engine runs a model. Both give the same answers to about 1e-4. Core is the default and was
 * faster on every convolutional network measured; see docs/BENCHMARKS.md. A network Heme can't run,
 * such as one with a custom block, loads on core; ask vein_model_engine() which was used. */
typedef enum vein_engine {
    VEIN_ENGINE_AUTO = 0,
    VEIN_ENGINE_CORE = 1,
    VEIN_ENGINE_HEME = 2
} vein_engine;

/* Like vein_model_load, with a vein_engine. Since 0.2; in libvein only. */
int32_t vein_model_load_engine(const uint8_t *file, size_t file_len, uint32_t engine,
                               vein_model *model);

/* VEIN_ENGINE_CORE or VEIN_ENGINE_HEME, or a negative vein_status. Since 0.2; in libvein only. */
int32_t vein_model_engine(vein_model model);

/* Writes six values: input height, width, channels, then output height, width, channels. */
int32_t vein_model_shape(vein_model model, uint32_t *dims, size_t dims_len);

/* Runs `batch` images. `input` is float, NHWC, and input_len must be exactly batch * H * W * C.
 * Writes batch * (output height * width * channels) values; `output` may be larger. */
int32_t vein_model_run(vein_model model, const float *input, size_t input_len, uint32_t batch,
                       float *output, size_t output_len);

int32_t vein_model_free(vein_model model);

/* ---- Images. In libvein only; the WebAssembly module leaves these out. ---- */

/* Reads the size from the file header. A valid header does not prove the pixels are intact.
 * JPEG EXIF rotation is not applied. */
int32_t vein_image_size(const uint8_t *file, size_t file_len, uint32_t *width, uint32_t *height);

/* Decodes PNG, JPEG, GIF (first frame), WebP, BMP, QOI, PPM, TGA or TIFF to straight-alpha RGBA8,
 * resized to width x height with bilinear filtering. `rgba` needs width * height * 4 bytes. */
int32_t vein_image_decode_rgba(const uint8_t *file, size_t file_len, uint32_t width,
                               uint32_t height, uint8_t *rgba, size_t rgba_len);

/* Decodes one image file and prepares it as the model file's vein.pre entry says: resize, crop,
 * colour order, mean and std. Writes exactly input height * width * channels floats, one image of
 * vein_model_run's input. VEIN_E_GRAPH if the entry is missing or does not end at the input size.
 * Transparency is dropped. Since 0.3. */
int32_t vein_model_prepare(vein_model model, const uint8_t *file, size_t file_len, float *input,
                           size_t input_len);

/* ---- From the Blood runtime inside libvein. ---- */

/* The last trap on the calling thread. Read these before making another call. */
int32_t blood_last_trap_code(void);
const char *blood_last_trap_msg(void);

#ifdef __cplusplus
}
#endif

#endif /* VEIN_H */
