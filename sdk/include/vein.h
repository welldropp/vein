/*
 * vein.h - C99 interface to libvein.
 * SPDX-License-Identifier: MIT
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
#define VEIN_VERSION_MAJOR 0
#define VEIN_VERSION_MINOR 0
#define VEIN_VERSION_PATCH 1
#define VEIN_VERSION "0.0.1"
#define VEIN_ABI_VERSION UINT32_C(0x00010000)

typedef enum vein_status {
    VEIN_TRAPPED = 0,         /* the call was abandoned; see blood_last_trap_msg() */
    VEIN_OK = 1,
    VEIN_E_ARGUMENT = -1,     /* a size or count does not fit the model or the limits */
    VEIN_E_HANDLE = -2,       /* unknown or freed handle, or one in use on another thread */
    VEIN_E_BUFFER = -3,       /* an output buffer is too small */
    VEIN_E_GRAPH = -4,        /* the file says too little about the network, or in words not understood */
    VEIN_E_SHAPE = -5,        /* a tensor's shape does not fit its layer */
    VEIN_E_TENSOR = -6,       /* the graph names a tensor that is not in the file */
    VEIN_E_WEIGHTS = -7,      /* not a valid safetensors file, or not F32, F16 or BF16 */
    VEIN_E_IMAGE = -8,        /* damaged image */
    VEIN_E_UNSUPPORTED = -9,  /* image format or feature not supported */
    VEIN_E_LIMIT = -10        /* over the pixel limit, or no free handle */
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

/* Device selection for native and edge clients. GPU requests are unsupported
 * in this build. Auto and edge run the model on the CPU. */
typedef enum vein_device {
    VEIN_DEVICE_AUTO = 0,
    VEIN_DEVICE_EDGE = 1,
    VEIN_DEVICE_GPU = 2
} vein_device;

int32_t vein_model_load_device(const uint8_t *file, size_t file_len, uint32_t device,
                               vein_model *model);

/* Which engine runs a model. Both give the same answers to about 1e-4. Core is the default. Heme is
 * faster for some networks on several threads; see docs/BENCHMARKS.md. A network Heme can't run, such
 * as one with a custom block, loads on core; ask vein_model_engine() which was used. */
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

/* The shape of output `index`: *count is the number of outputs, `dims` gets height, width and
 * channels. An index past the last one is VEIN_E_ARGUMENT, with *count still set. Since 1.0. */
int32_t vein_model_output_shape(vein_model model, uint32_t index, uint32_t *count, uint32_t *dims,
                                size_t dims_len);

/* Output `index` of the last vein_model_run, for all its images. Output 0 is what vein_model_run
 * returned. A model that ran on Heme has only that one, and it isn't kept: VEIN_E_ARGUMENT.
 * Since 1.0. */
int32_t vein_model_output(vein_model model, uint32_t index, float *output, size_t output_len);

/* What a model file says besides its network. */
typedef enum vein_note {
    VEIN_NOTE_PRE = 1,    /* how a picture becomes the input */
    VEIN_NOTE_POST = 2,   /* how the outputs become an answer */
    VEIN_NOTE_LABELS = 3  /* the names of the classes, one on each line */
} vein_note;

/* Copies one note as UTF-8 without a final zero. *size is its length, also when `text` is too
 * small (VEIN_E_BUFFER), so call with text_len 0 to ask. Since 1.0. */
int32_t vein_model_note(vein_model model, uint32_t note, uint8_t *text, size_t text_len,
                        uint64_t *size);

int32_t vein_model_free(vein_model model);

/* ---- A picture in, an answer out. Since 1.0. ---- */

/* One class or one object. The box is in pixels of your picture; a classifier's is the whole picture. */
typedef struct vein_item {
    float x0, y0, x1, y1;
    float score;        /* 0 to 1 */
    uint32_t class_id;
    uint64_t track;     /* in a followed video: the object's number, or 0 while it isn't sure */
} vein_item;

/* `pixels` are RGB (channels 3) or RGBA (4), 8 bits each, row by row without gaps, so pixels_len
 * is width * height * channels. Items come best first. Those under min_score are left out; a
 * negative min_score means the limit in the model file. Writes at most items_len of them, and
 * *count says how many. */
int32_t vein_model_predict(vein_model model, const uint8_t *pixels, size_t pixels_len,
                           uint32_t width, uint32_t height, uint32_t channels, float min_score,
                           vein_item *items, size_t items_len, uint32_t *count);

/* The same for an image file. In libvein only. */
int32_t vein_model_predict_file(vein_model model, const uint8_t *file, size_t file_len,
                                float min_score, vein_item *items, size_t items_len,
                                uint32_t *count);

/* A video keeps its buffers from frame to frame. With `follow` 1 it also gives each object a
 * number. Free it before or after its model; a frame for a freed model is VEIN_E_HANDLE. */
typedef uint64_t VeinVideoHandle;

int32_t vein_video_open(vein_model model, uint32_t follow, VeinVideoHandle *video);
int32_t vein_video_next(VeinVideoHandle video, const uint8_t *pixels, size_t pixels_len,
                        uint32_t width, uint32_t height, uint32_t channels, float min_score,
                        vein_item *items, size_t items_len, uint32_t *count);
int32_t vein_video_free(VeinVideoHandle video);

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

/* Random changes for training pictures. Add up those you want. */
typedef enum vein_vary {
    VEIN_VARY_FLIP = 1,
    VEIN_VARY_CROP = 2,
    VEIN_VARY_COLOUR = 4
} vein_vary;

/* Decodes one image file, varies it as `seed` decides, and prepares it with `steps`, which are
 * written like a VEIN_NOTE_PRE. `input` gets height * width * channels floats. `boxes` holds x0,
 * y0, x1, y1 for each object, in pixels of the file, and comes back in pixels of the input; one
 * that is cut off comes back as zeros. Any number of threads may call this at once. Since 1.0. */
int32_t vein_image_load(const uint8_t *file, size_t file_len, const char *steps, uint32_t height,
                        uint32_t width, uint32_t channels, uint32_t vary, uint64_t seed,
                        float *boxes, size_t boxes_len, float *input, size_t input_len);

/* ---- Training. In libvein only. Since 1.0. ---- */

typedef enum vein_rule { VEIN_ADAMW = 1, VEIN_SGD = 2 } vein_rule;

/* Every number is 0 or more. 0 turns average, clip and smoothing off. */
typedef struct vein_recipe {
    uint32_t rule;      /* vein_rule */
    float decay;        /* weight decay */
    float momentum;     /* for VEIN_SGD, under 1 */
    float average;      /* models and files hold a running average that keeps this share, under 1 */
    float clip;         /* longer gradients are shortened to this length */
    float smoothing;    /* the share of certainty taken out of the labels, under 1 */
} vein_recipe;

/* An object in picture `image` of the batch, in pixels of the input. */
typedef struct vein_object {
    float x0, y0, x1, y1;
    uint32_t class_id;
    uint32_t image;
} vein_object;

typedef enum vein_file_kind {
    VEIN_FILE_F32 = 1,    /* safetensors */
    VEIN_FILE_F16 = 2,    /* safetensors, half the size */
    VEIN_FILE_ONNX = 3,
    VEIN_FILE_GGUF = 4,
    VEIN_FILE_SEALED = 5, /* .vein: safetensors behind a checksum */
    VEIN_FILE_RUN = 6     /* a training run, to go on from; it also loads as a model */
} vein_file_kind;

/* A network in training. Like a model, it serves one thread at a time. */
typedef uint64_t vein_trainer;

/* Any model file can be trained. A VEIN_FILE_RUN goes on where it stopped, with its own rule and
 * average. */
int32_t vein_trainer_open(const uint8_t *file, size_t file_len, const vein_recipe *recipe,
                          vein_trainer *trainer);

/* `dims` as for vein_model_shape. *steps counts the steps taken, those before a resume included. */
int32_t vein_trainer_shape(vein_trainer trainer, uint32_t *dims, size_t dims_len, uint64_t *steps);

/* Freezes (on 0) or trains again (on 1) the tensors whose names start with `prefix`; "" is all.
 * *changed counts them. */
int32_t vein_trainer_set_trained(vein_trainer trainer, const char *prefix, uint32_t on,
                                 uint32_t *changed);

/* Replaces the last layer by a fresh one with `classes` outputs. */
int32_t vein_trainer_new_head(vein_trainer trainer, uint32_t classes, uint64_t seed);

/* Freezes the matching layers and trains small matrices beside them instead. Files and models hold
 * the sum. */
int32_t vein_trainer_add_lora(vein_trainer trainer, const char *prefix, uint32_t rank, float alpha,
                              uint64_t seed, uint32_t *changed);

int32_t vein_trainer_set_note(vein_trainer trainer, uint32_t note, const char *text);

/* One step on a batch of labels_len prepared pictures. *loss is the loss before the step; if it is
 * not finite, no weight has changed. */
int32_t vein_trainer_learn_classes(vein_trainer trainer, const float *input, size_t input_len,
                                   const uint32_t *labels, size_t labels_len, float rate,
                                   float *loss);

/* The same for a detector made by vein_file_reference. A picture may have no objects. */
int32_t vein_trainer_learn_objects(vein_trainer trainer, const float *input, size_t input_len,
                                   uint32_t batch, const vein_object *objects, size_t objects_len,
                                   float rate, float *loss);

/* Writes a vein_file_kind. Call with file_len 0 for the *size (VEIN_E_BUFFER), then again. */
int32_t vein_trainer_export(vein_trainer trainer, uint32_t kind, uint8_t *file, size_t file_len,
                            uint64_t *size);

/* The network as it is now, as a model of its own. */
int32_t vein_trainer_model(vein_trainer trainer, vein_model *model);
int32_t vein_trainer_free(vein_trainer trainer);

/* Any model file as another kind, except VEIN_FILE_RUN. Sizes as for vein_trainer_export, but the
 * work is done in both calls. */
int32_t vein_file_convert(const uint8_t *file, size_t file_len, uint32_t kind, uint8_t *out,
                          size_t out_len, uint64_t *size);

/* A network with fresh weights: resnet18, resnet50, mobilenet_v2, mobilenet_v3_small,
 * mobilenet_v3_large, vit_b_16, or the detectors fcos_resnet18 and fcos_resnet50. */
int32_t vein_file_reference(const char *name, uint32_t classes, uint32_t height, uint32_t width,
                            uint64_t seed, uint8_t *out, size_t out_len, uint64_t *size);

/* ---- From the Blood runtime inside libvein. ---- */

/* The last trap on the calling thread. Read these before making another call. */
int32_t blood_last_trap_code(void);
const char *blood_last_trap_msg(void);

#ifdef __cplusplus
}
#endif

#endif /* VEIN_H */
