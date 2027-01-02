// SPDX-License-Identifier: MIT
#ifndef VEIN_QUERIES_H
#define VEIN_QUERIES_H
#include <math.h>
#include <stdint.h>
#include <stddef.h>

/* Caller-owned top-K output. Use query to index the matching mask or pose. */
typedef struct {
    float x0, y0, x1, y1, score;
    size_t label, query;
} vein_instance;

/* Single image, normalized cxcywh boxes. Scores are logits unless probabilities
   is 1. Ties retain query/class order. Returns SIZE_MAX on invalid input.
   Supply queries*classes scores, queries*4 coordinates and capacity output slots. */
static inline size_t vein_select_instances(
    const float *scores, const float *boxes, size_t queries, size_t classes,
    size_t width, size_t height, int probabilities, float threshold,
    vein_instance *out, size_t capacity)
{
    if (!width || !height || !classes || !(threshold >= 0 && threshold <= 1) ||
        (queries && (!scores || !boxes)) || (capacity && !out) ||
        queries > SIZE_MAX / sizeof(float) / classes ||
        queries > SIZE_MAX / sizeof(float) / 4 ||
        capacity > SIZE_MAX / sizeof(*out) || (probabilities != 0 && probabilities != 1))
        return SIZE_MAX;
    size_t count = 0;
    for (size_t q = 0; q < queries; ++q) {
        const float *b = boxes + 4*q;
        for (size_t i = 0; i < 4; ++i)
            if (!isfinite(b[i]) || (i >= 2 && b[i] < 0)) return SIZE_MAX;
        for (size_t c = 0; c < classes; ++c) {
            float s = scores[q*classes + c];
            if (!isfinite(s) || (probabilities && (s < 0 || s > 1))) return SIZE_MAX;
            if (!probabilities) {
                float e = expf(-fabsf(s));
                s = s < 0 ? e / (1 + e) : 1 / (1 + e);
            }
            if (s < threshold || !capacity || (count == capacity && s <= out[count-1].score))
                continue;
            if (count < capacity) ++count;
            size_t i = count - 1;
            while (i && out[i-1].score < s) {
                out[i] = out[i-1];
                --i;
            }
            vein_instance item = {
                fminf(1, fmaxf(0, b[0] - b[2]*.5f))*width,
                fminf(1, fmaxf(0, b[1] - b[3]*.5f))*height,
                fminf(1, fmaxf(0, b[0] + b[2]*.5f))*width,
                fminf(1, fmaxf(0, b[1] + b[3]*.5f))*height,
                s, c, q
            };
            out[i] = item;
        }
    }
    return count;
}
#endif
