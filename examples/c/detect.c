/* SPDX-License-Identifier: MIT
 *
 * One photo in, what is on it out:
 *
 *   cc -Isdk/include examples/c/detect.c build/libvein.so -Wl,-rpath,build -o build/detect
 *   build/detect model.safetensors photo.jpg
 *
 * Prints a line for each answer: score, class, left, top, right, bottom. */
#include <stdio.h>
#include <stdlib.h>

#include "vein.h"

static uint8_t *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t *data = NULL;
    long end = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (end > 0 && fseek(f, 0, SEEK_SET) == 0 && (data = malloc((size_t)end))) {
        *size = (size_t)end;
        if (fread(data, 1, *size, f) != *size) {
            free(data);
            data = NULL;
        }
    }
    fclose(f);
    return data;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL PHOTO\n", argv[0]);
        return 2;
    }
    size_t model_size = 0, photo_size = 0;
    uint8_t *file = read_file(argv[1], &model_size), *photo = read_file(argv[2], &photo_size);
    vein_model model = 0;
    vein_item items[100];
    uint32_t count = 0;
    int32_t status = VEIN_E_ARGUMENT;
    if (file && photo) status = vein_model_load(file, model_size, &model);
    if (status == VEIN_OK)
        status = vein_model_predict_file(model, photo, photo_size, -1.0f, items, 100, &count);
    for (uint32_t i = 0; i < count; i++)
        printf("%.9g %u %.9g %.9g %.9g %.9g\n", items[i].score, (unsigned)items[i].class_id,
               items[i].x0, items[i].y0, items[i].x1, items[i].y1);
    if (model) vein_model_free(model);
    free(file);
    free(photo);
    if (status == VEIN_OK) return 0;
    if (!file || !photo) fprintf(stderr, "can't read the files\n");
    else fprintf(stderr, "vein error %d\n", (int)status);
    return 1;
}
