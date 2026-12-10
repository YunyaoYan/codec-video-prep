/* Diagnostic-only libswscale destination canary; never linked into the wheel. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *tracked;
static size_t capacity;
static int width, height, allocation_align;

static void *resolve(const char *name, const char *library)
{
    void *fn = dlsym(RTLD_NEXT, name);
    if (!fn) {
        char path[4096];
        const char *dir = getenv("CVR_GUARD_LIB_DIR");
        if (dir && snprintf(path, sizeof(path), "%s/%s", dir, library) < sizeof(path)) {
            void *handle = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
            if (handle) fn = dlsym(handle, name);
        }
    }
    if (!fn) {
        fprintf(stderr, "BGR_GUARD missing_symbol=%s\n", name);
        _Exit(90);
    }
    return fn;
}

int av_image_alloc(uint8_t *data[4], int lines[4], int w, int h, int fmt, int align)
{
    typedef int (*alloc_fn)(uint8_t **, int *, int, int, int, int);
    static alloc_fn real_fn;
    if (!real_fn) real_fn = (alloc_fn)resolve("av_image_alloc", "libavutil.so.57");
    int result = real_fn(data, lines, w, h, fmt, align);
    if (result > 0 && fmt == 3) { /* AV_PIX_FMT_BGR24 */
        tracked = data[0];
        capacity = (size_t)result;
        width = w;
        height = h;
        allocation_align = align;
    }
    return result;
}

int sws_scale(void *ctx, const uint8_t *const src[], const int srcstride[],
              int y, int h, uint8_t *const dst[], const int dststride[])
{
    typedef int (*scale_fn)(void *, const uint8_t *const *, const int *, int, int,
                            uint8_t *const *, const int *);
    static scale_fn real_fn;
    if (!real_fn) real_fn = (scale_fn)resolve("sws_scale", "libswscale.so.6");
    if (!tracked || dst[0] != tracked)
        return real_fn(ctx, src, srcstride, y, h, dst, dststride);
    const size_t guard_size = 4096;
    uint8_t *guarded = NULL;
    if (posix_memalign((void **)&guarded, 64, capacity + guard_size) != 0) _Exit(91);
    memset(guarded, 0xA5, capacity + guard_size);
    uint8_t *replacement[4] = {guarded, dst[1], dst[2], dst[3]};
    int result = real_fn(ctx, src, srcstride, y, h, replacement, dststride);
    size_t changed = 0;
    for (size_t i = capacity; i < capacity + guard_size; ++i)
        if (guarded[i] != 0xA5) ++changed;
    fprintf(stderr, "BGR_GUARD w=%d h=%d align=%d stride=%d bytes=%zu beyond=%zu\n",
            width, height, allocation_align, dststride[0], capacity, changed);
    memcpy(tracked, guarded, capacity);
    free(guarded);
    return result;
}
