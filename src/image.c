/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The public image (P6): a caller buffer taken as an
 *               image without a copy when it is suitable (float 0..1,
 *               a stride of at least cols * bands), converted when it
 *               is not (u8 / 255, u16 / 65535 into a buffer the image
 *               owns). The validity mask is always referenced: the
 *               caller keeps it alive for as long as the image.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <matchcl.h>

#include "internal.h"

static void set_err(char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;

    if (err && errlen) {
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
}

/* One element of the caller's buffer, however it is stored. */
static double elem(const void *data, enum matchcl_dtype dtype, size_t i)
{
    switch (dtype) {
    case MATCHCL_U8:
        return ((const unsigned char *)data)[i];
    case MATCHCL_U16: {
        unsigned short v;

        memcpy(&v, (const char *)data + i * sizeof(v), sizeof(v));
        return v;
    }
    default:
        return ((const float *)data)[i];
    }
}

int matchcl_image_from_array(const void *data, enum matchcl_dtype dtype,
                             int bands, int rows, int cols, size_t stride,
                             const unsigned char *valid,
                             struct matchcl_image *img, char *err,
                             size_t errlen)
{
    size_t tight = (size_t)cols * (size_t)bands;
    size_t r;
    int c, b;

    if (!img) {
        set_err(err, errlen, "img must not be NULL");
        return MATCHCL_EINVAL;
    }
    if (!data) {
        set_err(err, errlen, "data must not be NULL");
        return MATCHCL_EINVAL;
    }
    if (bands != 1 && bands != 3) {
        set_err(err, errlen, "bands must be 1 or 3, not %d", bands);
        return MATCHCL_EINVAL;
    }
    if (rows < 1 || cols < 1) {
        set_err(err, errlen, "rows and cols must be positive, not %d x %d",
                rows, cols);
        return MATCHCL_EINVAL;
    }
    if (dtype != MATCHCL_F32 && dtype != MATCHCL_U8 && dtype != MATCHCL_U16) {
        set_err(err, errlen, "dtype is not f32, u8 or u16");
        return MATCHCL_EINVAL;
    }
    if (stride < tight) {
        set_err(err, errlen,
                "stride must be at least cols * bands (%zu) elements, not %zu",
                tight, stride);
        return MATCHCL_EINVAL;
    }

    img->rows = rows;
    img->cols = cols;
    img->bands = bands;
    img->stride = stride;
    img->valid = valid;
    img->owned = 0;
    if (dtype == MATCHCL_F32) {
        /* No copy: the caller's buffer, referenced. The library never
         * writes through data. */
        img->data = (float *)data;
        return MATCHCL_OK;
    }
    {
        double scale = dtype == MATCHCL_U8 ? 1.0 / 255.0 : 1.0 / 65535.0;
        float *buf = calloc(tight * (size_t)rows, sizeof(*buf));

        if (!buf) {
            set_err(err, errlen, "out of memory (%zu floats)",
                    tight * (size_t)rows);
            return MATCHCL_ENOMEM;
        }
        for (r = 0; r < (size_t)rows; r++)
            for (c = 0; c < cols; c++)
                for (b = 0; b < bands; b++)
                    buf[r * tight + (size_t)c * bands + b] =
                        (float)(elem(data, dtype,
                                     r * stride + (size_t)c * bands + b) *
                                scale);
        img->data = buf;
        img->owned = 1;
        img->stride = tight;
    }
    return MATCHCL_OK;
}

void matchcl_image_free(struct matchcl_image *img)
{
    if (!img)
        return;
    if (img->owned) {
        free(img->data);
        img->data = NULL;
        img->owned = 0;
    }
}