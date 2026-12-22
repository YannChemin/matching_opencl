/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The public writers (P6): the matches as JSON, and as a
 *               NumPy archive (stored zip entries, one .npy per array,
 *               with the CRC32 zipfile checks on read). The GeoTIFF
 *               writer of the dense fields lives in the command: it
 *               needs GDAL, and the library writes JSON and NPZ only.
 *
 *               A writer is a leaf (no device, no deep code that can
 *               mc_fatal), so the failure of an allocation is a flag on
 *               the buffer, not a fatal error: the calls return
 *               MATCHCL_ENOMEM themselves.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <matchcl.h>

static void set_err(char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;

    if (err && errlen) {
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
}

/* ---- JSON ------------------------------------------------------------ */

static void json_array(FILE *f, const char *name, const float *v, int n,
                       int comma)
{
    int i;

    fprintf(f, "  \"%s\": [", name);
    for (i = 0; i < n; i++)
        fprintf(f, "%s%.9g", i ? ", " : "", v[i]);
    fprintf(f, "]%s\n", comma ? "," : "");
}

/* The positions, as doubles: %.17g so that the cells the matchers
 * interpolated survive the round trip. */
static void json_array_d(FILE *f, const char *name, const double *v, int n,
                         int comma)
{
    int i;

    fprintf(f, "  \"%s\": [", name);
    for (i = 0; i < n; i++)
        fprintf(f, "%s%.17g", i ? ", " : "", v[i]);
    fprintf(f, "]%s\n", comma ? "," : "");
}

int matchcl_write_json(const struct matchcl_matches *matches, const char *path,
                       char *err, size_t errlen)
{
    FILE *f;

    if (!matches || !path) {
        set_err(err, errlen, "matches and path must not be NULL");
        return MATCHCL_EINVAL;
    }
    f = fopen(path, "w");
    if (!f) {
        set_err(err, errlen, "cannot write <%s>: %s", path, strerror(errno));
        return MATCHCL_EIO;
    }
    fprintf(f, "{\n  \"n\": %d,\n", matches->n);
    json_array_d(f, "x1", matches->x1, matches->n, 1);
    json_array_d(f, "y1", matches->y1, matches->n, 1);
    json_array_d(f, "x2", matches->x2, matches->n, 1);
    json_array_d(f, "y2", matches->y2, matches->n, 1);
    json_array(f, "cost", matches->cost, matches->n,
               matches->sd || matches->cycle);
    if (matches->sd)
        json_array(f, "sd", matches->sd, matches->n, matches->cycle ? 1 : 0);
    if (matches->cycle)
        json_array(f, "cycle", matches->cycle, matches->n, 0);
    fprintf(f, "}\n");
    if (ferror(f) || fclose(f)) {
        set_err(err, errlen, "cannot write <%s>: %s", path, strerror(errno));
        return MATCHCL_EIO;
    }
    return MATCHCL_OK;
}

/* ---- NPZ (a zip of stored .npy entries) ------------------------------ */

/* The CRC32 zipfile checks on read (the reflected zlib polynomial).
 * The table is built per call: no global state, and the calls are rare
 * and small. */
static uint32_t crc32(const void *data, size_t n)
{
    uint32_t table[256], c = 0xFFFFFFFFu;
    const unsigned char *p = data;
    size_t i;
    int k;

    for (i = 0; i < 256; i++) {
        uint32_t v = (uint32_t)i;

        for (k = 0; k < 8; k++)
            v = v & 1 ? 0xEDB88320u ^ (v >> 1) : v >> 1;
        table[i] = v;
    }
    for (i = 0; i < n; i++)
        c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

/* A growable byte buffer; err is set once an allocation failed and the
 * caller checks it before using the buffer. */
struct zipbuf {
    uint8_t *p;
    size_t n, cap;
    int err;
};

static void zb_put(struct zipbuf *b, const void *data, size_t n)
{
    if (b->err)
        return;
    if (!n)
        return;
    if (b->n + n > b->cap) {
        b->cap = b->cap ? 2 * b->cap : 4096;
        while (b->cap < b->n + n)
            b->cap *= 2;
        b->p = realloc(b->p, b->cap);
        if (!b->p) {
            b->err = 1;
            return;
        }
    }
    memcpy(b->p + b->n, data, n);
    b->n += n;
}

static void zb_u16(struct zipbuf *b, uint16_t v)
{
    uint8_t t[2] = {(uint8_t)v, (uint8_t)(v >> 8)};

    zb_put(b, t, 2);
}

static void zb_u32(struct zipbuf *b, uint32_t v)
{
    uint8_t t[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16),
                    (uint8_t)(v >> 24)};

    zb_put(b, t, 4);
}

/* One stored .npy entry: the NumPy v1.0 header (the dict, then spaces
 * and a newline, so the data starts at a multiple of 64) over the
 * little-endian values, floats or doubles. */
static void npy_blob(struct zipbuf *out, const void *v, int n, int dbl)
{
    char header[512];
    int body, pad, hlen;
    struct zipbuf npy = {0};

    body = snprintf(header, sizeof(header),
                    "{'descr': '<f%d', 'fortran_order': False, "
                    "'shape': (%d, )}",
                    dbl ? 8 : 4, n);
    pad = (64 - ((10 + body + 1) % 64)) % 64;
    hlen = body + pad + 1;
    zb_put(&npy, "\x93NUMPY", 6);
    {
        uint8_t ver[2] = {1, 0}; /* .npy format version 1.0 */

        zb_put(&npy, ver, 2);
    }
    zb_u16(&npy, (uint16_t)hlen);
    zb_put(&npy, header, (size_t)body);
    memset(header, ' ', (size_t)pad);
    header[pad] = '\n';
    zb_put(&npy, header, (size_t)pad + 1);
    if (n)
        zb_put(&npy, v, (size_t)n * (dbl ? sizeof(double) : sizeof(float)));
    if (npy.err)
        out->err = 1;
    else
        zb_put(out, npy.p, npy.n);
    free(npy.p);
}

/* One archive entry of the matches: the positions as doubles, the
 * scores as floats. */
struct npy_entry {
    const char *name;
    const void *v;
    int dbl;
};

int matchcl_write_npz(const struct matchcl_matches *matches, const char *path,
                      char *err, size_t errlen)
{
    struct npy_entry entries[7];
    struct zipbuf zip = {0}, head = {0};
    uint32_t crc[7], size[7], off[7];
    int nent = 0, i;
    FILE *f;

    if (!matches || !path) {
        set_err(err, errlen, "matches and path must not be NULL");
        return MATCHCL_EINVAL;
    }
    entries[nent++] = (struct npy_entry){"x1.npy", matches->x1, 1};
    entries[nent++] = (struct npy_entry){"y1.npy", matches->y1, 1};
    entries[nent++] = (struct npy_entry){"x2.npy", matches->x2, 1};
    entries[nent++] = (struct npy_entry){"y2.npy", matches->y2, 1};
    entries[nent++] = (struct npy_entry){"cost.npy", matches->cost, 0};
    if (matches->sd)
        entries[nent++] = (struct npy_entry){"sd.npy", matches->sd, 0};
    if (matches->cycle)
        entries[nent++] = (struct npy_entry){"cycle.npy", matches->cycle, 0};

    /* The local headers and the data ... */
    for (i = 0; i < nent && !zip.err; i++) {
        int namelen = (int)strlen(entries[i].name);
        size_t mark;

        off[i] = (uint32_t)zip.n;
        zb_u32(&zip, 0x04034b50u); /* local file header */
        zb_u16(&zip, 20);          /* version needed */
        zb_u16(&zip, 0);           /* flags */
        zb_u16(&zip, 0);           /* stored */
        zb_u16(&zip, 0);           /* time */
        zb_u16(&zip, 0x0021);      /* date: 1980-01-01 */
        zb_u32(&zip, 0);           /* crc32, patched below */
        zb_u32(&zip, 0);           /* compressed size, patched below */
        zb_u32(&zip, 0);           /* uncompressed size, patched below */
        zb_u16(&zip, (uint16_t)namelen);
        zb_u16(&zip, 0); /* extra field */
        zb_put(&zip, entries[i].name, (size_t)namelen);
        mark = zip.n;
        npy_blob(&zip, entries[i].v, matches->n, entries[i].dbl);
        if (!zip.err) {
            size[i] = (uint32_t)(zip.n - mark);
            crc[i] = crc32(zip.p + mark, size[i]);
            /* Patch the local header's crc and sizes. */
            memcpy(zip.p + off[i] + 14, &crc[i], 4);
            memcpy(zip.p + off[i] + 18, &size[i], 4);
            memcpy(zip.p + off[i] + 22, &size[i], 4);
        }
    }
    /* ... then the central directory and the end record. */
    if (!zip.err) {
        uint32_t cd = (uint32_t)zip.n;

        for (i = 0; i < nent; i++) {
            int namelen = (int)strlen(entries[i].name);

            zb_u32(&head, 0x02014b50u); /* central directory header */
            zb_u16(&head, 20);          /* version made by */
            zb_u16(&head, 20);          /* version needed */
            zb_u16(&head, 0);           /* flags */
            zb_u16(&head, 0);           /* stored */
            zb_u16(&head, 0);           /* time */
            zb_u16(&head, 0x0021);      /* date: 1980-01-01 */
            zb_u32(&head, crc[i]);
            zb_u32(&head, size[i]);
            zb_u32(&head, size[i]);
            zb_u16(&head, (uint16_t)namelen);
            zb_u16(&head, 0); /* extra field */
            zb_u16(&head, 0); /* comment */
            zb_u16(&head, 0); /* disk number start */
            zb_u16(&head, 0); /* internal attributes */
            zb_u32(&head, 0); /* external attributes */
            zb_u32(&head, off[i]);
            zb_put(&head, entries[i].name, (size_t)namelen);
        }
        zb_put(&zip, head.p, head.n);
        zb_u32(&zip, 0x06054b50u); /* end of central directory */
        zb_u16(&zip, 0);           /* this disk */
        zb_u16(&zip, 0);           /* disk with the start */
        zb_u16(&zip, (uint16_t)nent);
        zb_u16(&zip, (uint16_t)nent);
        zb_u32(&zip, (uint32_t)head.n);
        zb_u32(&zip, cd);
        zb_u16(&zip, 0); /* comment */
    }
    if (zip.err || head.err) {
        set_err(err, errlen, "out of memory building <%s>", path);
        free(zip.p);
        free(head.p);
        return MATCHCL_ENOMEM;
    }

    f = fopen(path, "wb");
    if (!f) {
        set_err(err, errlen, "cannot write <%s>: %s", path, strerror(errno));
        free(zip.p);
        return MATCHCL_EIO;
    }
    if (fwrite(zip.p, 1, zip.n, f) != zip.n) {
        set_err(err, errlen, "cannot write <%s>: %s", path, strerror(errno));
        fclose(f);
        free(zip.p);
        return MATCHCL_EIO;
    }
    fclose(f);
    free(zip.p);
    return MATCHCL_OK;
}