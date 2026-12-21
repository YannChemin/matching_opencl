/****************************************************************************
 *
 * MODULE:       matchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The command-line front end of libmatchcl: match two
 *               images (the matches as JSON, NPZ or CSV), dense-match
 *               them (the shift, certainty and standard deviation as
 *               GeoTIFFs in A's georeferencing), estimate the transform
 *               between them, report the versions, devices and weights,
 *               fetch the weights, and run the shipped self tests. The
 *               command only parses arguments and calls the library;
 *               the raster reading and the GeoTIFF writing live here
 *               because they need GDAL, and the library writes JSON and
 *               NPZ only. Progress goes to MetaMonitor
 *               (https://github.com/YannChemin/MetaMonitor) through the
 *               library's default sink; --no-metamonitor turns it off.
 *
 *               The data of a command goes to stdout or to -o (matches
 *               as CSV by default, JSON with --json, NPZ or CSV by the
 *               -o extension); the summaries of match and dense go to
 *               stderr, those of estimate, info and selftest to stdout
 *               (JSON with --json).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <getopt.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gdal.h>
#include <ogr_srs_api.h>

#include <matchcl.h>

/* ---- the options the command collects --------------------------------- */

struct globals {
    const char *matcher; /* the matcher name, NULL: the default */
    const char *device, *platform, *profile, *precision;
    int quiet, verbose_set, json, no_metamonitor, version_flag;
    /* The run options. */
    int tile, overlap, window, dedup_radius, num, seed_set;
    double certainty, max_cycle;
    unsigned long long seed;
    /* The estimate options. */
    const char *model, *method;
    double threshold, confidence;
    int threshold_set;
    /* The outputs and the folders. */
    const char *output;
    const char *selftest_dir;
    int offline;
};

static void usage(FILE *f)
{
    fputs("Usage: matchcl [options] match A B\n"
          "       matchcl [options] dense A B\n"
          "       matchcl [options] estimate A B\n"
          "       matchcl [options] info\n"
          "       matchcl [options] fetch [matcher]\n"
          "       matchcl [options] selftest\n"
          "\n"
          "Match two images with the learned matchers (RoMa, RoMa v2's\n"
          "refiners, Efficient LoFTR, MatchAnything, DISK + AdaLAM) on an\n"
          "OpenCL device. A is the image to co-register, B the reference;\n"
          "the matches map A onto B, in cells of both images.\n"
          "\n"
          "Commands:\n"
          "  match A B        the matches, as JSON, NPZ or CSV (-o, by the\n"
          "                   extension; CSV on stdout without -o, JSON\n"
          "                   with --json)\n"
          "  dense A B        the dense shift field, as GeoTIFFs in A's\n"
          "                   georeferencing: <base>_dx.tif, _dy.tif,\n"
          "                   _certainty.tif and _sd.tif where the matcher\n"
          "                   gives one (default base: A's name)\n"
          "  estimate A B     match, then fit a transform (the model, the\n"
          "                   inliers, the RMSE, the plausibility, and the\n"
          "                   mapping when both images are georeferenced)\n"
          "  info             versions, ABI, devices, weights per matcher\n"
          "  fetch [matcher]  download the missing weights (all matchers\n"
          "                   without a name; the opt-in ones are never\n"
          "                   downloaded)\n"
          "  selftest         the golden tests in the shipped data folder\n"
          "\n"
          "Model and device:\n"
          "  -m, --matcher NAME   roma_v2ref (default), roma, eloftr,\n"
          "                       matchanything, matchanything_roma, disk\n"
          "  -d, --device SPEC    auto (default), gpu or cpu; also\n"
          "                       $MATCHCL_DEVICE\n"
          "      --platform NAME  platform name substring (rusticl, PoCL)\n"
          "  -p, --profile P      auto|cpu|igpu|dgpu|egpu (default auto)\n"
          "      --precision P    fp32 (default) or fp16 weight storage\n"
          "      --no-metamonitor do not write the MetaMonitor slot\n"
          "\n"
          "Run options (match, dense, estimate):\n"
          "      --tile N         tile side in cells (default 1024)\n"
          "      --overlap N      tile overlap in cells (default 0)\n"
          "      --certainty X    keep matches of at least this certainty\n"
          "      --num N          sample N matches by certainty (all)\n"
          "      --seed N         the sample's seed\n"
          "      --max-cycle X    drop matches over X cells of cycle error\n"
          "                       (Roma family only)\n"
          "      --window N       keep matches within N cells of the\n"
          "                       whole-image shift (0: the whole of B)\n"
          "      --dedup-radius N merge radius across tiles (default\n"
          "                       max(2, overlap/8), off without overlap)\n"
          "\n"
          "Estimate options (estimate):\n"
          "      --model M        similarity|affine (default)|homography|\n"
          "                       poly2|poly3\n"
          "      --method M       ransac|magsac|gcransac|superansac\n"
          "                       (default)\n"
          "      --threshold X    the inlier residual, in map units when\n"
          "                       both images are georeferenced (default\n"
          "                       3 cells)\n"
          "      --confidence X   the estimator's confidence (0.99)\n"
          "\n"
          "Output and folders:\n"
          "  -o, --output PATH    the matches to PATH (.json, .npz, .csv);\n"
          "                       for dense, the raster base name\n"
          "      --json           machine-readable output on stdout\n"
          "  -q, --quiet          no messages\n"
          "  -v, --verbose        detail and debugging messages\n"
          "      --offline        fetch: never download\n"
          "      --dir DIR        selftest: the data folder (default\n"
          "                       $MATCHCL_SELFTEST, else\n"
          "                       /usr/share/matchcl/selftest)\n"
          "  -h, --help           this text\n"
          "      --version        the versions\n",
          f);
}

/* ---- small helpers ------------------------------------------------------ */

static void warnf(const struct globals *g, const char *fmt, ...)
{
    va_list ap;

    if (g->quiet)
        return;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

/* JSON string escaping, for the --json output. */
static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        switch (*s) {
        case '"':
        case '\\':
            fputc('\\', f);
            fputc(*s, f);
            break;
        case '\n':
            fputs("\\n", f);
            break;
        case '\r':
            fputs("\\r", f);
            break;
        case '\t':
            fputs("\\t", f);
            break;
        default:
            if ((unsigned char)*s < 0x20)
                fprintf(f, "\\u%04x", (unsigned char)*s);
            else
                fputc(*s, f);
        }
    }
    fputc('"', f);
}

static int dir_exists(const char *path)
{
    struct stat st;

    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static int file_exists(const char *path)
{
    struct stat st;

    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

/* The path without its last extension (beyond the last slash), in a
 * malloc'd string. */
static char *base_of(const char *path)
{
    const char *dot = strrchr(path, '.');
    const char *slash = strrchr(path, '/');
    size_t n;

    if (dot && (!slash || dot > slash))
        n = (size_t)(dot - path);
    else
        n = strlen(path);
    return strndup(path, n);
}

/* ---- the georeferencing, read and written -------------------------------- */

struct img_geo {
    int has_gt;   /* an axis-aligned geotransform was read */
    double gt[6]; /* GDAL's: easting and northing in map units */
    char *wkt;    /* the projection, owned, NULL when none */
    int epsg;     /* the EPSG code, 0 when none */
};

static void geo_free(struct img_geo *g)
{
    free(g->wkt);
    g->wkt = NULL;
}

static int same_crs(const struct img_geo *a, const struct img_geo *b)
{
    if (!a->has_gt || !b->has_gt)
        return 0;
    if (a->epsg && b->epsg)
        return a->epsg == b->epsg;
    return a->wkt && b->wkt && strcmp(a->wkt, b->wkt) == 0;
}

/* Value at percentile pct (0..100) of a histogram over [lo, hi]; the
 * addon's image.c does the same. */
#define MC_NBINS 65536

static double hist_percentile(const long *hist, long total, double lo,
                              double hi, double pct)
{
    double target = pct / 100.0 * (total - 1), width = (hi - lo) / MC_NBINS;
    long cum = 0;
    int b;

    for (b = 0; b < MC_NBINS; b++) {
        if (cum + hist[b] > target) {
            double frac = hist[b] ? (target - cum) / hist[b] : 0.0;

            return lo + (b + frac) * width;
        }
        cum += hist[b];
    }
    return hi;
}

/* One GDAL raster as a matchcl_image, normalised the way
 * i.coregistration.opencl normalises its input (image.c): the bands are
 * read as double; if every band is within 0..255 they are taken as they
 * are, else each band is stretched between its 2nd and 98th percentiles
 * and everything is quantised to u8 (the library divides by 255). Three
 * bands when the raster has them (by colour interpretation, else the
 * first three), one grey band otherwise; the validity from GDAL's mask
 * bands (the nodata values, the alpha, the mask subdatasets), ANDed
 * over the bands, and from the finite values. The buffers are the
 * command's: they stay alive for the run, and the image references
 * them. */
static int read_image(const char *path, struct matchcl_image *img,
                      struct img_geo *geo, unsigned char **buf,
                      unsigned char **valid, char **err)
{
    GDALDatasetH ds;
    GDALRasterBandH rb[3] = {NULL, NULL, NULL};
    unsigned char *out = NULL, *vmask = NULL, *mrow = NULL;
    double *rows[3] = {NULL, NULL, NULL};
    double min[3], max[3], vlo[3], vhi[3];
    long *hist = NULL;
    int nb, w, h, nband = 1, bands[3] = {1, 2, 3}, i, x, b, y, rc = MATCHCL_OK;
    long total = 0;

    *buf = NULL;
    *valid = NULL;
    memset(img, 0, sizeof(*img));
    memset(geo, 0, sizeof(*geo));

    ds = GDALOpenEx(path, GDAL_OF_RASTER | GDAL_OF_READONLY, NULL, NULL, NULL);
    if (!ds) {
        const char *why = CPLGetLastErrorMsg();

        if (!*why)
            why = "no such file, or a format GDAL does not know";
        asprintf(err, "%s: cannot open as a raster (%s)", path, why);
        return MATCHCL_EIO;
    }
    nb = GDALGetRasterCount(ds);
    w = GDALGetRasterXSize(ds);
    h = GDALGetRasterYSize(ds);
    if (nb < 1 || w < 1 || h < 1) {
        asprintf(err, "%s: no raster data (%d x %d, %d bands)", path, w, h, nb);
        GDALClose(ds);
        return MATCHCL_EFORMAT;
    }
    if (nb >= 3) {
        int r = 0, g = 0, bl = 0;

        nband = 3;
        for (i = 1; i <= nb; i++) {
            const GDALColorInterp ci =
                GDALGetRasterColorInterpretation(GDALGetRasterBand(ds, i));

            if (ci == GCI_RedBand && !r)
                r = i;
            else if (ci == GCI_GreenBand && !g)
                g = i;
            else if (ci == GCI_BlueBand && !bl)
                bl = i;
        }
        bands[0] = r ? r : 1;
        bands[1] = g ? g : 2;
        bands[2] = bl ? bl : 3;
    }
    for (i = 0; i < nband; i++) {
        GDALDataType dt =
            GDALGetRasterDataType(GDALGetRasterBand(ds, bands[i]));

        if (dt != GDT_Byte && dt != GDT_UInt16 && dt != GDT_Int16 &&
            dt != GDT_UInt32 && dt != GDT_Int32 && dt != GDT_Float32 &&
            dt != GDT_Float64) {
            asprintf(err,
                     "%s: band %d type %d is not read (Byte, Int16, UInt16, "
                     "Int32, UInt32 and the floats are)",
                     path, bands[i], (int)dt);
            GDALClose(ds);
            return MATCHCL_EFORMAT;
        }
        rb[i] = GDALGetRasterBand(ds, bands[i]);
    }

    /* The validity, row by row: every band's mask ANDed (a cell is
     * invalid when any band is no-data), as the addon's nulls. */
    vmask = calloc((size_t)w * (size_t)h, 1);
    mrow = malloc((size_t)w);
    if (!vmask || !mrow) {
        asprintf(err, "%s: out of memory (mask)", path);
        rc = MATCHCL_ENOMEM;
        goto done;
    }
    memset(vmask, 1, (size_t)w * (size_t)h);
    for (i = 0; i < nband; i++) {
        rows[i] = malloc((size_t)w * sizeof(*rows[i]));
        if (!rows[i]) {
            asprintf(err, "%s: out of memory", path);
            rc = MATCHCL_ENOMEM;
            goto done;
        }
        min[i] = INFINITY;
        max[i] = -INFINITY;
    }

    /* Pass 1: the valid cells, their count, and each band's range. */
    for (y = 0; y < h && rc == MATCHCL_OK; y++) {
        int ok = 1;

        for (i = 0; i < nband; i++)
            ok &= GDALRasterIO(rb[i], GF_Read, 0, y, w, 1, rows[i], w, 1,
                               GDT_Float64, 0, 0) == CE_None;
        if (!ok) {
            asprintf(err, "%s: cannot read row %d: %s", path, y,
                     CPLGetLastErrorMsg());
            rc = MATCHCL_EIO;
            goto done;
        }
        for (i = 0; i < nband; i++) {
            GDALRasterBandH mb;

            if (GDALGetMaskFlags(rb[i]) == GMF_ALL_VALID)
                continue;
            mb = GDALGetMaskBand(rb[i]);
            if (GDALRasterIO(mb, GF_Read, 0, y, w, 1, mrow, w, 1, GDT_Byte, 0,
                             0) != CE_None) {
                asprintf(err, "%s: mask read error: %s", path,
                         CPLGetLastErrorMsg());
                rc = MATCHCL_EIO;
                goto done;
            }
            for (x = 0; x < w; x++)
                if (!mrow[x])
                    vmask[(size_t)y * w + x] = 0;
        }
        for (x = 0; x < w; x++) {
            size_t p = (size_t)y * w + x;

            for (b = 0; b < nband; b++)
                if (!isfinite(rows[b][x])) {
                    vmask[p] = 0;
                    break;
                }
            if (!vmask[p])
                continue;
            total++;
            for (b = 0; b < nband; b++) {
                double v = rows[b][x];

                if (v < min[b])
                    min[b] = v;
                if (v > max[b])
                    max[b] = v;
            }
        }
    }
    if (rc != MATCHCL_OK)
        goto done;
    if (total == 0) {
        asprintf(err, "%s: no cell has a valid value in every band", path);
        rc = MATCHCL_EFORMAT;
        goto done;
    }

    /* The stretch, as the addon: 0..255 taken as they are, else each
     * band stretched between its 2nd and 98th percentiles. */
    for (b = 0; b < nband; b++) {
        vlo[b] = 0;
        vhi[b] = 255;
        if (min[b] < 0 || max[b] > 255)
            break;
    }
    if (b < nband) {
        hist = calloc((size_t)nband * MC_NBINS, sizeof(*hist));
        if (!hist) {
            asprintf(err, "%s: out of memory (histogram)", path);
            rc = MATCHCL_ENOMEM;
            goto done;
        }
        for (y = 0; y < h; y++) {
            for (i = 0; i < nband; i++)
                if (GDALRasterIO(rb[i], GF_Read, 0, y, w, 1, rows[i], w, 1,
                                 GDT_Float64, 0, 0) != CE_None) {
                    asprintf(err, "%s: cannot read row %d: %s", path, y,
                             CPLGetLastErrorMsg());
                    rc = MATCHCL_EIO;
                    goto done;
                }
            for (x = 0; x < w; x++) {
                size_t p = (size_t)y * w + x;

                if (!vmask[p])
                    continue;
                for (b = 0; b < nband; b++) {
                    double r = max[b] > min[b]
                                   ? (rows[b][x] - min[b]) / (max[b] - min[b])
                                   : 0.0;
                    long k = (long)(r * MC_NBINS);

                    if (k < 0)
                        k = 0;
                    if (k >= MC_NBINS)
                        k = MC_NBINS - 1;
                    hist[(size_t)b * MC_NBINS + (size_t)k]++;
                }
            }
        }
        for (b = 0; b < nband; b++) {
            vlo[b] = hist_percentile(hist + (size_t)b * MC_NBINS, total, min[b],
                                     max[b], 2);
            vhi[b] = hist_percentile(hist + (size_t)b * MC_NBINS, total, min[b],
                                     max[b], 98);
            if (!(vhi[b] > vlo[b])) {
                vlo[b] = min[b];
                vhi[b] = max[b];
            }
            if (!(vhi[b] > vlo[b]))
                CPLDebug("matchcl", "%s: band %d is constant", path, bands[b]);
        }
        free(hist);
        hist = NULL;
    }

    /* Pass 2: the 8-bit conversion; the invalid cells stay zero, as the
     * addon's tiles do. The library divides by 255. */
    out = calloc((size_t)w * (size_t)h * (size_t)nband, 1);
    if (!out) {
        asprintf(err, "%s: %d x %d does not fit in memory", path, w, h);
        rc = MATCHCL_ENOMEM;
        goto done;
    }
    for (y = 0; y < h; y++) {
        for (i = 0; i < nband; i++)
            if (GDALRasterIO(rb[i], GF_Read, 0, y, w, 1, rows[i], w, 1,
                             GDT_Float64, 0, 0) != CE_None) {
                asprintf(err, "%s: cannot read row %d: %s", path, y,
                         CPLGetLastErrorMsg());
                rc = MATCHCL_EIO;
                goto done;
            }
        for (x = 0; x < w; x++) {
            size_t p = (size_t)y * w + x;

            if (!vmask[p])
                continue;
            for (b = 0; b < nband; b++) {
                double v = vhi[b] > vlo[b] ? (rows[b][x] - vlo[b]) /
                                                 (vhi[b] - vlo[b]) * 255.0
                                           : 0.0;

                out[p * nband + b] = v <= 0.0     ? 0
                                     : v >= 255.0 ? 255
                                                  : (unsigned char)(v + 0.5);
            }
        }
    }
    *buf = out;
    *valid = vmask;
    out = NULL;
    vmask = NULL;

    /* The georeferencing. */
    {
        double gt[6];
        int identity = 1;

        if (GDALGetGeoTransform(ds, gt) == CE_None) {
            for (i = 0; i < 6; i++)
                if (gt[i] != (double[]){1, 0, 0, 0, 0, 1}[i])
                    identity = 0;
            if (!identity && gt[2] == 0 && gt[4] == 0) {
                geo->has_gt = 1;
                memcpy(geo->gt, gt, sizeof(gt));
            }
            else if (!identity)
                CPLDebug("matchcl",
                         "%s: a rotated or skewed geotransform; not used",
                         path);
        }
        {
            OGRSpatialReferenceH srs = GDALGetSpatialRef(ds);

            if (srs) {
                const char *code;

                OSRExportToWkt(srs, &geo->wkt);
                code = OSRGetAuthorityCode(srs, NULL);
                if (code && OSRGetAuthorityName(srs, NULL) &&
                    strcmp(OSRGetAuthorityName(srs, NULL), "EPSG") == 0)
                    geo->epsg = atoi(code);
            }
        }
    }

    {
        char e[256];

        e[0] = 0;
        rc = matchcl_image_from_array(*buf, MATCHCL_U8, nband, h, w,
                                      (size_t)w * nband, *valid, img, e,
                                      sizeof(e));
        if (rc != MATCHCL_OK)
            asprintf(err, "%s: %s", path, e);
    }
done:
    for (i = 0; i < nband; i++)
        free(rows[i]);
    free(mrow);
    free(hist);
    free(out);
    free(vmask);
    GDALClose(ds);
    if (rc != MATCHCL_OK && *buf) {
        free(*buf);
        *buf = NULL;
    }
    if (rc != MATCHCL_OK && *valid) {
        free(*valid);
        *valid = NULL;
    }
    if (rc != MATCHCL_OK)
        geo_free(geo);
    return rc;
}

/* A dense field plane as a Float32 GeoTIFF in A's georeferencing: kind
 * 0 dx (cells to map units along x), 1 dy (the sign flips, map units
 * along y), 2 certainty, 3 sd (cells to map units, the addon's
 * sqrt(ew_res * ns_res)). NAN stays NAN. */
static int write_field_tiff(const char *path, const struct matchcl_field *f,
                            const struct img_geo *geo, int kind, char *err,
                            size_t errlen)
{
    GDALDriverH drv = GDALGetDriverByName("GTiff");
    GDALDatasetH ds;
    const char *co[] = {"COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_NEEDED",
                        NULL};
    float *data;
    size_t n = (size_t)f->rows * f->cols;
    double xs = 1.0, ys = 1.0;
    const char *desc;
    int i;

    if (!drv) {
        snprintf(err, errlen, "the GTiff driver is not available");
        return MATCHCL_EIO;
    }
    data = malloc(n * sizeof(*data));
    if (!data) {
        snprintf(err, errlen, "%s: out of memory", path);
        return MATCHCL_ENOMEM;
    }
    switch (kind) {
    case 0:
        xs = geo->has_gt ? geo->gt[1] : 1.0;
        desc = "shift dx (map units)";
        break;
    case 1:
        /* The library's dy grows down-image; the map's y grows up: the
         * product with the (negative) gt[5] flips and scales at once. */
        ys = geo->has_gt ? geo->gt[5] : -1.0;
        desc = "shift dy (map units, +north)";
        break;
    case 2:
        desc = "certainty (0..1)";
        break;
    default:
        if (geo->has_gt)
            xs = sqrt(fabs(geo->gt[1] * geo->gt[5]));
        desc = "predicted standard deviation (map units)";
        break;
    }
    for (i = 0; i < (int)n; i++) {
        float v;

        switch (kind) {
        case 0:
            v = f->dx[i] * xs;
            break;
        case 1:
            v = f->dy[i] * ys;
            break;
        case 2:
            v = f->cert[i];
            break;
        default:
            v = f->sd ? f->sd[i] * xs : NAN;
            break;
        }
        data[i] = v;
    }
    ds = GDALCreate(drv, path, f->cols, f->rows, 1, GDT_Float32, (char **)co);
    if (!ds) {
        snprintf(err, errlen, "%s: cannot create (%s)", path,
                 CPLGetLastErrorMsg());
        free(data);
        return MATCHCL_EIO;
    }
    if (geo->has_gt) {
        double gt[6];

        memcpy(gt, geo->gt, sizeof(gt));
        GDALSetGeoTransform(ds, gt);
    }
    if (geo->wkt)
        GDALSetProjection(ds, geo->wkt);
    GDALSetDescription(GDALGetRasterBand(ds, 1), desc);
    if (GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, 0, 0, f->cols, f->rows,
                     data, f->cols, f->rows, GDT_Float32, 0, 0) != CE_None) {
        snprintf(err, errlen, "%s: write error: %s", path,
                 CPLGetLastErrorMsg());
        GDALClose(ds);
        free(data);
        return MATCHCL_EIO;
    }
    GDALClose(ds);
    free(data);
    return MATCHCL_OK;
}

/* ---- the matches as CSV (the command's own format) ----------------------- */

static int write_csv(const struct matchcl_matches *m, FILE *f)
{
    int i;

    fprintf(f, "x1,y1,x2,y2,cost%s%s\n", m->sd ? ",sd" : "",
            m->cycle ? ",cycle" : "");
    for (i = 0; i < m->n; i++) {
        if (m->sd && m->cycle)
            fprintf(f, "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n", m->x1[i],
                    m->y1[i], m->x2[i], m->y2[i], m->cost[i], m->sd[i],
                    m->cycle[i]);
        else if (m->sd)
            fprintf(f, "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n", m->x1[i], m->y1[i],
                    m->x2[i], m->y2[i], m->cost[i], m->sd[i]);
        else if (m->cycle)
            fprintf(f, "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n", m->x1[i], m->y1[i],
                    m->x2[i], m->y2[i], m->cost[i], m->cycle[i]);
        else
            fprintf(f, "%.9g,%.9g,%.9g,%.9g,%.9g\n", m->x1[i], m->y1[i],
                    m->x2[i], m->y2[i], m->cost[i]);
    }
    return ferror(f) ? MATCHCL_EIO : MATCHCL_OK;
}

/* The matches as JSON on stdout: the library writes JSON to a file, so
 * through a temporary file in the temporary folder. */
static int write_json_stdout(const struct matchcl_matches *m)
{
    const char *tmp = getenv("TMPDIR");
    char path[PATH_MAX];
    char err[256];
    FILE *f;
    int rc;

    snprintf(path, sizeof(path), "%s/matchcl-matches-XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    if (!mkstemp(path)) {
        fprintf(stderr, "matchcl: cannot make a temporary file: %s\n",
                strerror(errno));
        return MATCHCL_EIO;
    }
    rc = matchcl_write_json(m, path, err, sizeof(err));
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", err);
        unlink(path);
        return rc;
    }
    f = fopen(path, "r");
    if (!f) {
        unlink(path);
        return MATCHCL_EIO;
    }
    {
        char buf[8192];
        size_t got;

        while ((got = fread(buf, 1, sizeof(buf), f)) > 0)
            fwrite(buf, 1, got, stdout);
    }
    fclose(f);
    unlink(path);
    return ferror(stdout) ? MATCHCL_EIO : MATCHCL_OK;
}

/* ---- the context, the matcher, the options --------------------------------
 */

static struct matchcl_ctx *build_ctx(const struct globals *g, char *err,
                                     size_t errlen)
{
    struct matchcl_ctx_options co;
    int profile = MATCHCL_PROFILE_AUTO, precision = MATCHCL_FP32;

    if (g->profile) {
        profile = matchcl_profile_parse(g->profile);
        if (profile < 0) {
            snprintf(err, errlen,
                     "unknown profile <%s> (auto, cpu, igpu, dgpu, egpu)",
                     g->profile);
            return NULL;
        }
    }
    if (g->precision) {
        precision = matchcl_precision_parse(g->precision);
        if (precision < 0) {
            snprintf(err, errlen, "unknown precision <%s> (fp32, fp16)",
                     g->precision);
            return NULL;
        }
    }
    matchcl_ctx_options_default(&co);
    co.device = g->device;
    co.platform = g->platform;
    co.profile = (enum matchcl_profile)profile;
    co.precision = (enum matchcl_precision)precision;
    co.verbose = g->quiet ? 0 : (g->verbose_set ? 2 : 1);
    co.metamonitor = g->no_metamonitor ? 0 : 1;
    return matchcl_ctx_create(&co, err, errlen);
}

static matchcl_matcher *load_matcher(const struct globals *g,
                                     struct matchcl_ctx *ctx,
                                     enum matchcl_matcher *kind, char *err,
                                     size_t errlen)
{
    int k = g->matcher ? matchcl_matcher_parse(g->matcher) : MATCHCL_ROMA_V2REF;
    matchcl_matcher *m;

    if (k < 0) {
        snprintf(err, errlen,
                 "unknown matcher <%s> (roma_v2ref, roma, eloftr, "
                 "matchanything, matchanything_roma, disk)",
                 g->matcher);
        return NULL;
    }
    if (matchcl_matcher_load(ctx, (enum matchcl_matcher)k, NULL, &m, err,
                             errlen) != MATCHCL_OK)
        return NULL;
    if (kind)
        *kind = (enum matchcl_matcher)k;
    return m;
}

static void build_match_opts(const struct globals *g,
                             struct matchcl_match_options *mo)
{
    matchcl_match_options_default(mo);
    if (g->tile > 0)
        mo->tile = g->tile;
    if (g->overlap > 0)
        mo->overlap = g->overlap;
    if (g->window > 0)
        mo->window = g->window;
    if (g->dedup_radius > 0)
        mo->dedup_radius = g->dedup_radius;
    if (g->num > 0)
        mo->num = g->num;
    if (g->seed_set)
        mo->seed = g->seed;
    if (g->certainty > 0)
        mo->certainty = g->certainty;
    if (g->max_cycle > 0)
        mo->max_cycle = g->max_cycle;
}

/* ---- match ----------------------------------------------------------------
 */

static int cmd_match(const struct globals *g, int npos, char **pos)
{
    char err[512], *e = NULL;
    struct matchcl_image A, B;
    struct img_geo geoA, geoB;
    unsigned char *bufA = NULL, *bufB = NULL;
    unsigned char *vA = NULL, *vB = NULL;
    struct matchcl_ctx *ctx = NULL;
    matchcl_matcher *m = NULL;
    struct matchcl_matches *matches = NULL;
    struct matchcl_match_options mo;
    enum matchcl_matcher kind;
    const char *pathA, *pathB;
    int rc = 1;

    if (npos != 3) {
        fprintf(stderr, "matchcl: match takes two images\n");
        return 2;
    }
    pathA = pos[1];
    pathB = pos[2];
    rc = read_image(pathA, &A, &geoA, &bufA, &vA, &e);
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", e);
        free(e);
        goto out;
    }
    rc = read_image(pathB, &B, &geoB, &bufB, &vB, &e);
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", e);
        free(e);
        matchcl_image_free(&A);
        goto out;
    }
    ctx = build_ctx(g, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }
    m = load_matcher(g, ctx, &kind, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }
    build_match_opts(g, &mo);
    rc = matchcl_match(m, &A, &B, &mo, &matches, err, sizeof(err));
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }

    /* The matches: -o by extension, else CSV or JSON on stdout. */
    if (g->output) {
        const char *dot = strrchr(g->output, '.');
        const char *slash = strrchr(g->output, '/');
        const char *ext = dot && (!slash || dot > slash) ? dot : "";

        if (!strcmp(ext, ".npz"))
            rc = matchcl_write_npz(matches, g->output, err, sizeof(err));
        else if (!strcmp(ext, ".json"))
            rc = matchcl_write_json(matches, g->output, err, sizeof(err));
        else {
            FILE *f = fopen(g->output, "w");

            if (!f) {
                snprintf(err, sizeof(err), "cannot write <%s>: %s", g->output,
                         strerror(errno));
                rc = MATCHCL_EIO;
            }
            else {
                rc = write_csv(matches, f);
                if (fclose(f) && rc == MATCHCL_OK)
                    rc = MATCHCL_EIO;
            }
        }
        if (rc != MATCHCL_OK) {
            fprintf(stderr, "matchcl: %s\n", err);
            goto out;
        }
        warnf(g, "matchcl: %d matches to %s", matches->n, g->output);
    }
    else if (g->json)
        rc = write_json_stdout(matches);
    else {
        rc = write_csv(matches, stdout);
        if (rc == MATCHCL_OK)
            rc = fflush(stdout) == 0 ? MATCHCL_OK : MATCHCL_EIO;
    }
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: cannot write the matches\n");
        goto out;
    }
    warnf(g, "matchcl: %d matches (%s on %s)", matches->n,
          matchcl_matcher_name(kind), matchcl_ctx_device_name(ctx));
out:
    matchcl_matches_free(matches);
    matchcl_matcher_free(m);
    matchcl_ctx_destroy(ctx);
    matchcl_image_free(&A);
    matchcl_image_free(&B);
    free(bufA);
    free(bufB);
    free(vA);
    free(vB);
    geo_free(&geoA);
    geo_free(&geoB);
    return rc == MATCHCL_OK ? 0 : 1;
}

/* ---- dense ------------------------------------------------------------------
 */

static int cmd_dense(const struct globals *g, int npos, char **pos)
{
    char err[512], *e = NULL, *base = NULL;
    struct matchcl_image A, B;
    struct img_geo geoA, geoB;
    unsigned char *bufA = NULL, *bufB = NULL;
    unsigned char *vA = NULL, *vB = NULL;
    struct matchcl_ctx *ctx = NULL;
    matchcl_matcher *m = NULL;
    struct matchcl_field *field = NULL;
    struct matchcl_match_options mo;
    int rc = 1, i, n_cert = 0;
    double sx = 0, sy = 0;

    if (npos != 3) {
        fprintf(stderr, "matchcl: dense takes two images\n");
        return 2;
    }
    rc = read_image(pos[1], &A, &geoA, &bufA, &vA, &e);
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", e);
        free(e);
        goto out;
    }
    rc = read_image(pos[2], &B, &geoB, &bufB, &vB, &e);
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", e);
        free(e);
        matchcl_image_free(&A);
        goto out;
    }
    ctx = build_ctx(g, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }
    m = load_matcher(g, ctx, NULL, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }
    build_match_opts(g, &mo);
    rc = matchcl_dense(m, &A, &B, &mo, &field, err, sizeof(err));
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }

    base = g->output ? strdup(g->output) : base_of(pos[1]);
    if (!base) {
        fprintf(stderr, "matchcl: out of memory\n");
        rc = MATCHCL_ENOMEM;
        goto out;
    }
    if (!geoA.has_gt)
        warnf(g,
              "matchcl: %s has no usable georeferencing: plain rasters, "
              "shifts in cells",
              pos[1]);
    {
        const char *kinds[4] = {"dx", "dy", "certainty", "sd"};
        int nk = field->sd ? 4 : 3;

        for (i = 0; i < nk; i++) {
            char *path;

            if (asprintf(&path, "%s_%s.tif", base, kinds[i]) < 0)
                path = NULL;
            if (!path) {
                rc = MATCHCL_ENOMEM;
                goto out;
            }
            rc = write_field_tiff(path, field, &geoA, i, err, sizeof(err));
            if (rc != MATCHCL_OK) {
                fprintf(stderr, "matchcl: %s\n", err);
                free(path);
                goto out;
            }
            free(path);
        }
    }
    for (i = 0; i < field->rows * field->cols; i++)
        if (field->cert[i] > 0.5f) {
            n_cert++;
            sx += field->dx[i];
            sy += field->dy[i];
        }
    if (n_cert)
        warnf(g,
              "matchcl: %d confident cells of %d, mean shift (%.2f, %.2f) "
              "cells",
              n_cert, field->rows * field->cols, sx / n_cert, sy / n_cert);
    else
        warnf(g, "matchcl: no confident cell of %d", field->rows * field->cols);
    rc = MATCHCL_OK;
out:
    matchcl_field_free(field);
    matchcl_matcher_free(m);
    matchcl_ctx_destroy(ctx);
    matchcl_image_free(&A);
    matchcl_image_free(&B);
    free(bufA);
    free(bufB);
    free(vA);
    free(vB);
    free(base);
    geo_free(&geoA);
    geo_free(&geoB);
    return rc == MATCHCL_OK ? 0 : 1;
}

/* ---- estimate ---------------------------------------------------------------
 */

static int cmd_estimate(const struct globals *g, int npos, char **pos)
{
    char err[512], *e = NULL;
    struct matchcl_image A, B;
    struct img_geo geoA, geoB;
    unsigned char *bufA = NULL, *bufB = NULL;
    unsigned char *vA = NULL, *vB = NULL;
    struct matchcl_ctx *ctx = NULL;
    matchcl_matcher *m = NULL;
    struct matchcl_matches *matches = NULL;
    double *pts = NULL; /* 4 doubles per point: x, y, X, Y, the fit data */
    struct matchcl_estimate_options eo;
    struct matchcl_estimate *est = NULL;
    struct matchcl_match_options mo;
    enum matchcl_matcher kind;
    int rc = 1, i, map_mode = 0, model_i, method_i;
    double cell = 1.0, rmse = 0.0, cx, cy;

    if (npos != 3) {
        fprintf(stderr, "matchcl: estimate takes two images\n");
        return 2;
    }
    model_i = g->model ? matchcl_model_parse(g->model) : MATCHCL_AFFINE;
    method_i = g->method ? matchcl_method_parse(g->method) : MATCHCL_SUPERANSAC;
    if (model_i < 0) {
        fprintf(stderr, "matchcl: unknown model <%s>\n", g->model);
        return 2;
    }
    if (method_i < 0) {
        fprintf(stderr, "matchcl: unknown method <%s>\n", g->method);
        return 2;
    }
    rc = read_image(pos[1], &A, &geoA, &bufA, &vA, &e);
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", e);
        free(e);
        goto out;
    }
    rc = read_image(pos[2], &B, &geoB, &bufB, &vB, &e);
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", e);
        free(e);
        matchcl_image_free(&A);
        goto out;
    }
    ctx = build_ctx(g, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }
    m = load_matcher(g, ctx, &kind, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }
    build_match_opts(g, &mo);
    rc = matchcl_match(m, &A, &B, &mo, &matches, err, sizeof(err));
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }

    /* The fit runs in map units when both images are georeferenced in
     * one CRS (as the addon's region fit does), else in cells. */
    map_mode = same_crs(&geoA, &geoB);
    if (map_mode)
        cell = sqrt(fabs(geoA.gt[1] * geoA.gt[5]));
    else
        cell = 1.0;
    pts = calloc((size_t)(matches->n ? matches->n : 1), 4 * sizeof(double));
    if (!pts) {
        fprintf(stderr, "matchcl: out of memory\n");
        rc = MATCHCL_ENOMEM;
        goto out;
    }
    for (i = 0; i < matches->n; i++) {
        if (map_mode) {
            pts[4 * (size_t)i + 0] =
                geoA.gt[0] + (matches->x1[i] + 0.5) * geoA.gt[1];
            pts[4 * (size_t)i + 1] =
                geoA.gt[3] + (matches->y1[i] + 0.5) * geoA.gt[5];
            pts[4 * (size_t)i + 2] =
                geoB.gt[0] + (matches->x2[i] + 0.5) * geoB.gt[1];
            pts[4 * (size_t)i + 3] =
                geoB.gt[3] + (matches->y2[i] + 0.5) * geoB.gt[5];
        }
        else {
            pts[4 * (size_t)i + 0] = matches->x1[i];
            pts[4 * (size_t)i + 1] = matches->y1[i];
            pts[4 * (size_t)i + 2] = matches->x2[i];
            pts[4 * (size_t)i + 3] = matches->y2[i];
        }
    }

    matchcl_estimate_options_default(&eo);
    eo.model = (enum matchcl_model)model_i;
    eo.method = (enum matchcl_method)method_i;
    eo.threshold = g->threshold_set ? g->threshold : 3.0 * cell;
    if (g->confidence > 0)
        eo.confidence = g->confidence;
    if (map_mode) {
        /* The addon's region fit: 8 cells of spacing, a 20-cell graph
         * cut, in map units. */
        eo.spacing = 8.0 * cell;
        eo.gc_radius = 20.0 * cell;
    }
    rc = matchcl_estimate(pts, matches->n, matches->cost, &eo, &est, err,
                          sizeof(err));
    if (rc != MATCHCL_OK) {
        fprintf(stderr, "matchcl: %s\n", err);
        goto out;
    }

    /* The matches file, when asked for. */
    if (g->output) {
        const char *dot = strrchr(g->output, '.');
        const char *slash = strrchr(g->output, '/');
        const char *ext = dot && (!slash || dot > slash) ? dot : "";

        if (!strcmp(ext, ".npz"))
            rc = matchcl_write_npz(matches, g->output, err, sizeof(err));
        else if (!strcmp(ext, ".json"))
            rc = matchcl_write_json(matches, g->output, err, sizeof(err));
        else {
            FILE *f = fopen(g->output, "w");

            if (!f) {
                snprintf(err, sizeof(err), "cannot write <%s>: %s", g->output,
                         strerror(errno));
                rc = MATCHCL_EIO;
            }
            else {
                rc = write_csv(matches, f);
                if (fclose(f) && rc == MATCHCL_OK)
                    rc = MATCHCL_EIO;
            }
        }
        if (rc != MATCHCL_OK) {
            fprintf(stderr, "matchcl: %s\n", err);
            goto out;
        }
    }

    if (est->ok)
        for (i = 0; i < est->n; i++)
            if (est->inlier[i])
                rmse += est->residual[i] * est->residual[i];
    rmse = est->ok && est->ninliers ? sqrt(rmse / est->ninliers) : NAN;
    cx = map_mode ? geoA.gt[0] + A.cols * 0.5 * geoA.gt[1] : A.cols * 0.5;
    cy = map_mode ? geoA.gt[3] + A.rows * 0.5 * geoA.gt[5] : A.rows * 0.5;

    if (g->json) {
        printf("{\"command\":\"estimate\",\"matcher\":");
        json_str(stdout, matchcl_matcher_name(kind));
        printf(",\"device\":");
        json_str(stdout, matchcl_ctx_device_name(ctx));
        printf(",\"n\":%d,\"inliers\":%d,\"model\":", est->n, est->ninliers);
        json_str(stdout,
                 matchcl_model_name(est->ok ? est->model.type : eo.model));
        printf(",\"method\":");
        json_str(stdout, matchcl_method_name(eo.method));
        printf(",\"rmse\":%.9g,\"rmse_units\":%s,\"plausible\":%s", rmse,
               map_mode ? "\"map\"" : "\"cells\"",
               est->ok && matchcl_model_plausible(&est->model, cx, cy, 2.0)
                   ? "true"
                   : "false");
        if (map_mode)
            printf(",\"epsg_a\":%d,\"epsg_b\":%d", geoA.epsg, geoB.epsg);
        printf(",\"matches\":");
        if (g->output)
            json_str(stdout, g->output);
        else
            fputs("null", stdout);
        printf("}\n");
    }
    else {
        printf("model:    %s (%s), threshold %.4g %s\n",
               matchcl_model_name(est->ok ? est->model.type : eo.model),
               matchcl_method_name(eo.method), eo.threshold,
               map_mode ? "map units" : "cells");
        printf("matches:  %d, inliers: %d\n", est->n, est->ninliers);
        printf("rmse:     %.6g %s (inliers)\n", rmse,
               map_mode ? "map units" : "cells");
        printf("plausible: %s at (%.6g, %.6g)\n",
               est->ok && matchcl_model_plausible(&est->model, cx, cy, 2.0)
                   ? "yes"
                   : "no",
               cx, cy);
        if (!est->ok)
            printf("no plausible model was found\n");
        else {
            const double *gtA =
                map_mode ? geoA.gt : (double[]){0, 1, 0, 0, 0, 1};
            double X, Y;

            if (map_mode)
                printf("crs:      A EPSG:%d -> B EPSG:%d\n",
                       geoA.epsg ? geoA.epsg : 0, geoB.epsg ? geoB.epsg : 0);
            printf("mapping:  A's corners map to B (%s):\n",
                   map_mode ? "map units" : "cells");
            for (i = 0; i < 4; i++) {
                double x = (i & 1) ? A.cols - 0.5 : 0.5;
                double y = (i & 2) ? A.rows - 0.5 : 0.5;
                double xa = gtA[0] + x * gtA[1];
                double ya = gtA[3] + y * gtA[5];

                if (matchcl_model_apply(&est->model, xa, ya, &X, &Y) ==
                    MATCHCL_OK)
                    printf("          (%.6g, %.6g) -> (%.6g, %.6g)\n", xa, ya,
                           X, Y);
            }
        }
        if (g->output)
            printf("matches:  written to %s\n", g->output);
    }
    rc = MATCHCL_OK;
out:
    matchcl_estimate_free(est);
    free(pts);
    matchcl_matches_free(matches);
    matchcl_matcher_free(m);
    matchcl_ctx_destroy(ctx);
    matchcl_image_free(&A);
    matchcl_image_free(&B);
    free(bufA);
    free(bufB);
    free(vA);
    free(vB);
    geo_free(&geoA);
    geo_free(&geoB);
    return rc == MATCHCL_OK ? 0 : 1;
}

/* ---- info
 * --------------------------------------------------------------------- */

/* What each matcher gives, as the manual's table: only the Roma family
 * gives a dense field, with a predicted standard deviation and a cycle
 * error. */
static const struct {
    int dense, cycle, sd;
} mprops[MATCHCL_NMATCHERS] = {
    [MATCHCL_ROMA_V2REF] = {1, 1, 1},
    [MATCHCL_ROMA] = {1, 1, 1},
    [MATCHCL_ELOFTR] = {0, 0, 0},
    [MATCHCL_MATCHANYTHING] = {0, 0, 0},
    [MATCHCL_MATCHANYTHING_ROMA] = {1, 1, 1},
    [MATCHCL_DISK] = {0, 0, 0},
};

static int cmd_info(const struct globals *g)
{
    char err[512];
    struct matchcl_device devs[64];
    char models[PATH_MAX];
    struct matchcl_ctx *ctx = NULL;
    int ndev = 0, i, k;

    matchcl_default_models_dir(models, sizeof(models));
    ndev = matchcl_list_devices(devs, 64, err, sizeof(err));
    if (ndev < 0) {
        fprintf(stderr, "matchcl: %s\n", err);
        return 1;
    }
    ctx = build_ctx(g, err, sizeof(err)); /* NULL when no device: the
                                             listing still reports */

    if (g->json) {
        printf("{\"version\":");
        json_str(stdout, matchcl_version());
        printf(",\"abi\":%d,\"models_dir\":", matchcl_abi_version());
        json_str(stdout, models);
        if (ctx) {
            printf(",\"device\":{\"name\":");
            json_str(stdout, matchcl_ctx_device_name(ctx));
            printf(",\"platform\":");
            json_str(stdout, matchcl_ctx_platform_name(ctx));
            printf(",\"profile\":");
            json_str(stdout, matchcl_profile_name(matchcl_ctx_profile(ctx)));
            printf(",\"reason\":");
            json_str(stdout, matchcl_ctx_profile_reason(ctx));
            printf("}");
        }
        else
            printf(",\"device\":null");
        printf(",\"opencl_devices\":[");
        for (i = 0; i < ndev; i++) {
            printf("%s{\"name\":", i ? "," : "");
            json_str(stdout, devs[i].name);
            printf(",\"platform\":");
            json_str(stdout, devs[i].platform);
            printf(",\"is_gpu\":%s}", devs[i].is_gpu ? "true" : "false");
        }
        printf("],\"matchers\":[");
        for (k = 0; k < MATCHCL_NMATCHERS; k++) {
            matchcl_weights_info wi[8];
            int nw = matchcl_weights_count((enum matchcl_matcher)k);
            int j;

            if (nw < 0)
                continue;
            if (matchcl_weights_status((enum matchcl_matcher)k, wi, nw) !=
                MATCHCL_OK)
                continue;
            printf("%s{\"name\":", k ? "," : "");
            json_str(stdout, matchcl_matcher_name((enum matchcl_matcher)k));
            printf(",\"dense\":%s,\"cycle\":%s,\"sd\":%s,\"weights\":[",
                   mprops[k].dense ? "true" : "false",
                   mprops[k].cycle ? "true" : "false",
                   mprops[k].sd ? "true" : "false");
            for (j = 0; j < nw; j++) {
                printf("%s{\"path\":", j ? "," : "");
                json_str(stdout, wi[j].path);
                printf(",\"state\":%s,\"size\":%lld}",
                       wi[j].state == MATCHCL_W_PRESENT   ? "\"present\""
                       : wi[j].state == MATCHCL_W_MISSING ? "\"missing\""
                                                          : "\"opt-in\"",
                       wi[j].size);
            }
            printf("]}");
        }
        printf("]}\n");
    }
    else {
        printf("matchcl %s (ABI %d)\n", matchcl_version(),
               matchcl_abi_version());
        printf("models: %s\n", models[0] ? models
                                         : "(no HOME, no "
                                           "MATCHCL_MODELS)");
        printf("opencl devices: %d\n", ndev);
        for (i = 0; i < ndev; i++)
            printf("  %d: %s [%s]%s\n", i, devs[i].name, devs[i].platform,
                   devs[i].is_gpu ? "" : " (cpu)");
        if (ctx)
            printf("device: %s [%s], profile %s (%s)\n",
                   matchcl_ctx_device_name(ctx), matchcl_ctx_platform_name(ctx),
                   matchcl_profile_name(matchcl_ctx_profile(ctx)),
                   matchcl_ctx_profile_reason(ctx));
        else
            printf("device: none (%s)\n", err);
        printf("matchers:\n");
        for (k = 0; k < MATCHCL_NMATCHERS; k++) {
            matchcl_weights_info wi[8];
            int nw = matchcl_weights_count((enum matchcl_matcher)k);
            int present = 0, j;

            if (nw < 0 || matchcl_weights_status((enum matchcl_matcher)k, wi,
                                                 nw) != MATCHCL_OK)
                continue;
            for (j = 0; j < nw; j++)
                present += wi[j].state == MATCHCL_W_PRESENT;
            printf("  %-18s %s%s%s  weights %d/%d\n",
                   matchcl_matcher_name((enum matchcl_matcher)k),
                   mprops[k].dense ? "dense " : "sparse ",
                   mprops[k].sd ? "sd " : "", mprops[k].cycle ? "cycle" : "",
                   present, nw);
        }
    }
    matchcl_ctx_destroy(ctx);
    return 0;
}

/* ---- fetch
 * --------------------------------------------------------------------- */

static int cmd_fetch(const struct globals *g, int npos, char **pos)
{
    int offline = g->offline;
    const char *env = getenv("MATCHCL_OFFLINE");
    int k, first = 0, last = MATCHCL_NMATCHERS - 1, rc = 0;

    if (env && *env && strcmp(env, "0") != 0)
        offline = 1;
    if (npos >= 2) {
        first = last = matchcl_matcher_parse(pos[1]);
        if (first < 0) {
            fprintf(stderr, "matchcl: unknown matcher <%s>\n", pos[1]);
            return 2;
        }
    }
    for (k = first; k <= last; k++) {
        int r = matchcl_weights_fetch((enum matchcl_matcher)k, offline);
        const char *name = matchcl_matcher_name((enum matchcl_matcher)k);

        if (r == MATCHCL_OK)
            warnf(g, "matchcl: %s: weights ready", name);
        else if (r == MATCHCL_EOPTIN && npos < 2)
            /* Fetching everything: the opt-in matcher is reported, not
             * failed (the library already said where to put its
             * weights). */
            warnf(g, "matchcl: %s: opt-in weights missing (see NOTICE)", name);
        else {
            fprintf(stderr, "matchcl: %s: fetch failed (code %d)\n", name, r);
            rc = 1;
        }
    }
    return rc;
}

/* ---- selftest
 * ------------------------------------------------------------------- */

/* The golden tests of the shipped data folder: the versions and the
 * weights table always; the synthetic pair matched against itself, and
 * the real pair matched, when the weights and a device are there. The
 * folder holds, as tests/golden does: pairs/<name>/{pair.json,
 * query.tif, reference.tif}. P7 packages it. */
static int cmd_selftest(const struct globals *g)
{
    const char *dir = g->selftest_dir;
    const char *env = getenv("MATCHCL_SELFTEST");
    char ref[PATH_MAX], qry[PATH_MAX], tmpdir[PATH_MAX];
    char err[512], *e = NULL;
    struct matchcl_image A, B;
    struct img_geo geoA, geoB;
    unsigned char *bufA = NULL, *bufB = NULL;
    unsigned char *vA = NULL, *vB = NULL;
    struct matchcl_ctx *ctx = NULL;
    matchcl_matcher *m = NULL;
    int passed = 0, skipped = 0, failed = 0;

    if (!dir || !*dir)
        dir = env && *env ? env : "/usr/share/matchcl/selftest";
    if (!dir_exists(dir)) {
        fprintf(stderr,
                "matchcl: no selftest data in <%s> (--dir, $MATCHCL_SELFTEST "
                "or /usr/share/matchcl/selftest)\n",
                dir);
        return 1;
    }
    printf("selftest: data in %s\n", dir);
    printf("selftest: matchcl %s (ABI %d)\n", matchcl_version(),
           matchcl_abi_version());
    passed++;

    snprintf(tmpdir, sizeof(tmpdir), "%s/matchcl-selftest-XXXXXX",
             getenv("TMPDIR") && *getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    if (!mkdtemp(tmpdir)) {
        fprintf(stderr, "matchcl: cannot make a temporary folder: %s\n",
                strerror(errno));
        return 1;
    }

    /* The synthetic pair against itself: a zero shift. */
    snprintf(ref, sizeof(ref), "%s/pairs/synthetic/reference.tif", dir);
    if (file_exists(ref)) {
        struct matchcl_matches *matches = NULL;
        struct matchcl_match_options mo;
        struct matchcl_estimate_options eo;
        struct matchcl_estimate *est = NULL;
        enum matchcl_matcher kind;
        int i, n_zero = 0;

        if (read_image(ref, &A, &geoA, &bufA, &vA, &e) != MATCHCL_OK) {
            fprintf(stderr, "selftest: FAIL reading %s: %s\n", ref, e);
            free(e);
            failed++;
            goto synth_done;
        }
        B = A; /* the same image, the same buffer */
        ctx = build_ctx(g, err, sizeof(err));
        if (!ctx) {
            printf("selftest: SKIP synthetic (no device: %s)\n", err);
            skipped++;
            goto synth_done;
        }
        m = load_matcher(g, ctx, &kind, err, sizeof(err));
        if (!m) {
            printf("selftest: SKIP synthetic (%s)\n", err);
            skipped++;
            matchcl_ctx_destroy(ctx);
            ctx = NULL;
            goto synth_done;
        }
        matchcl_match_options_default(&mo);
        mo.window = 16;
        if (matchcl_match(m, &A, &B, &mo, &matches, err, sizeof(err)) !=
            MATCHCL_OK) {
            fprintf(stderr, "selftest: FAIL matching %s against itself: %s\n",
                    ref, err);
            failed++;
            goto synth_done;
        }
        if (!matches->n) {
            fprintf(stderr, "selftest: FAIL no matches on a self match\n");
            failed++;
            matchcl_matches_free(matches);
            goto synth_done;
        }
        for (i = 0; i < matches->n; i++)
            if (fabs(matches->x2[i] - matches->x1[i]) <= 1.5f &&
                fabs(matches->y2[i] - matches->y1[i]) <= 1.5f)
                n_zero++;
        if (n_zero * 2 < matches->n) {
            fprintf(stderr,
                    "selftest: FAIL only %d of %d self matches within 1.5 "
                    "cells\n",
                    n_zero, matches->n);
            failed++;
        }
        else {
            char path[PATH_MAX + 32];

            matchcl_estimate_options_default(&eo);
            eo.threshold = 3.0;
            if (matchcl_estimate_matches(matches, &eo, &est, err,
                                         sizeof(err)) != MATCHCL_OK ||
                !est->ok) {
                fprintf(stderr, "selftest: FAIL the self estimate: %s\n",
                        est ? err : "no model");
                failed++;
            }
            else {
                snprintf(path, sizeof(path), "%s/matches.json", tmpdir);
                if (matchcl_write_json(matches, path, err, sizeof(err)) !=
                    MATCHCL_OK) {
                    fprintf(stderr, "selftest: FAIL the JSON writer: %s\n",
                            err);
                    failed++;
                }
                snprintf(path, sizeof(path), "%s/matches.npz", tmpdir);
                if (matchcl_write_npz(matches, path, err, sizeof(err)) !=
                    MATCHCL_OK) {
                    fprintf(stderr, "selftest: FAIL the NPZ writer: %s\n", err);
                    failed++;
                }
                printf("selftest: ok synthetic self match (%d matches, "
                       "estimate and writers; %s)\n",
                       matches->n, tmpdir);
                passed++;
            }
        }
        matchcl_estimate_free(est);
        matchcl_matches_free(matches);
    synth_done:
        matchcl_matcher_free(m);
        matchcl_ctx_destroy(ctx);
        m = NULL;
        ctx = NULL;
        matchcl_image_free(&A);
        free(bufA);
        free(vA);
        bufA = NULL;
        vA = NULL;
        geo_free(&geoA);
    }
    else
        printf("selftest: SKIP synthetic (no pairs/synthetic/reference.tif)\n"),
            skipped++;

    /* The real pair: reported, not judged. */
    snprintf(qry, sizeof(qry), "%s/pairs/s2_ream/query.tif", dir);
    snprintf(ref, sizeof(ref), "%s/pairs/s2_ream/reference.tif", dir);
    if (file_exists(qry) && file_exists(ref)) {
        struct matchcl_matches *matches = NULL;
        struct matchcl_match_options mo;
        enum matchcl_matcher kind;
        int i, n_in = 0;
        double sx = 0, sy = 0;

        ctx = ctx ? ctx : build_ctx(g, err, sizeof(err));
        if (!ctx) {
            printf("selftest: SKIP s2_ream (no device)\n");
            skipped++;
            goto s2_done;
        }
        m = load_matcher(g, ctx, &kind, err, sizeof(err));
        if (!m) {
            printf("selftest: SKIP s2_ream (%s)\n", err);
            skipped++;
            goto s2_done;
        }
        if (read_image(qry, &A, &geoA, &bufA, &vA, &e) != MATCHCL_OK ||
            read_image(ref, &B, &geoB, &bufB, &vB, &e) != MATCHCL_OK) {
            fprintf(stderr, "selftest: FAIL reading the s2_ream pair: %s\n", e);
            free(e);
            failed++;
            goto s2_done;
        }
        matchcl_match_options_default(&mo);
        mo.window = 32;
        if (matchcl_match(m, &A, &B, &mo, &matches, err, sizeof(err)) !=
            MATCHCL_OK) {
            fprintf(stderr, "selftest: FAIL matching the s2_ream pair: %s\n",
                    err);
            failed++;
            goto s2_done;
        }
        for (i = 0; i < matches->n; i++) {
            sx += matches->x2[i] - matches->x1[i];
            sy += matches->y2[i] - matches->y1[i];
            if (matches->cost[i] <= 0.5)
                n_in++;
        }
        printf("selftest: ok s2_ream (%d matches, %d certain, mean shift "
               "(%.2f, %.2f) cells)\n",
               matches->n, n_in, matches->n ? sx / matches->n : 0.0,
               matches->n ? sy / matches->n : 0.0);
        passed++;
        matchcl_matches_free(matches);
    s2_done:
        matchcl_matcher_free(m);
        matchcl_ctx_destroy(ctx);
        m = NULL;
        ctx = NULL;
        matchcl_image_free(&A);
        matchcl_image_free(&B);
        free(bufA);
        free(bufB);
        free(vA);
        free(vB);
        geo_free(&geoA);
        geo_free(&geoB);
    }
    else
        printf("selftest: SKIP s2_ream (no pairs/s2_ream)\n"), skipped++;

    printf("selftest: %d passed, %d skipped, %d failed\n", passed, skipped,
           failed);
    return failed ? 1 : 0;
}

/* ---- main
 * ------------------------------------------------------------------------ */

enum {
    O_PLATFORM = 1000,
    O_PRECISION,
    O_NO_METAMONITOR,
    O_TILE,
    O_OVERLAP,
    O_CERTAINTY,
    O_NUM,
    O_SEED,
    O_MAX_CYCLE,
    O_WINDOW,
    O_DEDUP_RADIUS,
    O_MODEL,
    O_METHOD,
    O_THRESHOLD,
    O_CONFIDENCE,
    O_JSON,
    O_OFFLINE,
    O_DIR,
    O_VERSION
};

static struct option long_opts[] = {
    {"matcher", required_argument, NULL, 'm'},
    {"device", required_argument, NULL, 'd'},
    {"platform", required_argument, NULL, O_PLATFORM},
    {"profile", required_argument, NULL, 'p'},
    {"precision", required_argument, NULL, O_PRECISION},
    {"no-metamonitor", no_argument, NULL, O_NO_METAMONITOR},
    {"tile", required_argument, NULL, O_TILE},
    {"overlap", required_argument, NULL, O_OVERLAP},
    {"certainty", required_argument, NULL, O_CERTAINTY},
    {"num", required_argument, NULL, O_NUM},
    {"seed", required_argument, NULL, O_SEED},
    {"max-cycle", required_argument, NULL, O_MAX_CYCLE},
    {"window", required_argument, NULL, O_WINDOW},
    {"dedup-radius", required_argument, NULL, O_DEDUP_RADIUS},
    {"model", required_argument, NULL, O_MODEL},
    {"method", required_argument, NULL, O_METHOD},
    {"threshold", required_argument, NULL, O_THRESHOLD},
    {"confidence", required_argument, NULL, O_CONFIDENCE},
    {"output", required_argument, NULL, 'o'},
    {"json", no_argument, NULL, O_JSON},
    {"quiet", no_argument, NULL, 'q'},
    {"verbose", no_argument, NULL, 'v'},
    {"offline", no_argument, NULL, O_OFFLINE},
    {"dir", required_argument, NULL, O_DIR},
    {"help", no_argument, NULL, 'h'},
    {"version", no_argument, NULL, O_VERSION},
    {NULL, 0, NULL, 0}};

int main(int argc, char **argv)
{
    struct globals g;
    const char *cmd;
    int c, npos, rc;

    GDALAllRegister();
    memset(&g, 0, sizeof(g));
    while ((c = getopt_long(argc, argv, "m:d:p:o:qvh", long_opts, NULL)) !=
           -1) {
        switch (c) {
        case 'm':
            g.matcher = optarg;
            break;
        case 'd':
            g.device = optarg;
            break;
        case O_PLATFORM:
            g.platform = optarg;
            break;
        case 'p':
            g.profile = optarg;
            break;
        case O_PRECISION:
            g.precision = optarg;
            break;
        case O_NO_METAMONITOR:
            g.no_metamonitor = 1;
            break;
        case O_TILE:
            g.tile = atoi(optarg);
            break;
        case O_OVERLAP:
            g.overlap = atoi(optarg);
            break;
        case O_CERTAINTY:
            g.certainty = atof(optarg);
            break;
        case O_NUM:
            g.num = atoi(optarg);
            break;
        case O_SEED:
            g.seed = strtoull(optarg, NULL, 10);
            g.seed_set = 1;
            break;
        case O_MAX_CYCLE:
            g.max_cycle = atof(optarg);
            break;
        case O_WINDOW:
            g.window = atoi(optarg);
            break;
        case O_DEDUP_RADIUS:
            g.dedup_radius = atoi(optarg);
            break;
        case O_MODEL:
            g.model = optarg;
            break;
        case O_METHOD:
            g.method = optarg;
            break;
        case O_THRESHOLD:
            g.threshold = atof(optarg);
            g.threshold_set = 1;
            break;
        case O_CONFIDENCE:
            g.confidence = atof(optarg);
            break;
        case 'o':
            g.output = optarg;
            break;
        case O_JSON:
            g.json = 1;
            break;
        case 'q':
            g.quiet = 1;
            break;
        case 'v':
            g.verbose_set = 1;
            break;
        case O_OFFLINE:
            g.offline = 1;
            break;
        case O_DIR:
            g.selftest_dir = optarg;
            break;
        case 'h':
            usage(stdout);
            return 0;
        case O_VERSION:
            printf("matchcl %s (ABI %d)\n", matchcl_version(),
                   matchcl_abi_version());
            return 0;
        default:
            usage(stderr);
            return 2;
        }
    }
    npos = argc - optind;
    if (npos < 1) {
        usage(stderr);
        return 2;
    }
    cmd = argv[optind];
    if (!strcmp(cmd, "match"))
        rc = cmd_match(&g, npos, &argv[optind]);
    else if (!strcmp(cmd, "dense"))
        rc = cmd_dense(&g, npos, &argv[optind]);
    else if (!strcmp(cmd, "estimate"))
        rc = cmd_estimate(&g, npos, &argv[optind]);
    else if (!strcmp(cmd, "info"))
        rc = cmd_info(&g);
    else if (!strcmp(cmd, "fetch"))
        rc = cmd_fetch(&g, npos, &argv[optind]);
    else if (!strcmp(cmd, "selftest"))
        rc = cmd_selftest(&g);
    else {
        fprintf(stderr, "matchcl: unknown command <%s>\n", cmd);
        usage(stderr);
        return 2;
    }
    return rc;
}