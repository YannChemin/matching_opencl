/* SPDX-License-Identifier: Unlicense */

/* libmatchcl: learned image matching with OpenCL -- the matchers of
 * i.coregistration.opencl (RoMa, RoMa v2's refiners, Efficient LoFTR,
 * MatchAnything, DISK + AdaLAM) and their robust estimators, as a
 * library with a C header, a command and a Python module. No PyTorch,
 * CUDA or Python at run time.
 *
 * The API (TODO.md is the work plan): the version pair, the error codes,
 * the callbacks, the matchers, the weight lookup and fetch, the robust
 * estimation (P0..P5), and -- P6 -- the context and device calls, the
 * image, matcher, run and writer calls this header completes below.
 *
 * Typical use:
 *
 *     struct matchcl_ctx_options co;
 *     char err[256];
 *     matchcl_ctx_options_default(&co);
 *     struct matchcl_ctx *ctx = matchcl_ctx_create(&co, err, sizeof(err));
 *     matchcl_matcher *m = NULL;
 *     matchcl_matcher_load(ctx, MATCHCL_ROMA_V2REF, NULL, &m, err,
 *                          sizeof(err));
 *     struct matchcl_image a, b;
 *     matchcl_image_from_array(..., &a, ...);
 *     struct matchcl_matches *matches = NULL;
 *     matchcl_match(m, &a, &b, NULL, &matches, err, sizeof(err));
 *     matchcl_write_json(matches, "matches.json", err, sizeof(err));
 *     matchcl_matches_free(matches);
 *     matchcl_matcher_free(m);
 *     matchcl_ctx_destroy(ctx);
 *
 * Rules: no global state (two contexts in one process work), no exit()
 * or stdout printing in the library, every call that can fail returns a
 * MATCHCL_E* code and puts its message in the caller's err buffer. */

#ifndef MATCHCL_H
#define MATCHCL_H

#include <limits.h>
#include <stddef.h>

#if defined(__cplusplus)
extern "C" {
#endif

/* Exported from the shared library, which is built with hidden
 * visibility: only matchcl_* symbols cross the boundary. */
#if defined(MATCHCL_BUILDING) && defined(__GNUC__)
#define MATCHCL_EXPORT __attribute__((visibility("default")))
#else
#define MATCHCL_EXPORT
#endif

/* Bumped with the SONAME on any incompatible change; the Python module
 * checks it at import time. */
#define MATCHCL_ABI_VERSION 1

MATCHCL_EXPORT const char *matchcl_version(void);
MATCHCL_EXPORT int matchcl_abi_version(void);

/* Negative error codes of the calls that can fail; the message goes to
 * the context's log callback and, on the calls that take one, to the
 * caller's err buffer. */
enum matchcl_error {
    MATCHCL_OK = 0,
    MATCHCL_EINVAL = -1,    /* Bad argument or option. */
    MATCHCL_ENOMEM = -2,    /* Out of memory. */
    MATCHCL_ENOENT = -3,    /* Missing weight, model or input file. */
    MATCHCL_EIO = -4,       /* Read, write or download error. */
    MATCHCL_EFORMAT = -5,   /* Unreadable checkpoint or file format. */
    MATCHCL_EOPENCL = -6,   /* OpenCL device, program or run failure. */
    MATCHCL_EOFFLINE = -7,  /* Network needed, MATCHCL_OFFLINE=1 set. */
    MATCHCL_EINTERNAL = -8, /* Should not happen. */
    MATCHCL_EOPTIN = -9     /* Weights whose licence forbids downloading. */
};

/* Log callback: level 0 warning, 1 message, 2 detail, 3 debugging. */
typedef void (*matchcl_log_fn)(void *user, int level, const char *msg);

/* Progress callback: one rising fraction 0..1 over the whole call, with
 * the stage name. The command's default sink reports to MetaMonitor
 * (https://github.com/YannChemin/MetaMonitor). */
typedef void (*matchcl_progress_fn)(void *user, double fraction,
                                    const char *stage);

/* One library session: device, profile, callbacks. Opaque here; the
 * calls taking it come with P6. Two contexts in one process work, and
 * the library keeps no other global state. */
struct matchcl_ctx;

/* The matchers, by the names the command and the Python module use.
 * MATCHCL_MATCHANYTHING_ROMA's weights are opt-in (NOTICE): the
 * library never downloads them. The matching calls for these come
 * with P6. */
enum matchcl_matcher {
    MATCHCL_ROMA_V2REF = 0, /* RoMa + RoMa v2's refiners: the default. */
    MATCHCL_ROMA,
    MATCHCL_ELOFTR,
    MATCHCL_MATCHANYTHING,
    MATCHCL_MATCHANYTHING_ROMA, /* opt-in weights */
    MATCHCL_DISK,
    MATCHCL_NMATCHERS
};

/* Name of a matcher ("roma_v2ref", ...), NULL if not a matcher; and
 * the matcher of a name, -1 if unknown. */
MATCHCL_EXPORT const char *matchcl_matcher_name(enum matchcl_matcher matcher);
MATCHCL_EXPORT int matchcl_matcher_parse(const char *name);

/* State of one of a matcher's weight files. */
enum matchcl_weights_state {
    MATCHCL_W_MISSING = 0, /* absent; a fetch downloads it */
    MATCHCL_W_PRESENT,     /* present at path */
    MATCHCL_W_OPTIN        /* absent; its licence forbids downloading */
};

/* One weight file of a matcher. */
typedef struct matchcl_weights_info {
    char path[PATH_MAX]; /* where the file is, or where a fetch puts it */
    char url[512];       /* where a download gets it from ("" when it is
                          * never downloaded, as the opt-in file) */
    char sha256[65];     /* its digest, or "" when unknown */
    enum matchcl_weights_state state;
    long long size; /* expected size in bytes, 0 when unknown */
} matchcl_weights_info;

/* Number of weight files of a matcher, or a MATCHCL_E* code. */
MATCHCL_EXPORT int matchcl_weights_count(enum matchcl_matcher matcher);

/* Fill info[0 .. n-1] with the state of a matcher's weight files, at
 * most matchcl_weights_count(matcher) of them. Returns MATCHCL_OK or a
 * MATCHCL_E* code. */
MATCHCL_EXPORT int matchcl_weights_status(enum matchcl_matcher matcher,
                                          matchcl_weights_info *info, int n);

/* Download the missing weight files of a matcher that its licence
 * allows (never a MATCHCL_W_OPTIN file), checking size and sha256 and
 * reporting progress (a MetaMonitor slot named after the file,
 * https://github.com/YannChemin/MetaMonitor). offline refuses any
 * download; MATCHCL_OFFLINE=1 does the same. Returns MATCHCL_OK,
 * MATCHCL_EOFFLINE (offline and something missing), MATCHCL_EOPTIN (the
 * matcher's opt-in weights are missing; the message says where to put
 * them), or another MATCHCL_E* code on failure. These calls need no
 * context and report on stderr until P6 gives them one. */
MATCHCL_EXPORT int matchcl_weights_fetch(enum matchcl_matcher matcher,
                                         int offline);

/* Download url to path: a partial file is resumed, one MetaMonitor
 * slot (https://github.com/YannChemin/MetaMonitor) follows the
 * download, and progress goes to stderr. The size is checked when it
 * is non-zero, the sha256 when it is given (NULL: no check). Returns
 * MATCHCL_OK, or MATCHCL_EINVAL / MATCHCL_EIO with the message in err
 * (a download that fails, a wrong size or a digest mismatch are
 * fatal to the library, and land here as the error). The addon runs
 * with this: its checkpoint= and weights_dir= options resolve the
 * files themselves and download the missing ones with it, taking the
 * url, the size and the sha256 of the standard files from
 * matchcl_weights_status(). */
MATCHCL_EXPORT int matchcl_download(const char *url, const char *path,
                                    long long size, const char *sha256,
                                    char *err, size_t errlen);

/* Robust estimation of a 2D transformation from matches (P5). The
 * estimation needs no device and no context: it is plain arithmetic on
 * the points, the same code the addon's per-tile and per-region fits
 * run (models.c, robust.c, maxflow.c). */

/* The transformations, mapped to reference coordinates. */
enum matchcl_model {
    MATCHCL_SIMILARITY = 0, /* rotation, scale, shift: 4 parameters */
    MATCHCL_AFFINE,         /* 6 parameters */
    MATCHCL_HOMOGRAPHY,     /* 8 parameters (normalized DLT) */
    MATCHCL_POLY2,          /* polynomial of order 2: 12 parameters */
    MATCHCL_POLY3,          /* polynomial of order 3: 20 parameters */
    MATCHCL_NMODELS
};

/* The estimators, by the names the addon's estimator= option uses. */
enum matchcl_method {
    MATCHCL_RANSAC = 0, /* uniform samples, inlier count, least squares */
    MATCHCL_MAGSAC,     /* MAGSAC++: noise scale marginalized, weighted */
    MATCHCL_GCRANSAC,   /* graph-cut RANSAC: spatially coherent labels */
    MATCHCL_SUPERANSAC, /* PROSAC + MAGSAC++ + graph cut (the addon's
                           default) */
    MATCHCL_NMETHODS
};

/* Name of a model or method ("similarity", ..., "superansac"), and the
 * type or method of a name, -1 if unknown. */
MATCHCL_EXPORT const char *matchcl_model_name(enum matchcl_model model);
MATCHCL_EXPORT int matchcl_model_parse(const char *name);
MATCHCL_EXPORT const char *matchcl_method_name(enum matchcl_method method);
MATCHCL_EXPORT int matchcl_method_parse(const char *name);

/* A fitted transformation, mapping (x, y) of the image to (X, Y) of
 * the reference. Points are normalized before the fit (centre and mean
 * distance of the points that took part, per side); the coefficients
 * act on the normalized coordinates:
 *
 * - similarity: X = c0 x - c1 y + c2, Y = c1 x + c0 y + c3;
 * - affine: X = c0 + c1 x + c2 y, Y = c3 + c4 x + c5 y;
 * - homography: the 3 x 3 matrix c, row major, up to scale;
 * - poly2, poly3: the polynomial terms 1, x, y, x2, xy, y2 (, x3,
 *   x2 y, x y2, y3) per axis, the X terms in c[0 ..], the Y terms
 *   after them.
 *
 * sn holds the normalization of (x, y) (centre x, centre y, scale) and
 * rn that of (X, Y). Callers usually want matchcl_model_apply() and
 * matchcl_model_plausible() rather than the coefficients; the inverse
 * of a matchcl_estimate applies through the same call. */
struct matchcl_transform {
    enum matchcl_model type;
    double sn[3];
    double rn[3];
    double c[20];
};

/* Options of matchcl_estimate. matchcl_estimate_options_default sets
 * the addon's defaults for a standalone fit (affine, superansac);
 * threshold has no default -- the addon's is 3 cells of its region,
 * which only the caller knows (it must be positive). */
struct matchcl_estimate_options {
    enum matchcl_model model;
    enum matchcl_method method;
    double threshold;  /* largest inlier residual, data units */
    double confidence; /* of finding an all-inlier sample (0.99) */
    int min_iters;     /* iteration bounds (50, 5000) */
    int max_iters;
    double spacing;          /* independent inliers per cell (0: off) */
    double scale_bound;      /* model plausibility (2: scale 0.5 .. 2) */
    double gc_lambda;        /* graph cut: coherence weight (0.1) */
    double gc_radius;        /* graph cut: neighbourhood (20) */
    int gc_neighbours;       /* graph cut: neighbours per match (8) */
    unsigned long long seed; /* of the sampling (fixed by default) */
};

MATCHCL_EXPORT void
matchcl_estimate_options_default(struct matchcl_estimate_options *o);

/* The result of matchcl_estimate: the fitted model, its inverse where
 * one exists (similarity, affine, homography), and, per input point,
 * the inlier flag, the residual to the model in data units, the fit
 * weight (0 .. 1: the MAGSAC++ weight for the MAGSAC methods, 1 or 0
 * for the others) and the leave-one-out residual for the linear
 * models. The arrays belong to the estimate and are freed by
 * matchcl_estimate_free(); when ok is 0 no model was found, every
 * point is an outlier, the residuals are infinite and the weights
 * zero. loo is NULL when no model was found, when the model is not
 * linear (the homography), or when the leave-one-out fit fails; it
 * holds the residual of each inlier to the model fitted without it
 * (unweighted, as the addon's RMS does), NAN for the outliers. */
struct matchcl_estimate {
    struct matchcl_transform model;   /* the fit; meaningful when ok */
    struct matchcl_transform inverse; /* the inverse map, when has_inverse */
    int has_inverse;
    int ok;                /* a plausible model was fitted */
    int iters;             /* hypotheses drawn */
    int n;                 /* input points */
    int ninliers;          /* points labelled inliers */
    unsigned char *inlier; /* n */
    double *residual;      /* n, data units */
    double *weight;        /* n, 0 .. 1 */
    double *loo;           /* n, or NULL */
};

/* Fit a model to the n points pts (x, y, X, Y each, all finite) with
 * the method's robust estimation. cost, when given, ranks the points
 * for PROSAC (lower is better; the matchers' costs do). NULL options
 * take the defaults. A fit that finds no plausible model is a result,
 * not an error: the call returns MATCHCL_OK with est->ok = 0. Returns
 * MATCHCL_OK or a MATCHCL_E* code, the message in err. The estimate is
 * freed by matchcl_estimate_free(). */
MATCHCL_EXPORT int matchcl_estimate(const double *pts, int n, const float *cost,
                                    const struct matchcl_estimate_options *opts,
                                    struct matchcl_estimate **est, char *err,
                                    size_t errlen);

MATCHCL_EXPORT void matchcl_estimate_free(struct matchcl_estimate *est);

/* Map (x, y) through a model (matchcl_model_apply also maps back
 * through a matchcl_estimate's inverse). MATCHCL_OK, or MATCHCL_EINVAL
 * for a NULL or malformed model. */
MATCHCL_EXPORT int matchcl_model_apply(const struct matchcl_transform *m,
                                       double x, double y, double *X,
                                       double *Y);

/* Whether the model is plausible at (x, y) for images already roughly
 * aligned: its Jacobian there preserves orientation and its singular
 * values lie within [1 / bound, bound]. 1 when plausible, 0 otherwise
 * (including a NULL or malformed model). */
MATCHCL_EXPORT int matchcl_model_plausible(const struct matchcl_transform *m,
                                           double x, double y, double bound);

/* ---- Contexts and devices (P6) ------------------------------------- */

/* The device class to run on. MATCHCL_PROFILE_AUTO lets the runtime
 * take the first device whose kernels build, GPUs first; the others
 * force a class, and a forced class that cannot run fails loudly (there
 * is no silent fallback). */
enum matchcl_profile {
    MATCHCL_PROFILE_AUTO = 0,
    MATCHCL_PROFILE_CPU,  /* host-memory device (PoCL) */
    MATCHCL_PROFILE_IGPU, /* GPU sharing host memory: mapped transfers */
    MATCHCL_PROFILE_DGPU, /* GPU with its own memory on an internal link */
    MATCHCL_PROFILE_EGPU, /* GPU behind a slow link: pinned staging */
    MATCHCL_PROFILE_MAX   /* invalid; the parse functions never return it */
};

/* Weight storage. MATCHCL_FP32 keeps every weight in single precision;
 * MATCHCL_FP16 stores the GEMM weight matrices as IEEE half (about half
 * the weight memory and bandwidth; the arithmetic stays single). */
enum matchcl_precision { MATCHCL_FP32 = 0, MATCHCL_FP16 = 1 };

/* Options of matchcl_ctx_create. Fill with matchcl_ctx_options_default
 * and change what is needed; a NULL argument takes every default. */
struct matchcl_ctx_options {
    /* "auto" (GPUs first, then any device), "gpu" or "cpu" (NULL:
     * "auto"). Also read from $MATCHCL_DEVICE when NULL. */
    const char *device;
    /* Case-insensitive substring of the platform name or vendor, to
     * stay on one OpenCL platform ("Intel", "PoCL", "rusticl"); NULL:
     * any platform. */
    const char *platform;
    enum matchcl_profile profile;
    enum matchcl_precision precision;
    /* 0 silent, 1 messages and warnings, 2 detail, 3 debugging (the
     * default 1), when no log callback is given. */
    int verbose;
    /* Progress of the long calls (matcher load, match, dense): one
     * rising fraction 0..1 with the stage name. NULL: the MetaMonitor
     * slot of the metamonitor option, or nothing. */
    matchcl_progress_fn progress;
    void *progress_user;
    /* Messages: level 0 warning, 1 message, 2 detail, 3 debugging.
     * NULL: stderr according to verbose. */
    matchcl_log_fn log;
    void *log_user;
    /* 1 (the default): with no progress callback, the context writes a
     * MetaMonitor slot (https://github.com/YannChemin/MetaMonitor) while
     * it runs. Best effort: no spool, no slot, no failure. */
    int metamonitor;
};

MATCHCL_EXPORT void matchcl_ctx_options_default(struct matchcl_ctx_options *o);

/* A session on one device: the OpenCL backend and its kernel cache, the
 * callbacks and the MetaMonitor slot. Two contexts in one process each
 * hold their own device. NULL options take the defaults. Returns the
 * context, or NULL with the message in err (no device, a forced profile
 * or precision=fp16 that cannot run, kernels that do not build). */
MATCHCL_EXPORT struct matchcl_ctx *
matchcl_ctx_create(const struct matchcl_ctx_options *opts, char *err,
                   size_t errlen);

MATCHCL_EXPORT void matchcl_ctx_destroy(struct matchcl_ctx *ctx);

/* The device of a context: its name, its platform, the profile it runs
 * at and why that profile was chosen. */
MATCHCL_EXPORT const char *
matchcl_ctx_device_name(const struct matchcl_ctx *ctx);
MATCHCL_EXPORT const char *
matchcl_ctx_platform_name(const struct matchcl_ctx *ctx);
MATCHCL_EXPORT enum matchcl_profile
matchcl_ctx_profile(const struct matchcl_ctx *ctx);
MATCHCL_EXPORT const char *
matchcl_ctx_profile_reason(const struct matchcl_ctx *ctx);

/* Name of a profile ("auto", "cpu", "igpu", "dgpu", "egpu"), and the
 * profile of a name, -1 if unknown. */
MATCHCL_EXPORT const char *matchcl_profile_name(enum matchcl_profile p);
MATCHCL_EXPORT int matchcl_profile_parse(const char *s);
/* "fp32" and "fp16" (case-insensitive) give MATCHCL_FP32 / MATCHCL_FP16,
 * -1 if unknown; matchcl_precision_name gives the name back. */
MATCHCL_EXPORT int matchcl_precision_parse(const char *s);
MATCHCL_EXPORT const char *matchcl_precision_name(int precision);

/* One OpenCL device, as matchcl_list_devices reports it. */
struct matchcl_device {
    char name[128];     /* CL_DEVICE_NAME */
    char platform[128]; /* the platform it belongs to */
    int is_gpu;         /* a GPU or an accelerator (not a CPU device) */
};

/* Fill out[0 .. n-1], at most max of them, with the devices the OpenCL
 * runtime sees (no device is probed further: listing never builds the
 * kernels). Returns the number filled, 0 when no OpenCL platform is
 * installed, or a MATCHCL_E* code. */
MATCHCL_EXPORT int matchcl_list_devices(struct matchcl_device *out, int max,
                                        char *err, size_t errlen);

/* The central weights folder: $MATCHCL_MODELS when set, else
 * $HOME/models (the lookup of matchcl_weights_status). */
MATCHCL_EXPORT void matchcl_default_models_dir(char *buf, size_t len);

/* ---- Images (P6) ---------------------------------------------------- */

/* The element type of a caller buffer. */
enum matchcl_dtype {
    MATCHCL_F32 = 0, /* float, already 0..1 */
    MATCHCL_U8,      /* unsigned char, divided by 255 */
    MATCHCL_U16      /* unsigned short, divided by 65535 */
};

/* One image for the run calls: rows x cols cells of bands (1 or 3)
 * floats in 0..1, pixel-interleaved (cell (row, col) band b at
 * data[row * stride + col * bands + b]), with the validity of the cells
 * (rows * cols bytes, 0 where there is no data; NULL: every cell is
 * valid). The run calls need both images the same size; a 1-band image
 * stands for grey and is replicated to R = G = B at tile preparation. */
struct matchcl_image {
    int rows, cols, bands;
    size_t stride; /* elements between rows, at least cols * bands */
    float *data;
    const unsigned char *valid; /* referenced, not owned */
    int owned;                  /* 1: matchcl_image_free() releases data */
};

/* Take data as an image of the given type. With MATCHCL_F32 and a
 * stride of at least cols * bands elements the buffer is referenced,
 * not copied (owned stays 0: the caller keeps data and valid alive for
 * as long as the image is used); MATCHCL_U8 and MATCHCL_U16 are
 * converted into a buffer the image owns (data then points at it).
 * Returns MATCHCL_OK or MATCHCL_EINVAL / MATCHCL_ENOMEM. */
MATCHCL_EXPORT int matchcl_image_from_array(const void *data,
                                            enum matchcl_dtype dtype, int bands,
                                            int rows, int cols, size_t stride,
                                            const unsigned char *valid,
                                            struct matchcl_image *img,
                                            char *err, size_t errlen);

/* Release what matchcl_image_from_array converted (owned images). */
MATCHCL_EXPORT void matchcl_image_free(struct matchcl_image *img);

/* ---- Matchers (P6) --------------------------------------------------- */

/* A loaded matcher: the weights of one of enum matchcl_matcher on the
 * device of a context. Opaque; freed by matchcl_matcher_free().
 * (The tag carries the _s suffix: enum matchcl_matcher and struct tags
 * share one namespace in C.) */
typedef struct matchcl_matcher_s matchcl_matcher;

/* Options of matchcl_matcher_load; the defaults are the addon's. */
struct matchcl_matcher_options {
    /* Roma family: the least certainty a sampled match carries (0:
     * 0.5, the addon's default). */
    float min_cert;
    /* DISK: keypoints per image and tile (0: 2048). */
    int features;
    /* DISK: heatmap score threshold (0: 0, the addon's default). */
    float threshold;
    /* DISK's AdaLAM filtering, the addon's area_ratio=,
     * search_expansion=, ransac_iters=, min_inliers=,
     * min_confidence= and -m: 0 takes each default (kornia's, with
     * the repository's overrides); force_seed_mnn is 0 or 1. The
     * other matchers ignore them. */
    double area_ratio;
    double search_expansion;
    int ransac_iters;
    int min_inliers;
    double min_confidence;
    int force_seed_mnn;
    /* Per-file weights paths: one entry per weight file of the
     * matcher, in the order matchcl_weights_count() and
     * matchcl_weights_status() report them (roma_v2ref:
     * roma_outdoor.pth, dinov2_vitl14_pretrain.pth,
     * romav2_refiners.pt; roma: the first two; matchanything_roma:
     * matchanything_roma.ckpt, dinov2_vitl14_pretrain.pth; the
     * others one file). NULL entries (or a NULL array) resolve that
     * file as usual ($MATCHCL_MODELS, then the matcher's variable,
     * then $HOME/models); a given path is loaded from there, and
     * matchcl_download() downloads a missing file to it. The addon
     * runs with this: its checkpoint= and weights_dir= options fix
     * the paths. */
    const char *const *paths;
};

MATCHCL_EXPORT void
matchcl_matcher_options_default(struct matchcl_matcher_options *o);

/* What a matcher gives (matchcl_matcher_info). */
struct matchcl_matcher_info {
    const char *name; /* "roma_v2ref", ... */
    int dense;        /* gives a dense field (matchcl_dense) */
    int has_sd;       /* the field carries a predicted standard deviation */
    int cycle;        /* matches carry a forward-backward cycle error */
    int multiple;     /* tile sides are multiples of this */
};

/* Load the weights of a matcher onto the device of ctx: the files are
 * resolved (matchcl_weights_status says where they are, or
 * opts->paths fixes them), opened, uploaded and closed again; the
 * matcher holds no file afterwards. A missing file is MATCHCL_ENOENT
 * (the message says to fetch it), a missing opt-in file
 * MATCHCL_EOPTIN. Returns MATCHCL_OK or a MATCHCL_E* code with the
 * message in err.
 *
 * The first run on a matcher fixes its tile geometry (the work buffers
 * are allocated once, as in the addon): a later run with another tile
 * size fails with a message saying to load the matcher again. */
MATCHCL_EXPORT int
matchcl_matcher_load(struct matchcl_ctx *ctx, enum matchcl_matcher kind,
                     const struct matchcl_matcher_options *opts,
                     matchcl_matcher **matcher, char *err, size_t errlen);

MATCHCL_EXPORT void matchcl_matcher_free(matchcl_matcher *matcher);

/* Fill info from a matcher. Returns MATCHCL_OK or MATCHCL_EINVAL. */
MATCHCL_EXPORT int matchcl_matcher_info(matchcl_matcher *matcher,
                                        struct matchcl_matcher_info *info,
                                        char *err, size_t errlen);

/* ---- Runs (P6) ------------------------------------------------------- */

/* Options of matchcl_match and matchcl_dense; the defaults tile at
 * 1024 cells with no overlap and keep every match. A and B must be the
 * same size (the tile loop assumes it).
 *
 * tile and overlap are the addon's tile_size= and tile_overlap=; the
 * matcher rounds tile up to its multiple. certainty keeps the matches
 * of at least that certainty (cost <= 1 - certainty; 0: keep all). num
 * samples that many matches from the rest by certainty (mc_sample, the
 * addon's and RoMa's sampling; 0: keep all). seed fixes the sample.
 * max_cycle drops the matches whose forward-backward cycle error
 * exceeds it, in cells (0: off; only the Roma family computes one, and
 * it also switches the reverse warp on). window keeps the matches whose
 * shift lies within that many cells on either axis (0: the whole of B;
 * a coarse pass narrows the search, as geovision does). dedup_radius is
 * the radius within which two matches of different tiles are taken to
 * be the same scene point and merged, the one deeper inside its tile
 * winning (0: the default, max(2, overlap / 8), off without overlap).
 *
 * There is no coarse resolution or upsample option here: the coarse
 * grid is baked into the matchers (RoMa's anchor grid and the DINOv2
 * input are fixed at 560 cells), and the fine pass runs at the tile
 * size -- tile is the upsample knob. */
struct matchcl_match_options {
    int tile;
    int overlap;
    double certainty;
    int num;
    unsigned long long seed;
    double max_cycle;
    int window;
    int dedup_radius;
};

MATCHCL_EXPORT void
matchcl_match_options_default(struct matchcl_match_options *o);

/* The matches of a run, in cells of the two images: (x1, y1) in A (the
 * image to co-register), (x2, y2) in B (the reference), cost (lower is
 * better), and the predicted standard deviation and the cycle error in
 * cells where the matcher gives them (NULL otherwise). The positions
 * are doubles: the matchers interpolate the reference positions to a
 * fraction of a cell, and callers that carry them on (control points,
 * residuals) must not lose those bits. The arrays are contiguous and
 * owned by the matches. */
struct matchcl_matches {
    int n;
    double *x1, *y1;
    double *x2, *y2;
    float *cost;
    float *sd;
    float *cycle;
};

/* Match A onto B with a matcher, tile by tile (tiles_run merges the
 * duplicates the overlaps produce), then filter (certainty, max_cycle,
 * window) and sample (num). Returns MATCHCL_OK or a MATCHCL_E* code
 * with the message in err; the matches are freed by
 * matchcl_matches_free(). */
MATCHCL_EXPORT int matchcl_match(matchcl_matcher *matcher,
                                 const struct matchcl_image *A,
                                 const struct matchcl_image *B,
                                 const struct matchcl_match_options *opts,
                                 struct matchcl_matches **matches, char *err,
                                 size_t errlen);

MATCHCL_EXPORT void matchcl_matches_free(struct matchcl_matches *matches);

/* ---- Search (P13) ------------------------------------------------------ */

/* Options of matchcl_search. The match options are those of one
 * window: certainty scores the windows and filters their matches, num
 * samples the merged result, seed fixes the sample, max_cycle and
 * window filter, and dedup_radius merges the matches the neighbouring
 * windows give twice (0: the default, 2 cells; negative: keep every
 * match). tile and overlap do not apply: the window is the tile, the
 * query's own size rounded up to the matcher's multiple.
 *
 * stride is the window step in cells, per axis; 0 steps by the query's
 * own size (the windows cover B without overlap, and the last window
 * of a row or column shifts back to B's edge, keeping its full size,
 * as tiles_rect does). keep_score keeps the windows scoring at least
 * that fraction of the best window — a window scores by how many of
 * its matches carry at least the certainty= certainty, 0.5 when
 * certainty= is 0; 0 takes the default, 0.5.
 *
 * The cost is the matcher's: every window is one full run, and the
 * Roma family runs at a fixed price whatever the window size (its
 * DINOv2 coarse pass is 560 x 560 cells). Narrow B — crop it to where
 * the query can be — or raise stride= before searching a large
 * reference. */
struct matchcl_search_options {
    struct matchcl_match_options match;
    int stride;
    double keep_score;
};

MATCHCL_EXPORT void
matchcl_search_options_default(struct matchcl_search_options *o);

/* Search A inside B: A (the query) no larger than B (the reference) on
 * both sides. A window of A's size slides over B (stride= apart, the
 * last window of a row or column shifted back to B's edge), every
 * window is matched cell for cell as matchcl_match() matches two images
 * of one size, the windows scoring at least keep_score x the best are
 * kept, and their matches merge into B's whole-image cells: (x1, y1)
 * in A, (x2, y2) in B, the duplicates of the neighbouring windows
 * merged at dedup_radius= cells — the lower cost wins, ties to the
 * better-scoring window — and the result filtered (certainty,
 * max_cycle, window) and sampled (num) as matchcl_match() does.
 *
 * window= compares the whole-image shift x2 - x1, which for a search
 * includes the window's own offset: give it only when the caller knows
 * roughly where A sits in B.
 *
 * A of the same size as B degenerates to the single window; use
 * matchcl_match() for two images of one size. Every matcher works, the
 * window loop sitting above it; a matcher keeps its first run's
 * geometry, and the window size is the query's: load the matcher again
 * for another query size.
 *
 * Returns MATCHCL_OK or a MATCHCL_E* code with the message in err; the
 * matches are freed by matchcl_matches_free(). */
MATCHCL_EXPORT int matchcl_search(matchcl_matcher *matcher,
                                  const struct matchcl_image *A,
                                  const struct matchcl_image *B,
                                  const struct matchcl_search_options *opts,
                                  struct matchcl_matches **matches, char *err,
                                  size_t errlen);


/* The dense shift field of a run: for every cell of A (rows x cols,
 * row-major), the shift to B in cells (dx along the columns, dy along
 * the rows; the images' own orientation, no north-up flip -- the
 * command's GeoTIFF writer does that), its certainty in 0..1, and the
 * predicted standard deviation in cells where the matcher gives one
 * (NULL otherwise). Cells with no match carry a NAN shift and a 0
 * certainty. Only the Roma family gives a dense field; matchcl_dense
 * on another matcher is MATCHCL_EINVAL. */
struct matchcl_field {
    int rows, cols;
    float *dx, *dy, *cert;
    float *sd;
};

/* Dense-match A onto B: the same tile loop, the tiles blended in their
 * overlaps with the addon's ramp weights (certainty-weighted means).
 * Returns MATCHCL_OK or a MATCHCL_E* code; the field is freed by
 * matchcl_field_free(). */
MATCHCL_EXPORT int matchcl_dense(matchcl_matcher *matcher,
                                 const struct matchcl_image *A,
                                 const struct matchcl_image *B,
                                 const struct matchcl_match_options *opts,
                                 struct matchcl_field **field, char *err,
                                 size_t errlen);

MATCHCL_EXPORT void matchcl_field_free(struct matchcl_field *field);

/* Match A onto B and give the run's raw dense field in one device
 * pass: the same matches as matchcl_match() (the same filters; num=
 * is not applied here, 0 keeps every match), and, for the Roma
 * family, the matcher's own field of the run's single tile -- for
 * every cell of A, the shift to B in cells (dx[y * cols + x]), its
 * certainty, and the predicted standard deviation where the matcher
 * gives one (NULL otherwise); cells with no match carry a NAN shift
 * and a 0 certainty. The run must be a single tile (overlap=0 and
 * both images within tile=); a multi-tile run is MATCHCL_EINVAL, and
 * a matcher that gives no dense field leaves *field NULL with the
 * matches standing. The addon runs with this, tile by tile: it blends
 * the tiles and writes the rasters itself, and a separate
 * matchcl_dense() call would run the device stage twice. */
MATCHCL_EXPORT int matchcl_match_dense(matchcl_matcher *matcher,
                                       const struct matchcl_image *A,
                                       const struct matchcl_image *B,
                                       const struct matchcl_match_options *opts,
                                       struct matchcl_matches **matches,
                                       struct matchcl_field **field, char *err,
                                       size_t errlen);

/* matchcl_estimate over the matches of a run: the points (x1, y1, x2,
 * y2) map A onto B, the costs rank them for PROSAC. A fit that finds no
 * plausible model is a result (MATCHCL_OK, est->ok = 0). */
MATCHCL_EXPORT int
matchcl_estimate_matches(const struct matchcl_matches *matches,
                         const struct matchcl_estimate_options *opts,
                         struct matchcl_estimate **est, char *err,
                         size_t errlen);

/* ---- Writers (P6) ---------------------------------------------------- */

/* The matches as JSON: {"n": n, "x1": [...], "y1": [...], "x2": [...],
 * "y2": [...], "cost": [...]}, plus "sd" and "cycle" when the matcher
 * gave them. The command's dense GeoTIFF writer lives in the command
 * (it needs GDAL); the library writes JSON and NPZ only. */
MATCHCL_EXPORT int matchcl_write_json(const struct matchcl_matches *matches,
                                      const char *path, char *err,
                                      size_t errlen);

/* The matches as a NumPy archive (stored entries, one .npy per array:
 * x1, y1, x2, y2, cost, and sd and cycle when present), readable by
 * numpy.load(). */
MATCHCL_EXPORT int matchcl_write_npz(const struct matchcl_matches *matches,
                                     const char *path, char *err,
                                     size_t errlen);

#if defined(__cplusplus)
}
#endif

#endif /* MATCHCL_H */