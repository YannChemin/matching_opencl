/* SPDX-License-Identifier: Unlicense */

/* libmatchcl: learned image matching with OpenCL -- the matchers of
 * i.coregistration.opencl (RoMa, RoMa v2's refiners, Efficient LoFTR,
 * MatchAnything, DISK + AdaLAM) and their robust estimators, as a
 * library with a C header, a command and a Python module. No PyTorch,
 * CUDA or Python at run time.
 *
 * The API grows phase by phase (TODO.md is the work plan): this header
 * now carries the version pair, the error codes, the callback types,
 * the matcher names, the weight lookup and fetch, and the robust
 * estimation; the context, matcher, image and run calls come with P6. */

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

#if defined(__cplusplus)
}
#endif

#endif /* MATCHCL_H */