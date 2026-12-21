/* SPDX-License-Identifier: Unlicense */

/* The public robust estimation (P5, TODO.md): matchcl_estimate over
 * the addon's estimation core (models.c, robust.c, maxflow.c), with
 * the addon's defaults, plus the model calls. No device, no context:
 * the fit is plain arithmetic on the points, and every call that can
 * fail reports through its error buffer like the other public entry
 * points. A fit that finds no plausible model is a result
 * (MATCHCL_OK, est->ok = 0), not an error. */

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include <matchcl.h>

#include "internal.h"
#include "log.h"
#include "models.h"
#include "robust.h"

/* The names and the parse of the public enums, over the core's. */

const char *matchcl_model_name(enum matchcl_model model)
{
    if (model < MATCHCL_SIMILARITY || model >= MATCHCL_NMODELS)
        return NULL;
    return model_name((enum model_type)model);
}

int matchcl_model_parse(const char *name)
{
    int t;

    if (!name)
        return -1;
    t = model_parse(name);
    return t < 0 || t >= MATCHCL_NMODELS ? -1 : t;
}

const char *matchcl_method_name(enum matchcl_method method)
{
    if (method < MATCHCL_RANSAC || method >= MATCHCL_NMETHODS)
        return NULL;
    return robust_name((enum robust_kind)(method + 1));
}

int matchcl_method_parse(const char *name)
{
    int k;

    if (!name)
        return -1;
    k = robust_parse(name);
    return k <= ROBUST_NONE || k >= ROBUST_NKINDS ? -1 : k - 1;
}

/* The addon's standalone defaults (its estimator= and tile_model=
 * answers). The threshold has no default here: the addon's is 3 cells
 * of its region, which only the caller knows. */
void matchcl_estimate_options_default(struct matchcl_estimate_options *o)
{
    struct robust_config c;

    robust_defaults(&c, ROBUST_SUPERANSAC, MODEL_AFFINE, 1.0);
    o->model = MATCHCL_AFFINE;
    o->method = MATCHCL_SUPERANSAC;
    o->threshold = 0; /* the caller sets it */
    o->confidence = c.confidence;
    o->min_iters = c.min_iters;
    o->max_iters = c.max_iters;
    o->spacing = c.spacing;
    o->scale_bound = c.scale_bound;
    o->gc_lambda = c.gc_lambda;
    o->gc_radius = c.gc_radius;
    o->gc_neighbours = c.gc_neighbours;
    o->seed = c.seed;
}

/* A context that says nothing: the fit reports through its estimate,
 * and P6 gives the logging calls a context of their own. */
static struct matchcl_ctx quiet_ctx = {.verbose = 0};

/* The message of a fatal error a call unwound from, kept outside the
 * frame's locals (which setjmp() rules restrict). */
static _Thread_local char eerr[2048];

static void set_err(char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;

    if (err && errlen) {
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
}

static int bad_opts(const struct matchcl_estimate_options *o, char *err,
                    size_t errlen)
{
    if (o->model < MATCHCL_SIMILARITY || o->model >= MATCHCL_NMODELS) {
        set_err(err, errlen, "model= is not a model");
        return 1;
    }
    if (o->method < MATCHCL_RANSAC || o->method >= MATCHCL_NMETHODS) {
        set_err(err, errlen, "method= is not an estimation method");
        return 1;
    }
    if (!isfinite(o->threshold) || !(o->threshold > 0)) {
        set_err(err, errlen,
                "threshold= must be positive, in data units (the addon "
                "defaults to 3 cells of its region)");
        return 1;
    }
    if (!isfinite(o->confidence) || !(o->confidence > 0) || o->confidence > 1) {
        set_err(err, errlen, "confidence= must lie in 0..1");
        return 1;
    }
    if (o->min_iters < 0 || o->max_iters <= 0 || o->min_iters > o->max_iters) {
        set_err(err, errlen, "iteration bounds: 0 <= min_iters <= max_iters");
        return 1;
    }
    if (!isfinite(o->spacing) || o->spacing < 0) {
        set_err(err, errlen, "spacing= must not be negative (0: off)");
        return 1;
    }
    if (!isfinite(o->scale_bound) || !(o->scale_bound >= 1)) {
        set_err(err, errlen, "scale_bound= must be at least 1");
        return 1;
    }
    if (!isfinite(o->gc_lambda) || o->gc_lambda < 0) {
        set_err(err, errlen, "gc_lambda= must not be negative");
        return 1;
    }
    if (!isfinite(o->gc_radius) || !(o->gc_radius > 0)) {
        set_err(err, errlen, "gc_radius= must be positive");
        return 1;
    }
    if (o->gc_neighbours <= 0) {
        set_err(err, errlen, "gc_neighbours= must be positive");
        return 1;
    }
    return 0;
}

MATCHCL_EXPORT int matchcl_estimate(const double *pts, int n, const float *cost,
                                    const struct matchcl_estimate_options *opts,
                                    struct matchcl_estimate **est, char *err,
                                    size_t errlen)
{
    struct matchcl_frame fr;
    struct robust_config cfg;
    struct robust_result r;
    struct matchcl_estimate *volatile e = NULL;
    struct matchcl_estimate_options def;
    const struct matchcl_estimate_options *o = opts ? opts : &def;
    int model;
    int i, k, j;

    if (!est)
        return MATCHCL_EINVAL;
    *est = NULL;
    if (n < 0 || (n > 0 && !pts)) {
        set_err(err, errlen,
                "n must not be negative and pts must not be "
                "NULL");
        return MATCHCL_EINVAL;
    }
    matchcl_estimate_options_default(&def);
    if (bad_opts(o, err, errlen))
        return MATCHCL_EINVAL;
    for (i = 0; i < n; i++)
        for (k = 0; k < 4; k++)
            if (!isfinite(pts[4 * (size_t)i + k])) {
                set_err(err, errlen,
                        "point %d of %d is not finite (filter the points "
                        "before fitting)",
                        i, n);
                return MATCHCL_EINVAL;
            }
    if (cost)
        for (i = 0; i < n; i++)
            if (!isfinite(cost[i])) {
                set_err(err, errlen, "cost of point %d of %d is not finite", i,
                        n);
                return MATCHCL_EINVAL;
            }

    /* The settings, copied out of the caller's options before the
     * frame goes in: the fit below reads only cfg and model, so a
     * fatal error unwinding cannot leave them indeterminate. */
    robust_defaults(&cfg, (enum robust_kind)(o->method + 1),
                    (enum model_type)o->model, o->threshold);
    cfg.confidence = o->confidence;
    cfg.min_iters = o->min_iters;
    cfg.max_iters = o->max_iters;
    cfg.spacing = o->spacing;
    cfg.scale_bound = o->scale_bound;
    cfg.gc_lambda = o->gc_lambda;
    cfg.gc_radius = o->gc_radius;
    cfg.gc_neighbours = o->gc_neighbours;
    cfg.seed = o->seed;
    model = o->model;

    mc_enter(&fr, &quiet_ctx, eerr, sizeof(eerr));
    if (setjmp(fr.jb)) {
        matchcl_estimate_free(e);
        if (err && errlen)
            snprintf(err, errlen, "%s", eerr);
        mc_leave(&fr);
        return MATCHCL_ENOMEM;
    }
    e = mc_calloc(1, sizeof(*e));
    e->n = n;
    e->inlier = mc_calloc((size_t)n + 1, sizeof(*e->inlier));
    e->residual = mc_calloc((size_t)n + 1, sizeof(*e->residual));
    e->weight = mc_calloc((size_t)n + 1, sizeof(*e->weight));

    robust_fit(pts, n, cost, &cfg, &r, e->residual, e->weight, e->inlier);
    e->ok = r.ok;
    e->iters = r.iters;
    e->model.type = model;
    if (r.ok) {
        double *volatile in = NULL, *volatile loo = NULL;

        memcpy(e->model.sn, r.model.sn, sizeof(r.model.sn));
        memcpy(e->model.rn, r.model.rn, sizeof(r.model.rn));
        memcpy(e->model.c, r.model.c, sizeof(r.model.c));
        {
            struct model inv;

            e->has_inverse = model_inverse(&inv, &r.model);
            if (e->has_inverse) {
                e->inverse.type = model;
                memcpy(e->inverse.sn, inv.sn, sizeof(inv.sn));
                memcpy(e->inverse.rn, inv.rn, sizeof(inv.rn));
                memcpy(e->inverse.c, inv.c, sizeof(inv.c));
            }
        }
        for (i = 0, k = 0; i < n; i++)
            k += e->inlier[i] != 0;
        e->ninliers = k;
        if (k && model != MATCHCL_HOMOGRAPHY) {
            /* The leave-one-out residuals of the addon's RMS: an
             * unweighted fit of the inliers, each inlier's distance to
             * the fit without it (model_loo, through the hat matrix).
             * NULL when that fit fails, as the addon's RMS goes NAN. */
            in = mc_malloc((size_t)(4 * k + 1) * sizeof(*in));
            for (i = 0, j = 0; i < n; i++)
                if (e->inlier[i])
                    memcpy(in + 4 * (size_t)j++, pts + 4 * (size_t)i,
                           4 * sizeof(*in));
            loo = mc_calloc((size_t)k + 1, sizeof(*loo));
            if (model_loo((enum model_type)model, in, NULL, k, NULL, loo)) {
                e->loo = mc_calloc((size_t)n + 1, sizeof(*e->loo));
                for (i = 0, j = 0; i < n; i++) {
                    if (e->inlier[i])
                        e->loo[i] = loo[j++];
                    else
                        e->loo[i] = NAN;
                }
            }
            mc_free(loo);
        }
        mc_free(in);
    }
    else {
        /* robust_fit leaves the residuals infinite and the weights
         * zero; the inliers are none. */
        for (i = 0; i < n; i++) {
            e->residual[i] = INFINITY;
            e->weight[i] = 0;
            e->inlier[i] = 0;
        }
    }
    mc_leave(&fr);
    *est = e;
    return MATCHCL_OK;
}

MATCHCL_EXPORT void matchcl_estimate_free(struct matchcl_estimate *est)
{
    if (!est)
        return;
    mc_free(est->inlier);
    mc_free(est->residual);
    mc_free(est->weight);
    mc_free(est->loo);
    mc_free(est);
}

MATCHCL_EXPORT int
matchcl_estimate_matches(const struct matchcl_matches *matches,
                         const struct matchcl_estimate_options *opts,
                         struct matchcl_estimate **est, char *err,
                         size_t errlen)
{
    double *pts;
    int i, rc;

    if (!matches) {
        set_err(err, errlen, "matches must not be NULL");
        return MATCHCL_EINVAL;
    }
    if (matches->n < 0 ||
        (matches->n > 0 &&
         (!matches->x1 || !matches->y1 || !matches->x2 || !matches->y2 ||
          !matches->cost))) {
        set_err(err, errlen,
                "matches must be whole (n >= 0 and, when n > 0, the "
                "x1, y1, x2, y2 and cost arrays)");
        return MATCHCL_EINVAL;
    }
    /* The point buffer is plain-allocated: a failure here is this
     * call's own MATCHCL_ENOMEM, and the fit below enters its own
     * frame. */
    pts = matches->n
              ? malloc((size_t)matches->n * 4 * sizeof(*pts))
              : NULL;
    if (matches->n && !pts) {
        set_err(err, errlen, "out of memory (%d points)", matches->n);
        return MATCHCL_ENOMEM;
    }
    for (i = 0; i < matches->n; i++) {
        pts[4 * (size_t)i + 0] = matches->x1[i];
        pts[4 * (size_t)i + 1] = matches->y1[i];
        pts[4 * (size_t)i + 2] = matches->x2[i];
        pts[4 * (size_t)i + 3] = matches->y2[i];
    }
    rc = matchcl_estimate(pts, matches->n, matches->cost, opts, est, err,
                          errlen);
    free(pts);
    return rc;
}

/* The public model over the core's: the fields copy across, the core
 * does the arithmetic. */
static int model_copy(struct model *core, const struct matchcl_transform *m)
{
    if (!m || m->type < MATCHCL_SIMILARITY || m->type >= MATCHCL_NMODELS)
        return 0;
    core->type = (enum model_type)m->type;
    memcpy(core->sn, m->sn, sizeof(core->sn));
    memcpy(core->rn, m->rn, sizeof(core->rn));
    memcpy(core->c, m->c, sizeof(core->c));
    return 1;
}

MATCHCL_EXPORT int matchcl_model_apply(const struct matchcl_transform *m,
                                       double x, double y, double *X, double *Y)
{
    struct model core;

    if (!X || !Y || !model_copy(&core, m))
        return MATCHCL_EINVAL;
    model_apply(&core, x, y, X, Y);
    return MATCHCL_OK;
}

MATCHCL_EXPORT int matchcl_model_plausible(const struct matchcl_transform *m,
                                           double x, double y, double bound)
{
    struct model core;

    if (!isfinite(bound) || !(bound >= 1) || !model_copy(&core, m))
        return 0;
    return model_plausible(&core, x, y, bound);
}