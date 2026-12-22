/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The public run calls (P6): matchcl_match and
 *               matchcl_dense over the addon's pipeline -- the tile
 *               loop of tiles.c (the addon's region tiling, matches in
 *               whole-region pixels, the duplicates of the overlaps
 *               merged), the addon's per-match filters (certainty,
 *               cycle error), the certainty sampling of sample.c (the
 *               addon's and RoMa's), and for the dense matchers the
 *               addon's overlap blending (dense.c's ramp weights,
 *               certainty-weighted means) into one whole-image field.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <matchcl.h>

#include "internal.h"
#include "log.h"
#include "mm.h"
#include "progress.h"
#include "sample.h"
#include "tiles.h"

/* The addon's tile_size= default. */
#define MATCHCL_TILE_DEFAULT 1024

void matchcl_match_options_default(struct matchcl_match_options *o)
{
    o->tile = MATCHCL_TILE_DEFAULT;
    o->overlap = 0;
    o->certainty = 0; /* keep every match */
    o->num = 0;       /* keep every match */
    o->seed = 0;      /* the sampler's own fixed seed */
    o->max_cycle = 0; /* no cycle check */
    o->window = 0;    /* the whole of B */
    o->dedup_radius = 0;
}

/* One run in progress: the two images, the tile buffers, the run's
 * matches, and (dense) the tile's field and the whole-image
 * accumulators of the overlap blending. On the heap, so the error
 * branch of setjmp() can read it (log.h's rule). */
struct run_state {
    const struct matchcl_image *A, *B;
    struct matcher *m;
    int overlap;
    float *img1, *img2;     /* 3 x H x W, zero padded */
    unsigned char *v1, *v2; /* the tile's validity, packed h x w */
    int H, W;
    struct match_list ml;         /* the run's matches, in region pixels */
    float *fdx, *fdy, *fce, *fsd; /* the tile's dense field */
    float *sw, *swc, *sx, *sy, *ss;
};

static void set_err(char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;

    if (err && errlen) {
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
}

/* The MetaMonitor slot of a failed run (best effort; nothing without a
 * spool, and nothing when the caller gave its own progress callback). */
static void mm_fail(struct matchcl_ctx *ctx, const char *detail)
{
    if (ctx && ctx->mm.dir[0])
        mm_write(&ctx->mm, "matchcl", 0, detail, "failed", 1);
}

static int bad_options(const struct matchcl_match_options *o, char *err,
                       size_t errlen)
{
    if (o->tile < 0) {
        set_err(err, errlen, "tile= must not be negative (0: %d)",
                MATCHCL_TILE_DEFAULT);
        return 1;
    }
    if (o->overlap < 0) {
        set_err(err, errlen, "overlap= must not be negative");
        return 1;
    }
    if (!(o->certainty >= 0) || o->certainty > 1) {
        set_err(err, errlen, "certainty= must lie in 0..1");
        return 1;
    }
    if (o->num < 0) {
        set_err(err, errlen, "num= must not be negative (0: keep all)");
        return 1;
    }
    if (!(o->max_cycle >= 0)) {
        set_err(err, errlen, "max_cycle= must not be negative (0: off)");
        return 1;
    }
    if (o->window < 0) {
        set_err(err, errlen,
                "window= must not be negative (0: the whole of B)");
        return 1;
    }
    return 0;
}

static int bad_images(const struct matchcl_image *A,
                      const struct matchcl_image *B, char *err, size_t errlen)
{
    if (!A || !B) {
        set_err(err, errlen, "A and B must not be NULL");
        return 1;
    }
    if (!A->data || !B->data) {
        set_err(err, errlen, "A and B need data");
        return 1;
    }
    if (A->rows < 1 || A->cols < 1) {
        set_err(err, errlen, "the images must be at least 1 x 1 cells");
        return 1;
    }
    if (A->bands < 1 || A->bands > 3) {
        set_err(err, errlen, "the images carry 1 or 3 bands");
        return 1;
    }
    if (A->stride < (size_t)A->cols * (size_t)A->bands ||
        B->stride < (size_t)B->cols * (size_t)B->bands) {
        set_err(err, errlen, "stride= must be at least cols * bands");
        return 1;
    }
    if (A->rows != B->rows || A->cols != B->cols) {
        set_err(err, errlen,
                "A and B must be the same size (%d x %d against %d x %d): "
                "the tile loop matches them cell for cell",
                A->rows, A->cols, B->rows, B->cols);
        return 1;
    }
    if (A->bands != B->bands) {
        set_err(err, errlen, "A and B must carry the same number of bands");
        return 1;
    }
    return 0;
}

/* The overlap the tile plan accepts: tiles_plan_init() rounds tile up
 * to the matcher's multiple and refuses an overlap of half a tile or
 * more; checked here so the answer is MATCHCL_EINVAL, not a fatal. */
static int bad_overlap(const struct matchcl_match_options *o, int multiple,
                       char *err, size_t errlen)
{
    int tile = o->tile > 0 ? o->tile : MATCHCL_TILE_DEFAULT;
    int rounded;

    if (multiple < 1)
        multiple = 1;
    rounded = (tile + multiple - 1) / multiple * multiple;
    if (o->overlap >= rounded / 2) {
        set_err(err, errlen,
                "overlap= must lie in 0..%d (tile= %d rounds up to %d)",
                rounded / 2 - 1, tile, rounded);
        return 1;
    }
    return 0;
}

/* One tile of an image into the padded (3, H, W) buffer and its packed
 * h x w validity: the addon's tile_input(), with the 1-band grey
 * replicated to R = G = B. */
static void fill_tile(const struct matchcl_image *img, float *out,
                      unsigned char *valid, int x0, int y0, int w, int h, int H,
                      int W)
{
    size_t plane = (size_t)H * W;
    int x, y, b;

    memset(out, 0, 3 * plane * sizeof(*out));
    memset(valid, 0, (size_t)H * W);
    for (y = 0; y < h; y++) {
        const float *src = img->data + (size_t)(y0 + y) * img->stride;

        for (x = 0; x < w; x++) {
            size_t o = (size_t)y * W + x;

            valid[(size_t)y * w + x] =
                img->valid ? img->valid[(size_t)(y0 + y) * img->cols + x0 + x]
                           : 1;
            for (b = 0; b < 3; b++)
                out[b * plane + o] =
                    src[(size_t)x * img->bands + (img->bands == 1 ? 0 : b)];
        }
    }
}

/* The device stage on one tile: the two images filled into the padded
 * buffers, the stage run, the dumps written. tiles_run owns the run's
 * progress stage (one begin for the whole loop, one part per tile), so
 * the callbacks report nothing of their own. */
static void tile_prepare(struct run_state *rs, struct matcher_tile *mt, int i,
                         int x0, int y0, int w, int h)
{
    struct matcher *m = rs->m;

    fill_tile(rs->A, rs->img1, rs->v1, x0, y0, w, h, rs->H, rs->W);
    fill_tile(rs->B, rs->img2, rs->v2, x0, y0, w, h, rs->H, rs->W);
    mt->img1 = rs->img1;
    mt->img2 = rs->img2;
    mt->valid1 = rs->v1;
    mt->valid2 = rs->v2;
    mt->H = rs->H;
    mt->W = rs->W;
    mt->h = h;
    mt->w = w;
    mt->x0 = x0;
    mt->y0 = y0;
    mt->index = i + 1;
    m->run(m, mt);
    if (m->dump_dir && m->dump)
        m->dump(m, mt, m->dump_dir);
}

static int match_tile_fn(void *user, int i, int x0, int y0, int w, int h,
                         struct match_list *ml)
{
    struct run_state *rs = user;
    struct matcher_tile mt;

    /* ml is the tile's own list: tiles_run shifts what the matcher
     * appended into region pixels, merges the duplicates of the
     * overlaps, and appends what is left to the run's list (rs->ml). */
    tile_prepare(rs, &mt, i, x0, y0, w, h);
    return rs->m->match(rs->m, &mt, ml);
}

/* The geometry the first run fixes: the tile side the matcher rounds to
 * its multiple, and the work buffers of that side (the addon allocates
 * once per run; a second geometry needs a second matcher). */
static void run_alloc(struct matchcl_matcher_s *w, const struct tiles_plan *p,
                      int rows, int cols, int want_cycle)
{
    int multiple = w->m.multiple;
    int H, W;

    H = rows < p->tile ? (rows + multiple - 1) / multiple * multiple : p->tile;
    W = cols < p->tile ? (cols + multiple - 1) / multiple * multiple : p->tile;
    if (!w->H) {
        /* The first run fixes the geometry and allocates the buffers. */
        w->H = H;
        w->W = W;
        w->cycle_buf = want_cycle;
        w->m.cycle = want_cycle;
        w->m.alloc(&w->m, H, W);
        return;
    }
    if (H != w->H || W != w->W)
        mc_fatal(_("matcher <%s> runs at %d x %d cells, fixed by its first "
                   "run; this run needs %d x %d: load the matcher again to "
                   "change the tile size"),
                 w->m.name, w->H, w->W, H, W);
    if (want_cycle && !w->cycle_buf)
        mc_fatal(_("matcher <%s> allocated its buffers without the reverse "
                   "warp (its first run had no max_cycle=): load it again to "
                   "check cycle errors"),
                 w->m.name);
    w->m.cycle = want_cycle; /* per run; the buffers stay the first run's */
}

/* ---- matchcl_match -------------------------------------------------- */

static int survives(const struct match *m,
                    const struct matchcl_match_options *o)
{
    if (o->certainty > 0 && m->cost > 1.0 - (float)o->certainty)
        return 0;
    if (o->max_cycle > 0 && !(m->cycle <= (float)o->max_cycle))
        return 0;
    if (o->window > 0 && (fabs(m->x2 - m->x1) > (double)o->window ||
                          fabs(m->y2 - m->y1) > (double)o->window))
        return 0;
    return 1;
}

int matchcl_match(matchcl_matcher *matcher, const struct matchcl_image *A,
                  const struct matchcl_image *B,
                  const struct matchcl_match_options *opts,
                  struct matchcl_matches **out, char *err, size_t errlen)
{
    struct matchcl_frame fr;
    struct matchcl_matcher_s *w = (struct matchcl_matcher_s *)matcher;
    /* The options, copied out before the frame goes in: the run below
     * reads them after setjmp(), and the caller's structure (or the
     * defaults) may live in clobbered storage. */
    struct matchcl_match_options copt_store;
    const struct matchcl_match_options *o;
    struct matchcl_matches *volatile ms = NULL;
    struct run_state *volatile rs = NULL;
    struct tiles_plan plan;
    struct tiles_opts topts;
    volatile int code = MATCHCL_EINTERNAL;
    int i;
    volatile int keep = 0; /* counted between setjmp() and longjmp() */

    if (!w) {
        set_err(err, errlen, "matcher must not be NULL");
        return MATCHCL_EINVAL;
    }
    if (!out) {
        set_err(err, errlen, "matches must not be NULL");
        return MATCHCL_EINVAL;
    }
    *out = NULL;
    if (bad_images(A, B, err, errlen))
        return MATCHCL_EINVAL;
    matchcl_match_options_default(&copt_store);
    if (opts)
        copt_store = *opts;
    o = &copt_store;
    if (bad_options(o, err, errlen))
        return MATCHCL_EINVAL;
    if (bad_overlap(o, w->m.multiple, err, errlen))
        return MATCHCL_EINVAL;

    rs = calloc(1, sizeof(*rs));
    if (!rs) {
        set_err(err, errlen, "out of memory");
        return MATCHCL_ENOMEM;
    }
    rs->A = A;
    rs->B = B;
    rs->m = &w->m;

    mc_enter(&fr, w->ctx, err, errlen);
    if (setjmp(fr.jb)) {
        matchcl_matches_free(ms);
        if (rs) {
            mc_free(rs->img1);
            mc_free(rs->img2);
            mc_free(rs->v1);
            mc_free(rs->v2);
            mc_free(rs->ml.v);
            free(rs);
        }
        mm_fail(w->ctx, "match");
        progress_reset();
        mc_leave(&fr);
        return code;
    }

    tiles_plan_init(&plan, A->cols, A->rows,
                    o->tile > 0 ? o->tile : MATCHCL_TILE_DEFAULT, o->overlap,
                    w->m.multiple);
    run_alloc(w, &plan, A->rows, A->cols, o->max_cycle > 0);
    rs->H = w->H;
    rs->W = w->W;
    rs->img1 = mc_calloc(3 * (size_t)rs->H * rs->W, sizeof(*rs->img1));
    rs->img2 = mc_calloc(3 * (size_t)rs->H * rs->W, sizeof(*rs->img2));
    rs->v1 = mc_calloc((size_t)rs->H * rs->W, sizeof(*rs->v1));
    rs->v2 = mc_calloc((size_t)rs->H * rs->W, sizeof(*rs->v2));

    progress_reset();
    progress_plan(PG_MATCH, (double)plan.ntiles);
    topts.dedup_radius = o->dedup_radius;
    {
        tiles_run(&plan, &topts, match_tile_fn, rs, &rs->ml);
        for (i = 0; i < rs->ml.n; i++)
            keep += survives(&rs->ml.v[i], o);
        ms = calloc(1, sizeof(*ms));
        if (!ms) {
            code = MATCHCL_ENOMEM;
            mc_fatal("out of memory");
        }
        ms->n = keep;
        if (keep) {
            double *x1 = mc_calloc((size_t)keep, sizeof(*x1));
            double *y1 = mc_calloc((size_t)keep, sizeof(*y1));
            double *x2 = mc_calloc((size_t)keep, sizeof(*x2));
            double *y2 = mc_calloc((size_t)keep, sizeof(*y2));
            float *cost = mc_calloc((size_t)keep, sizeof(*cost));
            float *sd =
                w->m.has_sd ? mc_calloc((size_t)keep, sizeof(*sd)) : NULL;
            float *cycle = o->max_cycle > 0
                               ? mc_calloc((size_t)keep, sizeof(*cycle))
                               : NULL;
            int k = 0;

            for (i = 0; i < rs->ml.n; i++) {
                const struct match *m = &rs->ml.v[i];

                if (!survives(m, o))
                    continue;
                x1[k] = m->x1;
                y1[k] = m->y1;
                x2[k] = m->x2;
                y2[k] = m->y2;
                cost[k] = m->cost;
                if (sd)
                    sd[k] = m->sd;
                if (cycle)
                    cycle[k] = m->cycle;
                k++;
            }
            if (o->num > 0 && keep > o->num) {
                struct sample_opts so;
                float *cert = mc_calloc((size_t)keep, sizeof(*cert));
                float *sx1, *sy1, *sx2, *sy2;
                int *idx = mc_calloc((size_t)keep, sizeof(*idx));
                double *tx1, *ty1, *tx2, *ty2;
                float *tcost, *tsd, *tcycle;
                int n_out = 0;

                sample_opts_init(&so);
                so.num = o->num;
                if (o->seed)
                    so.seed = (unsigned)o->seed;
                for (i = 0; i < keep; i++)
                    cert[i] = 1.0f - cost[i];
                /* The sampler ranks in cells of one precision; it keeps
                 * its single-precision input, the positions come out
                 * whole. */
                sx1 = mc_calloc((size_t)keep, sizeof(*sx1));
                sy1 = mc_calloc((size_t)keep, sizeof(*sy1));
                sx2 = mc_calloc((size_t)keep, sizeof(*sx2));
                sy2 = mc_calloc((size_t)keep, sizeof(*sy2));
                for (i = 0; i < keep; i++) {
                    sx1[i] = (float)x1[i];
                    sy1[i] = (float)y1[i];
                    sx2[i] = (float)x2[i];
                    sy2[i] = (float)y2[i];
                }
                mc_sample(keep, sx1, sy1, sx2, sy2, cert, &so, idx, &n_out);
                mc_free(cert);
                mc_free(sx1);
                mc_free(sy1);
                mc_free(sx2);
                mc_free(sy2);
                /* The draws come back ascending; compact in that order. */
                tx1 = mc_calloc((size_t)n_out, sizeof(*tx1));
                ty1 = mc_calloc((size_t)n_out, sizeof(*ty1));
                tx2 = mc_calloc((size_t)n_out, sizeof(*tx2));
                ty2 = mc_calloc((size_t)n_out, sizeof(*ty2));
                tcost = mc_calloc((size_t)n_out, sizeof(*tcost));
                tsd = sd ? mc_calloc((size_t)n_out, sizeof(*tsd)) : NULL;
                tcycle =
                    cycle ? mc_calloc((size_t)n_out, sizeof(*tcycle)) : NULL;
                for (i = 0; i < n_out; i++) {
                    int j = idx[i];

                    tx1[i] = x1[j];
                    ty1[i] = y1[j];
                    tx2[i] = x2[j];
                    ty2[i] = y2[j];
                    tcost[i] = cost[j];
                    if (tsd)
                        tsd[i] = sd[j];
                    if (tcycle)
                        tcycle[i] = cycle[j];
                }
                mc_free(x1);
                mc_free(y1);
                mc_free(x2);
                mc_free(y2);
                mc_free(cost);
                mc_free(sd);
                mc_free(cycle);
                mc_free(idx);
                x1 = tx1;
                y1 = ty1;
                x2 = tx2;
                y2 = ty2;
                cost = tcost;
                sd = tsd;
                cycle = tcycle;
                keep = n_out;
                ms->n = keep;
            }
            ms->x1 = x1;
            ms->y1 = y1;
            ms->x2 = x2;
            ms->y2 = y2;
            ms->cost = cost;
            ms->sd = sd;
            ms->cycle = cycle;
        }
        mc_free(rs->ml.v); /* the merged matches are copied out */
        rs->ml.v = NULL;
    }

    progress_finish();
    mc_leave(&fr);
    *out = ms;
    return MATCHCL_OK;
}

void matchcl_matches_free(struct matchcl_matches *matches)
{
    if (!matches)
        return;
    mc_free(matches->x1);
    mc_free(matches->y1);
    mc_free(matches->x2);
    mc_free(matches->y2);
    mc_free(matches->cost);
    mc_free(matches->sd);
    mc_free(matches->cycle);
    free(matches);
}

/* ---- matchcl_dense --------------------------------------------------- */

/* The blending weight of cell i of n along one side of a tile (the
 * addon's dense.c): 1 inside, falling linearly to the edges over the
 * overlap width. */
static float ramp(int i, int n, int width)
{
    float r = 1.0f, a = (i + 0.5f) / width, b = (n - i - 0.5f) / width;

    if (width <= 0)
        return 1.0f;
    if (a < r)
        r = a;
    if (b < r)
        r = b;
    return r;
}

static void dense_accum(struct run_state *rs, int x0, int y0, int w, int h)
{
    int cols = rs->A->cols;
    int x, y;

    for (y = 0; y < h; y++) {
        size_t row = (size_t)(y0 + y) * cols;
        float wy = ramp(y, h, rs->overlap);

        for (x = 0; x < w; x++) {
            size_t o = (size_t)y * w + x, i = row + x0 + x;
            float wt = wy * ramp(x, w, rs->overlap);

            rs->sw[i] += wt;
            if (!(rs->fce[o] > 0.0f) || isnan(rs->fdx[o]) || isnan(rs->fdy[o]))
                continue;
            rs->swc[i] += wt * rs->fce[o];
            rs->sx[i] += wt * rs->fce[o] * rs->fdx[o];
            rs->sy[i] += wt * rs->fce[o] * rs->fdy[o];
            if (rs->ss)
                rs->ss[i] += wt * rs->fce[o] * rs->fsd[o];
        }
    }
}

static int dense_tile_fn(void *user, int i, int x0, int y0, int w, int h,
                         struct match_list *ml)
{
    struct run_state *rs = user;
    struct matcher_tile mt;

    (void)ml; /* the dense run keeps no matches */
    tile_prepare(rs, &mt, i, x0, y0, w, h);
    rs->m->field(rs->m, &mt, rs->fdx, rs->fdy, rs->fce, rs->fsd);
    dense_accum(rs, x0, y0, w, h);
    return 0;
}

int matchcl_dense(matchcl_matcher *matcher, const struct matchcl_image *A,
                  const struct matchcl_image *B,
                  const struct matchcl_match_options *opts,
                  struct matchcl_field **out, char *err, size_t errlen)
{
    struct matchcl_frame fr;
    struct matchcl_matcher_s *w = (struct matchcl_matcher_s *)matcher;
    /* The options, copied out before the frame goes in (as in
     * matchcl_match()). */
    struct matchcl_match_options copt_store;
    const struct matchcl_match_options *o;
    struct matchcl_field *volatile f = NULL;
    struct run_state *volatile rs = NULL;
    struct tiles_plan plan;
    struct tiles_opts topts;
    volatile int code = MATCHCL_EINTERNAL;
    size_t n;
    int i;

    if (!w) {
        set_err(err, errlen, "matcher must not be NULL");
        return MATCHCL_EINVAL;
    }
    if (!out) {
        set_err(err, errlen, "field must not be NULL");
        return MATCHCL_EINVAL;
    }
    *out = NULL;
    if (!w->dense) {
        set_err(err, errlen,
                "<%s> gives no dense field (only the Roma "
                "family does)",
                w->m.name);
        return MATCHCL_EINVAL;
    }
    if (bad_images(A, B, err, errlen))
        return MATCHCL_EINVAL;
    matchcl_match_options_default(&copt_store);
    if (opts)
        copt_store = *opts;
    o = &copt_store;
    if (bad_options(o, err, errlen))
        return MATCHCL_EINVAL;
    if (bad_overlap(o, w->m.multiple, err, errlen))
        return MATCHCL_EINVAL;
    if (o->num > 0 || o->certainty > 0 || o->max_cycle > 0) {
        set_err(err, errlen,
                "the dense field is the matcher's own output: num=, "
                "certainty= and max_cycle= do not apply to it");
        return MATCHCL_EINVAL;
    }

    rs = calloc(1, sizeof(*rs));
    if (!rs) {
        set_err(err, errlen, "out of memory");
        return MATCHCL_ENOMEM;
    }
    rs->A = A;
    rs->B = B;
    rs->m = &w->m;
    rs->overlap = o->overlap;

    mc_enter(&fr, w->ctx, err, errlen);
    if (setjmp(fr.jb)) {
        matchcl_field_free(f);
        if (rs) {
            mc_free(rs->img1);
            mc_free(rs->img2);
            mc_free(rs->v1);
            mc_free(rs->v2);
            mc_free(rs->ml.v);
            mc_free(rs->fdx);
            mc_free(rs->fdy);
            mc_free(rs->fce);
            mc_free(rs->fsd);
            mc_free(rs->sw);
            mc_free(rs->swc);
            mc_free(rs->sx);
            mc_free(rs->sy);
            mc_free(rs->ss);
            free(rs);
        }
        mm_fail(w->ctx, "dense");
        progress_reset();
        mc_leave(&fr);
        return code;
    }

    tiles_plan_init(&plan, A->cols, A->rows,
                    o->tile > 0 ? o->tile : MATCHCL_TILE_DEFAULT, o->overlap,
                    w->m.multiple);
    run_alloc(w, &plan, A->rows, A->cols, 0);
    rs->H = w->H;
    rs->W = w->W;
    rs->img1 = mc_calloc(3 * (size_t)rs->H * rs->W, sizeof(*rs->img1));
    rs->img2 = mc_calloc(3 * (size_t)rs->H * rs->W, sizeof(*rs->img2));
    rs->v1 = mc_calloc((size_t)rs->H * rs->W, sizeof(*rs->v1));
    rs->v2 = mc_calloc((size_t)rs->H * rs->W, sizeof(*rs->v2));
    rs->fdx = mc_calloc((size_t)plan.tile * plan.tile, sizeof(*rs->fdx));
    rs->fdy = mc_calloc((size_t)plan.tile * plan.tile, sizeof(*rs->fdy));
    rs->fce = mc_calloc((size_t)plan.tile * plan.tile, sizeof(*rs->fce));
    if (w->m.has_sd)
        rs->fsd = mc_calloc((size_t)plan.tile * plan.tile, sizeof(*rs->fsd));
    n = (size_t)A->rows * A->cols;
    rs->sw = mc_calloc(n, sizeof(*rs->sw));
    rs->swc = mc_calloc(n, sizeof(*rs->swc));
    rs->sx = mc_calloc(n, sizeof(*rs->sx));
    rs->sy = mc_calloc(n, sizeof(*rs->sy));
    if (w->m.has_sd)
        rs->ss = mc_calloc(n, sizeof(*rs->ss));

    progress_reset();
    progress_plan(PG_MATCH, (double)plan.ntiles);
    topts.dedup_radius = o->dedup_radius;
    tiles_run(&plan, &topts, dense_tile_fn, rs, &rs->ml);
    mc_free(rs->ml.v); /* the dense run keeps no matches */
    rs->ml.v = NULL;

    f = calloc(1, sizeof(*f));
    if (!f) {
        code = MATCHCL_ENOMEM;
        mc_fatal("out of memory");
    }
    f->rows = A->rows;
    f->cols = A->cols;
    f->dx = mc_calloc(n, sizeof(*f->dx));
    f->dy = mc_calloc(n, sizeof(*f->dy));
    f->cert = mc_calloc(n, sizeof(*f->cert));
    if (w->m.has_sd)
        f->sd = mc_calloc(n, sizeof(*f->sd));
    for (i = 0; i < (int)n; i++) {
        int valid = !A->valid || A->valid[i];

        if (!valid || !(rs->sw[i] > 0.0f)) {
            f->dx[i] = f->dy[i] = NAN;
            f->cert[i] = 0;
            if (f->sd)
                f->sd[i] = NAN;
            continue;
        }
        f->cert[i] = rs->swc[i] / rs->sw[i];
        if (rs->swc[i] > 0.0f) {
            f->dx[i] = rs->sx[i] / rs->swc[i];
            f->dy[i] = rs->sy[i] / rs->swc[i];
            if (f->sd)
                f->sd[i] = isfinite(rs->ss[i]) ? rs->ss[i] / rs->swc[i] : NAN;
        }
        else {
            f->dx[i] = f->dy[i] = NAN;
            if (f->sd)
                f->sd[i] = NAN;
        }
    }

    progress_finish();
    mc_leave(&fr);
    *out = f;
    return MATCHCL_OK;
}

void matchcl_field_free(struct matchcl_field *field)
{
    if (!field)
        return;
    mc_free(field->dx);
    mc_free(field->dy);
    mc_free(field->cert);
    mc_free(field->sd);
    free(field);
}

/* ---- matchcl_match_dense --------------------------------------------- */

/* One tile's matches and its raw field in one device pass: the addon's
 * tile loop calls this per tile (it blends the tiles and writes the
 * rasters itself, and a separate matchcl_dense() would run the device
 * stage twice). The field is the matcher's own output for the tile,
 * w x h packed as field() writes it; matchers without one keep NULL
 * buffers and are simply not asked. */
static int match_dense_tile_fn(void *user, int i, int x0, int y0, int w, int h,
                               struct match_list *ml)
{
    struct run_state *rs = user;
    struct matcher_tile mt;

    tile_prepare(rs, &mt, i, x0, y0, w, h);
    if (rs->m->field)
        rs->m->field(rs->m, &mt, rs->fdx, rs->fdy, rs->fce, rs->fsd);
    return rs->m->match(rs->m, &mt, ml);
}

MATCHCL_EXPORT int matchcl_match_dense(matchcl_matcher *matcher,
                                       const struct matchcl_image *A,
                                       const struct matchcl_image *B,
                                       const struct matchcl_match_options *opts,
                                       struct matchcl_matches **out,
                                       struct matchcl_field **field, char *err,
                                       size_t errlen)
{
    struct matchcl_frame fr;
    struct matchcl_matcher_s *w = (struct matchcl_matcher_s *)matcher;
    /* The options, copied out before the frame goes in (as in
     * matchcl_match()). */
    struct matchcl_match_options copt_store;
    const struct matchcl_match_options *o;
    struct matchcl_matches *volatile ms = NULL;
    struct matchcl_field *volatile f = NULL;
    struct run_state *volatile rs = NULL;
    struct tiles_plan plan;
    struct tiles_opts topts;
    volatile int code = MATCHCL_EINTERNAL;
    volatile int keep = 0; /* counted between setjmp() and longjmp() */
    size_t n;
    int i;

    if (!w) {
        set_err(err, errlen, "matcher must not be NULL");
        return MATCHCL_EINVAL;
    }
    if (!out || !field) {
        set_err(err, errlen, "matches and field must not be NULL");
        return MATCHCL_EINVAL;
    }
    *out = NULL;
    *field = NULL;
    if (bad_images(A, B, err, errlen))
        return MATCHCL_EINVAL;
    matchcl_match_options_default(&copt_store);
    if (opts)
        copt_store = *opts;
    o = &copt_store;
    if (bad_options(o, err, errlen))
        return MATCHCL_EINVAL;
    if (bad_overlap(o, w->m.multiple, err, errlen))
        return MATCHCL_EINVAL;
    if (o->num > 0) {
        set_err(err, errlen,
                "num= does not apply here (0: keep every match); sample "
                "with matchcl_match()");
        return MATCHCL_EINVAL;
    }

    rs = calloc(1, sizeof(*rs));
    if (!rs) {
        set_err(err, errlen, "out of memory");
        return MATCHCL_ENOMEM;
    }
    rs->A = A;
    rs->B = B;
    rs->m = &w->m;

    mc_enter(&fr, w->ctx, err, errlen);
    if (setjmp(fr.jb)) {
        matchcl_matches_free(ms);
        matchcl_field_free(f);
        if (rs) {
            mc_free(rs->img1);
            mc_free(rs->img2);
            mc_free(rs->v1);
            mc_free(rs->v2);
            mc_free(rs->ml.v);
            mc_free(rs->fdx);
            mc_free(rs->fdy);
            mc_free(rs->fce);
            mc_free(rs->fsd);
            free(rs);
        }
        mm_fail(w->ctx, "match_dense");
        progress_reset();
        mc_leave(&fr);
        return code;
    }

    tiles_plan_init(&plan, A->cols, A->rows,
                    o->tile > 0 ? o->tile : MATCHCL_TILE_DEFAULT, o->overlap,
                    w->m.multiple);
    if (plan.ntiles != 1) {
        code = MATCHCL_EINVAL;
        mc_fatal(_("matchcl_match_dense() needs a single tile (overlap=0 "
                   "and the images within tile=); this run plans %d tiles: "
                   "use matchcl_match() and matchcl_dense(), or call this "
                   "tile by tile"),
                 plan.ntiles);
    }
    run_alloc(w, &plan, A->rows, A->cols, o->max_cycle > 0);
    rs->H = w->H;
    rs->W = w->W;
    rs->img1 = mc_calloc(3 * (size_t)rs->H * rs->W, sizeof(*rs->img1));
    rs->img2 = mc_calloc(3 * (size_t)rs->H * rs->W, sizeof(*rs->img2));
    rs->v1 = mc_calloc((size_t)rs->H * rs->W, sizeof(*rs->v1));
    rs->v2 = mc_calloc((size_t)rs->H * rs->W, sizeof(*rs->v2));
    /* The single tile is the whole image: the raw field is its rows x
     * cols, packed as the matcher's field() writes it. */
    n = (size_t)A->rows * A->cols;
    if (w->dense) {
        rs->fdx = mc_calloc(n, sizeof(*rs->fdx));
        rs->fdy = mc_calloc(n, sizeof(*rs->fdy));
        rs->fce = mc_calloc(n, sizeof(*rs->fce));
        if (w->m.has_sd)
            rs->fsd = mc_calloc(n, sizeof(*rs->fsd));
    }

    progress_reset();
    progress_plan(PG_MATCH, (double)plan.ntiles);
    topts.dedup_radius = o->dedup_radius;
    tiles_run(&plan, &topts, match_dense_tile_fn, rs, &rs->ml);

    /* The matches, with matchcl_match()'s filters (no sampling: num=
     * is refused above). */
    for (i = 0; i < rs->ml.n; i++)
        keep += survives(&rs->ml.v[i], o);
    ms = calloc(1, sizeof(*ms));
    if (!ms) {
        code = MATCHCL_ENOMEM;
        mc_fatal("out of memory");
    }
    ms->n = keep;
    if (keep) {
        double *x1 = mc_calloc((size_t)keep, sizeof(*x1));
        double *y1 = mc_calloc((size_t)keep, sizeof(*y1));
        double *x2 = mc_calloc((size_t)keep, sizeof(*x2));
        double *y2 = mc_calloc((size_t)keep, sizeof(*y2));
        float *cost = mc_calloc((size_t)keep, sizeof(*cost));
        float *sd = w->m.has_sd ? mc_calloc((size_t)keep, sizeof(*sd)) : NULL;
        float *cycle =
            o->max_cycle > 0 ? mc_calloc((size_t)keep, sizeof(*cycle)) : NULL;
        int k = 0;

        for (i = 0; i < rs->ml.n; i++) {
            const struct match *m = &rs->ml.v[i];

            if (!survives(m, o))
                continue;
            x1[k] = m->x1;
            y1[k] = m->y1;
            x2[k] = m->x2;
            y2[k] = m->y2;
            cost[k] = m->cost;
            if (sd)
                sd[k] = m->sd;
            if (cycle)
                cycle[k] = m->cycle;
            k++;
        }
        ms->x1 = x1;
        ms->y1 = y1;
        ms->x2 = x2;
        ms->y2 = y2;
        ms->cost = cost;
        ms->sd = sd;
        ms->cycle = cycle;
    }
    mc_free(rs->ml.v); /* the matches are copied out */
    rs->ml.v = NULL;

    if (w->dense) {
        f = calloc(1, sizeof(*f));
        if (!f) {
            code = MATCHCL_ENOMEM;
            mc_fatal("out of memory");
        }
        f->rows = A->rows;
        f->cols = A->cols;
        f->dx = mc_calloc(n, sizeof(*f->dx));
        f->dy = mc_calloc(n, sizeof(*f->dy));
        f->cert = mc_calloc(n, sizeof(*f->cert));
        if (w->m.has_sd)
            f->sd = mc_calloc(n, sizeof(*f->sd));
        memcpy(f->dx, rs->fdx, n * sizeof(*f->dx));
        memcpy(f->dy, rs->fdy, n * sizeof(*f->dy));
        memcpy(f->cert, rs->fce, n * sizeof(*f->cert));
        if (f->sd)
            memcpy(f->sd, rs->fsd, n * sizeof(*f->sd));
    }

    progress_finish();
    mc_leave(&fr);
    *out = ms;
    *field = f;
    return MATCHCL_OK;
}