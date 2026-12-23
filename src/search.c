/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Global search (P13): matchcl_search slides the query A
 *               over the reference B in windows of A's size, matches
 *               every window cell for cell as matchcl_match() matches
 *               two images of one size, keeps the windows that scored
 *               the query (keep_score= of the best window's), and
 *               merges their matches into B's whole-image cells. The
 *               window loop sits above the matcher vtable, so every
 *               matcher works unchanged; the run helpers (fill_tile,
 *               run_alloc, survives, emit_matches) are run.c's.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <matchcl.h>

#include "internal.h"
#include "log.h"
#include "mm.h"
#include "progress.h"

void matchcl_search_options_default(struct matchcl_search_options *o)
{
    matchcl_match_options_default(&o->match);
    o->stride = 0;      /* the query's own size per axis */
    o->keep_score = 0.5; /* a fraction of the best window's score */
}

/* ---- the window plan --------------------------------------------------- */

void search_plan_init(struct search_plan *p, int bw, int bh, int aw, int ah,
                      int stride)
{
    p->bw = bw;
    p->bh = bh;
    p->aw = aw;
    p->ah = ah;
    p->step_x = stride > 0 ? stride : aw;
    p->step_y = stride > 0 ? stride : ah;
    /* The addon's counts (tiles_plan_init): a side no longer than one
     * window is a single window, else the origins step across the
     * region and search_rect() shifts the last window of a row or
     * column back to the region's edge. A stride wider than the window
     * leaves gaps -- the caller trades coverage for speed. */
    p->ntx = bw <= aw ? 1 : 1 + (bw - aw + p->step_x - 1) / p->step_x;
    p->nty = bh <= ah ? 1 : 1 + (bh - ah + p->step_y - 1) / p->step_y;
    p->n = p->ntx * p->nty;
}

void search_rect(const struct search_plan *p, int i, int *x0, int *y0)
{
    int tx, ty;

    if (i < 0 || i >= p->n)
        mc_fatal(_("Window %d of %d does not exist"), i, p->n);
    tx = i % p->ntx;
    ty = i / p->ntx;
    *x0 = tx * p->step_x;
    *y0 = ty * p->step_y;
    /* The last window of a row or column ends on the region's edge:
     * its origin shifts back and the window keeps its full size
     * (tiles_rect's rule). */
    if (*x0 + p->aw > p->bw)
        *x0 = p->bw > p->aw ? p->bw - p->aw : 0;
    if (*y0 + p->ah > p->bh)
        *y0 = p->bh > p->ah ? p->bh - p->ah : 0;
}

/* ---- the merge --------------------------------------------------------- */

/* One match of the kept windows: (x1, y1) in A's cells, (x2, y2) in
 * B's whole-image cells, with the window it came from and that
 * window's score (the merge's tie-break). */
struct wmatch {
    struct match m;
    int w;
    int score;
    unsigned char alive; /* 0 once a better match merged it away */
};

/* The merge order: the lower cost first, ties to the better-scoring
 * window, then to the earlier one. */
static int wmatch_cmp(const void *pa, const void *pb)
{
    const struct wmatch *a = pa, *b = pb;

    if (a->m.cost != b->m.cost)
        return a->m.cost < b->m.cost ? -1 : 1;
    if (a->score != b->score)
        return a->score > b->score ? -1 : 1;
    return a->w < b->w ? -1 : a->w > b->w;
}

/* The merge deduplication grid: tiles.c's bins-and-chains over the
 * query's cells, an entry a merged match's index. The greedy merge
 * takes the matches best-first, so a rival of an accepted match (of
 * another window, within the radius) is its duplicate; matches of the
 * same window are never rivals, as tiles.c never merges a tile with
 * itself. */
struct sentry {
    int32_t p; /* Index into the merged array. */
    int32_t ix, iy;
    int32_t next; /* Next entry of the same bin, -1 at the end. */
};

struct sgrid {
    int r;        /* Cell side, in cells. */
    int32_t mask; /* Bin count - 1 (a power of two). */
    int32_t *head;
    struct sentry *e;
    int ne, cap;
};

static uint64_t smix(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static uint32_t sbin(const struct sgrid *g, int32_t ix, int32_t iy)
{
    uint64_t h = smix((uint64_t)(int64_t)ix * 0x9E3779B97F4A7C15ULL ^
                      (uint64_t)(int64_t)iy);

    return (uint32_t)(h & (uint64_t)g->mask);
}

static void sgrid_init(struct sgrid *g, int r)
{
    g->r = r;
    g->mask = 1023;
    g->ne = g->cap = 0;
    g->head = mc_calloc((size_t)g->mask + 1, sizeof(*g->head));
    g->e = NULL;
}

static void sgrid_free(struct sgrid *g)
{
    mc_free(g->head);
    mc_free(g->e);
    g->head = NULL;
    g->e = NULL;
    g->ne = g->cap = 0;
}

/* Relink every entry in a doubled grid; the entries themselves do not
 * move, so their chains survive. */
static void sgrid_rehash(struct sgrid *g)
{
    int32_t *head = mc_calloc((size_t)(2 * g->mask + 2), sizeof(*head));
    int i;

    g->mask = 2 * g->mask + 1;
    mc_free(g->head);
    g->head = head;
    for (i = 0; i < g->ne; i++) {
        struct sentry *e = &g->e[i];
        uint32_t b = sbin(g, e->ix, e->iy);

        e->next = g->head[b] - 1;
        g->head[b] = i + 1;
    }
}

/* Add an entry for merged match p at (x, y); the caller keeps the
 * match alive. */
static void sgrid_put(struct sgrid *g, int p, double x, double y)
{
    struct sentry e;
    uint32_t b;

    if (g->ne == g->cap) {
        g->cap = g->cap ? 2 * g->cap : 1024;
        g->e = mc_realloc(g->e, (size_t)g->cap * sizeof(*g->e));
    }
    if (g->ne > g->mask)
        sgrid_rehash(g);
    e.p = p;
    e.ix = (int32_t)floor(x / g->r);
    e.iy = (int32_t)floor(y / g->r);
    b = sbin(g, e.ix, e.iy);
    e.next = g->head[b] - 1;
    g->head[b] = g->ne + 1;
    g->e[g->ne++] = e;
}

/* A merged match of another window within r of (x, y), its index, or
 * -1: any rival of an accepted match is its duplicate. Any window
 * pair, not just neighbours -- the shifted last window can reach back
 * over a window two positions away when the stride is small. */
static int sgrid_rival(const struct sgrid *g, const struct wmatch *wm, int w,
                       double x, double y)
{
    int32_t cx = (int32_t)floor(x / g->r), cy = (int32_t)floor(y / g->r);
    int ddx, ddy;
    double r2 = (double)g->r * g->r;

    for (ddx = -1; ddx <= 1; ddx++)
        for (ddy = -1; ddy <= 1; ddy++) {
            int32_t b = sbin(g, cx + ddx, cy + ddy), idx;

            for (idx = g->head[b] - 1; idx >= 0; idx = g->e[idx].next) {
                const struct wmatch *q = &wm[g->e[idx].p];
                double dx = x - q->m.x1, dy = y - q->m.y1;

                if (q->w == w)
                    continue;
                if (dx * dx + dy * dy <= r2)
                    return g->e[idx].p;
            }
        }
    return -1;
}

/* ---- the search -------------------------------------------------------- */

/* One search in progress: the two images, the window buffers, the
 * per-window matches and scores, the merge scratch and the merged
 * matches. On the heap, so the error branch of setjmp() can read it
 * (log.h's rule). */
struct search_state {
    const struct matchcl_image *A, *B;
    struct matcher *m;
    int H, W;
    float *img1, *img2;     /* 3 x H x W, zero padded */
    unsigned char *v1, *v2; /* the window's validity, packed h x w */
    int nwin;
    struct match_list *mls; /* the windows' matches, window-local cells */
    int *score;             /* the windows' confident-match counts */
    struct wmatch *wm;      /* the kept windows' matches, B's cells */
    int nwm;
    struct sgrid grid;
    struct match_list out; /* the merged matches, best first */
};

static void search_state_free(struct search_state *ss)
{
    int i;

    if (!ss)
        return;
    if (ss->mls)
        for (i = 0; i < ss->nwin; i++)
            mc_free(ss->mls[i].v);
    mc_free(ss->mls);
    mc_free(ss->score);
    mc_free(ss->img1);
    mc_free(ss->img2);
    mc_free(ss->v1);
    mc_free(ss->v2);
    mc_free(ss->wm);
    mc_free(ss->out.v);
    sgrid_free(&ss->grid);
    free(ss);
}

static void set_err(char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;

    if (err && errlen) {
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
}

MATCHCL_EXPORT int matchcl_search(matchcl_matcher *matcher,
                                  const struct matchcl_image *A,
                                  const struct matchcl_image *B,
                                  const struct matchcl_search_options *opts,
                                  struct matchcl_matches **out, char *err,
                                  size_t errlen)
{
    struct matchcl_frame fr;
    struct matchcl_matcher_s *w = (struct matchcl_matcher_s *)matcher;
    /* The options, copied out before the frame goes in: the run below
     * reads them after setjmp(), and the caller's structure (or the
     * defaults) may live in clobbered storage. */
    struct matchcl_search_options copt_store;
    const struct matchcl_search_options *o;
    struct matchcl_matches *volatile ms = NULL;
    struct search_state *volatile ss = NULL;
    struct search_plan splan;
    struct tiles_plan plan;
    volatile int code = MATCHCL_EINTERNAL;
    int i, j, k, nwin, r, dedup;
    int best, nwm; /* set after the frame goes in (log.h's rule) */
    double c_eff, keep_thr;

    if (!w) {
        set_err(err, errlen, "matcher must not be NULL");
        return MATCHCL_EINVAL;
    }
    if (!out) {
        set_err(err, errlen, "matches must not be NULL");
        return MATCHCL_EINVAL;
    }
    *out = NULL;
    if (bad_image(A, B, err, errlen))
        return MATCHCL_EINVAL;
    if (A->rows > B->rows || A->cols > B->cols) {
        set_err(err, errlen,
                "A (%d x %d) must be no larger than B (%d x %d) on both "
                "sides: the search slides windows of A's size over B",
                A->rows, A->cols, B->rows, B->cols);
        return MATCHCL_EINVAL;
    }
    matchcl_search_options_default(&copt_store);
    if (opts)
        copt_store = *opts;
    o = &copt_store;
    /* tile= and overlap= do not apply (the window is the tile) but are
     * checked, so a nonsensical value is refused as everywhere. */
    if (bad_options(&o->match, err, errlen))
        return MATCHCL_EINVAL;
    if (o->stride < 0) {
        set_err(err, errlen,
                "stride= must not be negative (0: the query's own size)");
        return MATCHCL_EINVAL;
    }
    if (o->keep_score < 0 || o->keep_score > 1) {
        set_err(err, errlen, "keep_score= must lie in 0..1 (0: the "
                             "default, 0.5)");
        return MATCHCL_EINVAL;
    }

    ss = calloc(1, sizeof(*ss));
    if (!ss) {
        set_err(err, errlen, "out of memory");
        return MATCHCL_ENOMEM;
    }
    ss->A = A;
    ss->B = B;
    ss->m = &w->m;

    mc_enter(&fr, w->ctx, err, errlen);
    if (setjmp(fr.jb)) {
        matchcl_matches_free(ms);
        search_state_free(ss);
        mm_fail(w->ctx, "search");
        progress_reset();
        mc_leave(&fr);
        return code;
    }

    /* The window is the tile: the plan carries the query's size
     * rounded up to the matcher's multiple, and run_alloc() fixes the
     * geometry every window's run takes (all windows are the query's
     * size, so the matcher's first run pins the search's). */
    {
        int mult = w->m.multiple < 1 ? 1 : w->m.multiple;
        int tile = A->cols > A->rows ? A->cols : A->rows;

        tile = (tile + mult - 1) / mult * mult;
        tiles_plan_init(&plan, A->cols, A->rows, tile, 0, mult);
    }
    search_plan_init(&splan, B->cols, B->rows, A->cols, A->rows, o->stride);
    nwin = splan.n;
    ss->nwin = nwin;
    ss->mls = mc_calloc((size_t)nwin, sizeof(*ss->mls));
    ss->score = mc_calloc((size_t)nwin, sizeof(*ss->score));
    run_alloc(w, &plan, A->rows, A->cols, o->match.max_cycle > 0);
    ss->H = w->H;
    ss->W = w->W;
    ss->img1 = mc_calloc(3 * (size_t)ss->H * ss->W, sizeof(*ss->img1));
    ss->img2 = mc_calloc(3 * (size_t)ss->H * ss->W, sizeof(*ss->img2));
    ss->v1 = mc_calloc((size_t)ss->H * ss->W, sizeof(*ss->v1));
    ss->v2 = mc_calloc((size_t)ss->H * ss->W, sizeof(*ss->v2));

    /* Every window: one full run of the matcher over (A, the window),
     * the matches in the window's own cells -- A's side of them is
     * already in A's cells, the window fills A's top-left corner. The
     * window scores by how many of its matches carry at least the
     * certainty= certainty (0.5 when certainty= is 0). */
    c_eff = o->match.certainty > 0 ? o->match.certainty : 0.5;
    progress_reset();
    progress_plan(PG_MATCH, (double)nwin);
    progress_begin(PG_MATCH, (double)nwin);
    for (i = 0; i < nwin; i++) {
        struct matcher_tile mt;
        struct match_list *ml = &ss->mls[i];
        int x0, y0, confident = 0;

        search_rect(&splan, i, &x0, &y0);
        fill_tile(A, ss->img1, ss->v1, 0, 0, A->cols, A->rows, ss->H, ss->W);
        fill_tile(B, ss->img2, ss->v2, x0, y0, A->cols, A->rows, ss->H,
                  ss->W);
        mt.img1 = ss->img1;
        mt.img2 = ss->img2;
        mt.valid1 = ss->v1;
        mt.valid2 = ss->v2;
        mt.H = ss->H;
        mt.W = ss->W;
        mt.h = A->rows;
        mt.w = A->cols;
        mt.x0 = x0;
        mt.y0 = y0;
        mt.index = i + 1;
        w->m.run(&w->m, &mt);
        if (w->m.dump_dir && w->m.dump)
            w->m.dump(&w->m, &mt, w->m.dump_dir);
        if (w->m.match(&w->m, &mt, ml) < 0)
            mc_fatal(_("Window %d of %d failed to match"), i, nwin);
        for (j = 0; j < ml->n; j++)
            if (ml->v[j].cost <= 1.0 - c_eff)
                confident++;
        ss->score[i] = confident;
        progress_part((double)(i + 1), (double)nwin);
    }
    progress_end();

    /* The windows that found the query: at least keep_score= of the
     * best window's score. Nothing confident anywhere (best 0) keeps
     * every window -- the filters and the sample below decide then. */
    best = 0;
    for (i = 0; i < nwin; i++)
        if (ss->score[i] > best)
            best = ss->score[i];
    keep_thr = (o->keep_score > 0 ? o->keep_score : 0.5) * (double)best;

    /* The merge: the kept windows' matches into B's whole-image cells,
     * the duplicates of the neighbouring windows merged at r cells of
     * the query -- the lower cost wins, ties to the better-scoring
     * window. Best first, so an accepted match blocks the rivals of
     * its own cluster and nothing else. */
    r = o->match.dedup_radius;
    if (r == 0)
        r = 2; /* the default: the shift-back windows overlap */
    else if (r < 0)
        r = 0; /* keep every match */
    dedup = r > 0;
    if (dedup)
        sgrid_init(&ss->grid, r);
    nwm = 0;
    for (i = 0; i < nwin; i++)
        if (ss->score[i] >= keep_thr)
            nwm += ss->mls[i].n;
    ss->nwm = nwm;
    ss->wm = mc_calloc((size_t)(nwm ? nwm : 1), sizeof(*ss->wm));
    k = 0;
    for (i = 0; i < nwin; i++) {
        int x0, y0;

        if (ss->score[i] < keep_thr)
            continue;
        search_rect(&splan, i, &x0, &y0);
        for (j = 0; j < ss->mls[i].n; j++) {
            struct wmatch *p = &ss->wm[k++];

            p->m = ss->mls[i].v[j];
            p->m.x2 += (double)x0;
            p->m.y2 += (double)y0;
            p->w = i;
            p->score = ss->score[i];
        }
    }
    if (nwm > 1)
        qsort(ss->wm, (size_t)nwm, sizeof(*ss->wm), wmatch_cmp);
    for (k = 0; k < nwm; k++) {
        struct wmatch *p = &ss->wm[k];

        if (dedup &&
            sgrid_rival(&ss->grid, ss->wm, p->w, p->m.x1, p->m.y1) >= 0)
            p->alive = 0;
        else {
            p->alive = 1;
            if (dedup)
                sgrid_put(&ss->grid, k, p->m.x1, p->m.y1);
        }
    }
    for (k = 0; k < nwm; k++)
        if (ss->wm[k].alive)
            match_add(&ss->out, &ss->wm[k].m);

    ms = calloc(1, sizeof(*ms));
    if (!ms) {
        code = MATCHCL_ENOMEM;
        mc_fatal("out of memory");
    }
    emit_matches(ms, &ss->out, &o->match, w->m.has_sd);

    progress_finish();
    search_state_free(ss);
    ss = NULL;
    mc_leave(&fr);
    *out = ms;
    return MATCHCL_OK;
}