/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Tile geometry and the tile loop: the addon's region
 *               tiling (main.c) without GRASS, whole-region match
 *               coordinates, and the deduplication of the matches the
 *               overlaps produce twice.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"
#include "log.h"
#include "progress.h"

#include "tiles.h"

void tiles_plan_init(struct tiles_plan *p, int img_w, int img_h, int tile,
                     int overlap, int multiple)
{
    if (img_w < 1 || img_h < 1)
        mc_fatal(_("The region must be at least 1 x 1 cells"));
    if (multiple < 1)
        multiple = 1;
    tile = (tile + multiple - 1) / multiple * multiple;
    if (tile < 1 || overlap < 0 || overlap >= tile / 2)
        mc_fatal(_("tile_overlap= must lie in 0..%d"), tile / 2 - 1);
    p->img_w = img_w;
    p->img_h = img_h;
    p->tile = tile;
    p->overlap = overlap;
    p->step = tile - overlap;
    /* The addon's counts (main.c): a side no longer than one tile is a
     * single tile, else the origins step across the region and the last
     * tile of a row or column is clamped by tiles_rect(). */
    p->ntx = img_w <= tile ? 1 : 1 + (img_w - tile + p->step - 1) / p->step;
    p->nty = img_h <= tile ? 1 : 1 + (img_h - tile + p->step - 1) / p->step;
    p->ntiles = p->ntx * p->nty;
}

void tiles_rect(const struct tiles_plan *p, int i, int *x0, int *y0, int *w,
                int *h)
{
    int tx, ty;

    if (i < 0 || i >= p->ntiles)
        mc_fatal(_("Tile %d of %d does not exist"), i, p->ntiles);
    tx = i % p->ntx;
    ty = i / p->ntx;
    *x0 = tx * p->step;
    *y0 = ty * p->step;
    /* The last tile of a row or column ends on the region's edge: its
     * origin shifts back and the tile keeps its full size (main.c). */
    if (*x0 + p->tile > p->img_w)
        *x0 = p->img_w > p->tile ? p->img_w - p->tile : 0;
    if (*y0 + p->tile > p->img_h)
        *y0 = p->img_h > p->tile ? p->img_h - p->tile : 0;
    *w = p->img_w - *x0 < p->tile ? p->img_w - *x0 : p->tile;
    *h = p->img_h - *y0 < p->tile ? p->img_h - *y0 : p->tile;
}

/* One match of the run, in region pixels, with the tile it came from
 * and how deep inside that tile it lies (its distance to the nearest
 * side, in cells). */
struct tpending {
    struct match m;
    int tx, ty;
    double depth;
    int alive; /* 0 once a deeper neighbour merged it away. */
};

/* The deduplication grid: the kept matches binned by their position at
 * the merge radius, entries chained by index so a rehash only relinks
 * them. A bin holds the matches of one r x r cell; a candidate looks
 * at the nine bins around it. */
struct tentry {
    int32_t p; /* Index into the pending array. */
    int32_t ix, iy;
    int32_t next; /* Next entry of the same bin, -1 at the end. */
};

struct tgrid {
    int r;         /* Cell side, in cells. */
    int32_t mask;  /* Bin count - 1 (a power of two). */
    int32_t *head; /* Per bin: first entry index + 1, 0 when empty. */
    struct tentry *e;
    int ne, cap;
};

static uint64_t tmix(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static uint32_t tbin(const struct tgrid *g, int32_t ix, int32_t iy)
{
    uint64_t h = tmix((uint64_t)(int64_t)ix * 0x9E3779B97F4A7C15ULL ^
                      (uint64_t)(int64_t)iy);

    return (uint32_t)(h & (uint64_t)g->mask);
}

static void grid_init(struct tgrid *g, int r)
{
    g->r = r;
    g->mask = 1023;
    g->ne = g->cap = 0;
    g->head = mc_calloc((size_t)g->mask + 1, sizeof(*g->head));
    g->e = NULL;
}

static void grid_free(struct tgrid *g)
{
    mc_free(g->head);
    mc_free(g->e);
    g->head = NULL;
    g->e = NULL;
    g->ne = g->cap = 0;
}

/* Relink every entry in a doubled grid; the entries themselves do not
 * move, so their chains survive. */
static void grid_rehash(struct tgrid *g)
{
    int32_t *head = mc_calloc((size_t)(2 * g->mask + 2), sizeof(*head));
    int i;

    g->mask = 2 * g->mask + 1;
    mc_free(g->head);
    g->head = head;
    for (i = 0; i < g->ne; i++) {
        struct tentry *e = &g->e[i];
        uint32_t b = tbin(g, e->ix, e->iy);

        e->next = g->head[b] - 1;
        g->head[b] = i + 1;
    }
}

/* Add an entry for pending match p at (x, y); the caller keeps the
 * pending match alive. */
static void grid_put(struct tgrid *g, int p, double x, double y)
{
    struct tentry e;
    uint32_t b;

    if (g->ne == g->cap) {
        g->cap = g->cap ? 2 * g->cap : 1024;
        g->e = mc_realloc(g->e, (size_t)g->cap * sizeof(*g->e));
    }
    if (g->ne > g->mask)
        grid_rehash(g);
    e.p = p;
    e.ix = (int32_t)floor(x / g->r);
    e.iy = (int32_t)floor(y / g->r);
    b = tbin(g, e.ix, e.iy);
    e.next = g->head[b] - 1;
    g->head[b] = g->ne + 1;
    g->e[g->ne++] = e;
}

/* The deepest alive match of another tile within r of (x, y), its
 * pending index, or -1; ties go to the earlier match (tile order).
 * Any tile pair, not just neighbours: the shifted last tile can reach
 * back over a tile two positions away when the overlap is large. */
static int grid_rival(const struct tgrid *g, const struct tpending *pend,
                      int tx, int ty, double x, double y, int r, double *depth)
{
    int32_t cx = (int32_t)floor(x / r), cy = (int32_t)floor(y / r);
    int ddx, ddy, best = -1;
    double r2 = (double)r * r;

    *depth = 0;
    for (ddx = -1; ddx <= 1; ddx++)
        for (ddy = -1; ddy <= 1; ddy++) {
            int32_t b = tbin(g, cx + ddx, cy + ddy), idx;

            for (idx = g->head[b] - 1; idx >= 0; idx = g->e[idx].next) {
                const struct tpending *q = &pend[g->e[idx].p];
                double dx = x - q->m.x1, dy = y - q->m.y1;

                if (!q->alive)
                    continue;
                if (q->tx == tx && q->ty == ty)
                    continue;
                if (dx * dx + dy * dy > r2)
                    continue;
                if (best < 0 || q->depth > *depth ||
                    (q->depth == *depth && g->e[idx].p < best)) {
                    best = g->e[idx].p;
                    *depth = q->depth;
                }
            }
        }
    return best;
}

void tiles_run(const struct tiles_plan *p, const struct tiles_opts *o,
               tiles_fn fn, void *user, struct match_list *out)
{
    struct tiles_opts def = {0};
    struct tpending *pend = NULL;
    struct tgrid g = {0}; /* Zeroed so the conditional grid_init() below
                           * is provably the only writer GCC sees. */
    int r, dedup, i, t, np = 0, pcap = 0;

    if (!o)
        o = &def;
    r = o->dedup_radius;
    if (r == 0)
        /* The default: off when no overlap is asked for, the radius
         * max(2, overlap / 8) otherwise. */
        r = p->overlap == 0 ? 0 : p->overlap / 8 < 2 ? 2 : p->overlap / 8;
    else if (r < 0)
        r = 0; /* Keep every match. */
    dedup = r > 0;
    if (dedup)
        grid_init(&g, r);

    progress_begin(PG_MATCH, (double)p->ntiles);
    for (t = 0; t < p->ntiles; t++) {
        struct match_list ml = {0, 0, NULL};
        int x0, y0, w, h, tx, ty;

        tiles_rect(p, t, &x0, &y0, &w, &h);
        tx = t % p->ntx;
        ty = t / p->ntx;
        if (fn(user, t, x0, y0, w, h, &ml) < 0)
            mc_fatal(_("Tile %d of %d failed to match"), t, p->ntiles);
        for (i = 0; i < ml.n; i++) {
            struct match m = ml.v[i];
            double X = (double)x0 + m.x1, Y = (double)y0 + m.y1;
            double dl = X - x0, dr = (double)(x0 + w) - X;
            double dt = Y - y0, db = (double)(y0 + h) - Y;
            double depth = dl < dr ? dl : dr;
            double rdepth;
            int rival;

            if (dt < depth)
                depth = dt;
            if (db < depth)
                depth = db;
            m.x1 = X;
            m.y1 = Y;
            /* The matcher worked in tile-local pixels on both sides (the
             * tile's x0 and y0 are diagnostics to it), so the B side
             * needs the same shift the A side just got. */
            m.x2 += (double)x0;
            m.y2 += (double)y0;
            if (np == pcap) {
                pcap = pcap ? 2 * pcap : 1024;
                pend = mc_realloc(pend, (size_t)pcap * sizeof(*pend));
            }
            pend[np].m = m;
            pend[np].tx = tx;
            pend[np].ty = ty;
            pend[np].depth = depth;
            pend[np].alive = 1;
            if (dedup) {
                rival = grid_rival(&g, pend, tx, ty, X, Y, r, &rdepth);
                if (rival < 0 || depth > pend[rival].depth) {
                    /* Alone, or deeper than its rival: keep it, and the
                     * rival (if any) is merged away. */
                    if (rival >= 0)
                        pend[rival].alive = 0;
                    grid_put(&g, np, X, Y);
                }
                else
                    /* The rival is deeper: this match is the duplicate. */
                    pend[np].alive = 0;
            }
            np++;
        }
        mc_free(ml.v);
        progress_part((double)(t + 1), (double)p->ntiles);
    }
    if (dedup)
        grid_free(&g);
    progress_end();

    for (i = 0; i < np; i++)
        if (pend[i].alive)
            match_add(out, &pend[i].m);
    mc_free(pend);
}