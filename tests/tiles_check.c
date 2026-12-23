/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Check of the tile geometry and the tile loop
 *               (tiles.c): the addon's tiling counts and rectangles,
 *               the whole-region match coordinates, and the
 *               deduplication of the matches the overlaps produce
 *               twice (the deeper match inside its tile wins, ties to
 *               the earlier tile). CPU only, no OpenCL. Built by CMake,
 *               not installed; exits 1 on any failure.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "matcher.h"
#include "progress.h"
#include "tiles.h"

static int failures;

static void check(int ok, const char *fmt, ...)
{
    va_list ap;

    printf("%s ", ok ? "ok  " : "FAIL");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    failures += !ok;
}

/* The addon's counts (main.c), recomputed here to cross-check
 * tiles_plan_init. */
static void addon_counts(int cols, int rows, int tile, int overlap, int *ntx,
                         int *nty)
{
    int step = tile - overlap;

    *ntx = cols <= tile ? 1 : 1 + (cols - tile + step - 1) / step;
    *nty = rows <= tile ? 1 : 1 + (rows - tile + step - 1) / step;
}

static void test_geometry(void)
{
    static const int sides[] = {1,   31,   63,   64,   65,   100,
                                512, 1024, 1025, 1768, 2048, 3000};
    static const int tiles[] = {64, 256, 1024};
    static const int multiples[] = {1, 8, 16, 32};
    int nsides = (int)(sizeof(sides) / sizeof(*sides));
    int ntile = (int)(sizeof(tiles) / sizeof(*tiles));
    int nmul = (int)(sizeof(multiples) / sizeof(*multiples));
    int ti, mi, oi, si, sj;
    int bad = 0, cov = 0;

    for (ti = 0; ti < ntile; ti++)
        for (mi = 0; mi < nmul; mi++)
            for (oi = 0; oi <= tiles[ti] / 2 - 1; oi += tiles[ti] / 8 + 1)
                for (si = 0; si < nsides; si++)
                    for (sj = 0; sj < nsides; sj++) {
                        struct tiles_plan p;
                        int cols = sides[si], rows = sides[sj];
                        int tile = tiles[ti], overlap = oi;
                        int atx, aty, cx, cy;

                        tiles_plan_init(&p, cols, rows, tile, overlap,
                                        multiples[mi]);
                        addon_counts(cols, rows, tile, overlap, &atx, &aty);
                        if (p.ntx != atx || p.nty != aty ||
                            p.ntiles != atx * aty || p.step != tile - overlap)
                            bad++;
                        if (p.tile % multiples[mi])
                            bad++;
                        /* The rectangles: inside the region, and on the
                         * small regions also every cell covered at
                         * least once and at most nine times (three per
                         * axis: two unshifted origins plus the shifted
                         * last one can share a window of one tile). */
                        if (cols > 100 || rows > 100)
                            continue;
                        {
                            int *cover =
                                calloc((size_t)cols * rows, sizeof(*cover));

                            for (cy = 0; cy < p.nty && !bad; cy++)
                                for (cx = 0; cx < p.ntx; cx++) {
                                    int x0, y0, w, h, x, y;

                                    tiles_rect(&p, cy * p.ntx + cx, &x0, &y0,
                                               &w, &h);
                                    if (x0 < 0 || y0 < 0 || w < 1 || h < 1 ||
                                        x0 + w > cols || y0 + h > rows)
                                        bad++;
                                    for (y = y0; y < y0 + h; y++)
                                        for (x = x0; x < x0 + w; x++)
                                            if (++cover[y * cols + x] > 9)
                                                bad++;
                                }
                            for (cy = 0; cy < cols * rows; cy++)
                                if (!cover[cy])
                                    cov++;
                            free(cover);
                        }
                    }
    check(!bad,
          "geometry: addon counts, multiples, rectangle bounds "
          "(%d violations)",
          bad);
    check(!cov, "geometry: every cell of every region covered (%d gaps)", cov);
}

static void test_golden(void)
{
    /* tests/golden/addon_expeSiteAlpha_lidar__disk/meta.json: the
     * addon tiled the 1768 x 1506 expeSiteAlpha region into 4 tiles
     * (its defaults: tile_size=1024, tile_overlap=64). */
    struct tiles_plan p;
    int x0, y0, w, h;

    tiles_plan_init(&p, 1768, 1506, 1024, 64, 1);
    check(p.ntx == 2 && p.nty == 2 && p.ntiles == 4,
          "golden expeSiteAlpha: 2 x 2 = %d tiles (the addon's 4)", p.ntiles);
    tiles_rect(&p, 0, &x0, &y0, &w, &h);
    check(x0 == 0 && y0 == 0 && w == 1024 && h == 1024,
          "golden tile 0: (%d, %d) %d x %d", x0, y0, w, h);
    tiles_rect(&p, 1, &x0, &y0, &w, &h);
    check(x0 == 744 && y0 == 0 && w == 1024 && h == 1024,
          "golden tile 1: (%d, %d) %d x %d (the addon shifts the last "
          "tile back to the region's edge)",
          x0, y0, w, h);
    tiles_rect(&p, 3, &x0, &y0, &w, &h);
    check(x0 == 744 && y0 == 482 && w == 1024 && h == 1024,
          "golden tile 3: (%d, %d) %d x %d", x0, y0, w, h);
}

/* The fake matcher of the loop tests: the region is 128 x 32 and the
 * scene a lattice of points every 8 cells along the row y = 8, from
 * x = 4 to x = 124. Each tile emits the scene points inside it; the
 * tiles whose origin is not 0 place their copies 2 cells to the right,
 * the matcher error a tile makes on the same point. */
static int lattice_fn(void *user, int i, int x0, int y0, int w, int h,
                      struct match_list *ml)
{
    int sx, n = 0;

    (void)user;
    (void)i;
    for (sx = 4; sx < 132; sx += 8) {
        struct match m;

        if (sx < x0 || sx >= x0 + w || 8 < y0 || 8 >= y0 + h)
            continue;
        m.x1 = sx - x0 + (x0 ? 2 : 0);
        m.y1 = 8 - y0;
        m.x2 = m.x1 + 3;
        m.y2 = m.y1 + 1;
        m.cost = 0.1f;
        m.sd = m.cycle = 0;
        match_add(ml, &m);
        n++;
    }
    return n;
}

static void test_dedup(void)
{
    /* Region 128 x 32, tile 80, overlap 32: two tiles side by side,
     * [0, 80) and [48, 128) -- the last one fits exactly, so it does
     * not shift --, the overlap holding the scene points 52, 60, 68
     * and 76. The row at y = 8 caps every depth at 8, so the depth
     * rule decides: scene 52's second-tile match is shallower (6) and
     * the first tile's (8) wins; scenes 60 and 68 tie at 8 and the
     * earlier tile keeps them; scene 76's first-tile match hugs the
     * tile's edge (4) and the second tile's (8) wins. The radius is
     * the default, max(2, 32 / 8) = 4. */
    struct tiles_plan p;
    struct tiles_opts o = {0};
    struct match_list out = {0, 0, NULL};
    struct match_list out2 = {0, 0, NULL};
    static const int want_x[] = {
        4,  12, 20, 28,  36,  44,  52, 60, 68, /* the first tile */
        78, 86, 94, 102, 110, 118, 126         /* the second's, + 2 */
    };
    int i, ok = 1;

    tiles_plan_init(&p, 128, 32, 80, 32, 1);
    check(p.ntx == 2 && p.nty == 1 && p.ntiles == 2,
          "dedup plan: 2 tiles (%d x %d)", p.ntx, p.nty);
    tiles_run(&p, &o, lattice_fn, NULL, &out);
    check(out.n == 16, "dedup: 16 scene points, one match each (got %d)",
          out.n);
    for (i = 0; ok && i < out.n && i < 16; i++)
        if (out.v[i].x1 != want_x[i])
            ok = 0;
    check(ok, "dedup: the deeper tile's match survives at each scene "
              "point");
    /* The same run again: identical (the grid is deterministic). */
    tiles_run(&p, &o, lattice_fn, NULL, &out2);
    ok = out2.n == out.n;
    for (i = 0; ok && i < out.n; i++)
        ok = out.v[i].x1 == out2.v[i].x1 && out.v[i].y1 == out2.v[i].y1 &&
             out.v[i].x2 == out2.v[i].x2 && out.v[i].cost == out2.v[i].cost;
    check(ok, "dedup: the same run gives the same matches");
    /* No dedup: every tile's matches, in region coordinates. */
    {
        struct tiles_opts off = {-1};
        struct match_list raw = {0, 0, NULL};

        tiles_run(&p, &off, lattice_fn, NULL, &raw);
        check(raw.n == 20, "no dedup: all 20 tile matches kept (got %d)",
              raw.n);
        ok = raw.n == 20;
        for (i = 0; ok && i < raw.n; i++)
            if (raw.v[i].x1 < 0 || raw.v[i].x1 >= 128 || raw.v[i].y1 < 0 ||
                raw.v[i].y1 >= 32)
                ok = 0;
        check(ok, "no dedup: coordinates in the region");
        /* The matcher worked in tile-local pixels on both sides, so the
         * merge has to shift the B side by the tile's origin as well:
         * every match keeps the fake shift (3, 1), whichever tile it
         * came from. (P13 found this shift missing: only the A side
         * went to region coordinates, so a multi-tile run reported the
         * B side in tile-local cells.) No bounds check here: this fake
         * matcher lies by two cells on purpose, so its B side can fall
         * past the region's edge. */
        ok = raw.n == 20;
        for (i = 0; ok && i < raw.n; i++)
            ok = raw.v[i].x2 - raw.v[i].x1 == 3 &&
                 raw.v[i].y2 - raw.v[i].y1 == 1;
        check(ok, "no dedup: the B side is in region coordinates too");
        /* And the second tile's matches really carry its origin: the
         * tiles are [0, 80) and [48, 128), so a shifted one starts at
         * 48 + 3 at the earliest. */
        ok = 0;
        for (i = 0; i < raw.n; i++)
            if (raw.v[i].x1 >= 48 && raw.v[i].x2 >= 51)
                ok++;
        check(ok > 0, "no dedup: the second tile's B side carries its origin");
        free(raw.v);
    }
    free(out.v);
    free(out2.v);
}

static void test_no_overlap(void)
{
    /* overlap = 0: nothing is asked to merge, so deduplication is off
     * and every match stays. The last tile still shifts back to the
     * region's edge (the addon's rule, main.c): [0, 64) and [32, 96),
     * an incidental overlap of 32 the addon would keep twice too. */
    struct tiles_plan p;
    struct tiles_opts o = {0};
    struct match_list out = {0, 0, NULL};

    tiles_plan_init(&p, 96, 32, 64, 0, 1);
    check(p.ntx == 2 && p.step == 64, "no-overlap plan: 2 tiles of step %d",
          p.step);
    tiles_run(&p, &o, lattice_fn, NULL, &out);
    check(out.n == 16, "no-overlap: every match kept (got %d)", out.n);
    free(out.v);
}

/* The shift test's fake matcher: three scene points, at 10, 50 and 98,
 * no error this time (the test is about which tile keeps them, not
 * about positions); each tile emits those inside it. */
static int shift_fn(void *user, int i, int x0, int y0, int w, int h,
                    struct match_list *ml)
{
    static const int sx[] = {10, 50, 98};
    struct match m;
    int k, n = 0;

    (void)user;
    (void)i;
    (void)y0;
    (void)h;
    for (k = 0; k < 3; k++) {
        if (sx[k] < x0 || sx[k] >= x0 + w)
            continue;
        m.x1 = sx[k] - x0;
        m.y1 = 8;
        m.x2 = m.x1 + 3;
        m.y2 = m.y1 + 1;
        m.cost = 0.1f;
        m.sd = m.cycle = 0;
        match_add(ml, &m);
        n++;
    }
    return n;
}

static void test_shift(void)
{
    /* Region 100 x 32, tile 64, overlap 31: three tiles per side,
     * [0, 64), [33, 97) and the last one shifted back to [36, 100)
     * (66 + 64 > 100). The shifted tile overlaps tile 0 -- two
     * positions away --, so the scene point at 50, covered by all
     * three tiles, exercises the rival search across any tile pair:
     * the depth rule (the row at y = 8 caps every depth at 8, ties to
     * the earlier tile) leaves tile 0's match. The radius is the
     * default, max(2, 31 / 8) = 3. */
    struct tiles_plan p;
    struct tiles_opts o = {0};
    struct match_list out = {0, 0, NULL};
    static const int want_x[] = {10, 50, 98};
    int x0, y0, w, h, i, ok = 1;

    tiles_plan_init(&p, 100, 32, 64, 31, 1);
    check(p.ntx == 3 && p.nty == 1 && p.ntiles == 3,
          "shift plan: 3 tiles (%d x %d)", p.ntx, p.nty);
    tiles_rect(&p, 2, &x0, &y0, &w, &h);
    check(x0 == 36 && w == 64,
          "shift: the last tile shifted back to (%d, %d) %d x %d", x0, y0, w,
          h);
    tiles_run(&p, &o, shift_fn, NULL, &out);
    check(out.n == 3, "shift: 3 scene points, one match each (got %d)", out.n);
    for (i = 0; ok && i < out.n && i < 3; i++)
        if (out.v[i].x1 != want_x[i])
            ok = 0;
    check(ok, "shift: tile 0 keeps the point all three tiles cover");
    free(out.v);
}

int main(void)
{
    progress_reset();
    test_geometry();
    test_golden();
    test_dedup();
    test_no_overlap();
    test_shift();
    printf("%d failure(s)\n", failures);
    return failures > 0;
}