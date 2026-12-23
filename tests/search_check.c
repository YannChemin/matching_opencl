/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Check of the search window plan (search.c): the window
 *               counts and rectangles over a reference, the shift-back
 *               of the last window of a row or column, the stride, the
 *               coverage of the reference, the option defaults and the
 *               validations that need no device. CPU only, no OpenCL.
 *               Built by CMake, not installed; exits 1 on any failure.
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

/* ---- the window plan ---------------------------------------------------- */

static void test_plan_square(void)
{
    struct search_plan p;
    int x0, y0, i, ok = 1;

    /* A of the reference's size: the single window at the corner. */
    search_plan_init(&p, 200, 200, 200, 200, 0);
    check(p.n == 1 && p.ntx == 1 && p.nty == 1,
          "equal sizes: one window (%d)", p.n);
    search_rect(&p, 0, &x0, &y0);
    check(x0 == 0 && y0 == 0, "equal sizes: the window at (0, 0)");

    /* An exact 2 x 2 cover. */
    search_plan_init(&p, 400, 400, 200, 200, 0);
    check(p.n == 4, "2 x 2 cover: four windows (%d)", p.n);
    ok = 1;
    for (i = 0; i < p.n; i++) {
        int wx = (i % 2) * 200, wy = (i / 2) * 200;

        search_rect(&p, i, &x0, &y0);
        if (x0 != wx || y0 != wy)
            ok = 0;
    }
    check(ok, "2 x 2 cover: the windows at the corners");

    /* A 1 x 1 query: every cell of B is its own window. */
    search_plan_init(&p, 17, 9, 1, 1, 0);
    check(p.n == 17 * 9, "1 x 1 query: one window per cell (%d)", p.n);
    search_rect(&p, 4 * 17 + 3, &x0, &y0);
    check(x0 == 3 && y0 == 4, "1 x 1 query: row-major order");
}

static void test_plan_shift_back(void)
{
    struct search_plan p;
    static const int want_x[] = {0, 100, 200, 210};
    int x0, y0, i, ok = 1;

    /* 310 = 3 x 100 + 10: four windows, the last shifted back to the
     * edge (tiles_rect's rule), keeping its full size. */
    search_plan_init(&p, 310, 64, 100, 64, 0);
    check(p.ntx == 4 && p.nty == 1 && p.n == 4,
          "shift plan: 4 windows (%d x %d)", p.ntx, p.nty);
    for (i = 0; i < p.n; i++) {
        search_rect(&p, i, &x0, &y0);
        if (x0 != want_x[i])
            ok = 0;
    }
    check(ok, "shift: the last window shifted back to 210");
    search_rect(&p, 3, &x0, &y0);
    check(x0 + 100 == 310, "shift: the last window ends on B's edge");
}

static void test_plan_stride(void)
{
    struct search_plan p;
    int x0, y0, i, ok = 1;
    static const int want_x[] = {0, 300, 600};

    /* A stride wider than the window leaves gaps; the counts still
     * stop at the reference's edge, and the last window of a row
     * shifts back over the second (tiles_rect's rule). */
    search_plan_init(&p, 800, 200, 200, 200, 300);
    check(p.n == 3 && p.step_x == 300 && p.step_y == 300,
          "stride: three windows (%d)", p.n);
    for (i = 0; i < p.n; i++) {
        search_rect(&p, i, &x0, &y0);
        if (x0 != want_x[i] || y0 != 0)
            ok = 0;
    }
    check(ok, "stride: the windows at 0, 300, 600");

    /* A stride wider than the window's step: three windows, the last
     * shifted back to 600, a gap between the first two. */
    search_plan_init(&p, 800, 200, 200, 200, 500);
    check(p.n == 3, "wide stride: three windows (%d)", p.n);
    search_rect(&p, 2, &x0, &y0);
    check(x0 == 600, "wide stride: the last shifted back to 600 (got %d)",
          x0);
}

static void test_plan_nonsquare(void)
{
    struct search_plan p;
    int x0, y0, i, j, ok = 1;
    int *cover;

    /* A 200 x 100 query (cols x rows) over an 800 x 300 reference. */
    search_plan_init(&p, 800, 300, 200, 100, 0);
    check(p.ntx == 4 && p.nty == 3 && p.n == 12,
          "nonsquare: 4 x 3 windows (%d x %d)", p.ntx, p.nty);

    /* Every window inside B, and (stride = the window) every cell of
     * B covered at least once. */
    cover = calloc((size_t)p.bw * p.bh, sizeof(*cover));
    for (i = 0; i < p.n && ok; i++) {
        search_rect(&p, i, &x0, &y0);
        if (x0 < 0 || y0 < 0 || x0 + p.aw > p.bw || y0 + p.ah > p.bh)
            ok = 0;
        for (j = 0; j < p.aw * p.ah; j++)
            cover[(size_t)(y0 + j / p.aw) * p.bw + x0 + j % p.aw]++;
    }
    check(ok, "nonsquare: every window inside B");
    for (i = 0; i < p.bw * p.bh; i++)
        if (!cover[i])
            ok = 0;
    check(ok, "nonsquare: every cell of B covered");
    free(cover);
}

static void test_plan_counts(void)
{
    static const int sides[] = {1,    31,   64,   65,   100,
                                200,  512,  1025, 1768, 3000};
    static const int strides[] = {0, 1, 64, 100, 333, 1024};
    int ns = (int)(sizeof(sides) / sizeof(*sides));
    int nr = (int)(sizeof(strides) / sizeof(*strides));
    int si, sj, ai, aj, ri, bad = 0, nplans = 0;

    /* The counts, recomputed here to cross-check search_plan_init;
     * aw <= bw and ah <= bh, as matchcl_search() guarantees. The
     * windows' bounds are checked while the plan stays small (a 1 x 1
     * query over 3000 x 3000 has nine million windows). */
    for (si = 0; si < ns; si++)
        for (sj = 0; sj < ns; sj++)
            for (ai = 0; ai < ns; ai++)
                for (aj = 0; aj < ns; aj++)
                    for (ri = 0; ri < nr; ri++) {
                        struct search_plan p;
                        int bw = sides[si], bh = sides[sj];
                        int aw = sides[ai], ah = sides[aj];
                        int step_x = strides[ri] > 0 ? strides[ri] : aw;
                        int step_y = strides[ri] > 0 ? strides[ri] : ah;
                        int ntx = bw <= aw ? 1 : 1 + (bw - aw + step_x - 1) / step_x;
                        int nty = bh <= ah ? 1 : 1 + (bh - ah + step_y - 1) / step_y;
                        int x0, y0, i;

                        if (aw > bw || ah > bh)
                            continue;
                        search_plan_init(&p, bw, bh, aw, ah, strides[ri]);
                        nplans++;
                        if (p.ntx != ntx || p.nty != nty ||
                            p.n != ntx * nty)
                            bad++;
                        if (p.n > 1024)
                            continue;
                        /* Every window inside B, its size always the
                         * query's. */
                        for (i = 0; i < p.n; i++) {
                            search_rect(&p, i, &x0, &y0);
                            if (x0 < 0 || y0 < 0 || x0 + aw > bw ||
                                y0 + ah > bh)
                                bad++;
                        }
                    }
    check(!bad, "counts: %d plans agree with the recomputation (%d bad)",
          nplans, bad);
}

/* ---- the defaults and the validations ---------------------------------- */

static void test_defaults(void)
{
    struct matchcl_search_options o;

    matchcl_search_options_default(&o);
    check(o.stride == 0, "defaults: stride 0 (the query's own size)");
    check(o.keep_score == 0.5, "defaults: keep_score 0.5");
    check(o.match.tile == 1024 && o.match.overlap == 0 &&
              o.match.certainty == 0 && o.match.num == 0 &&
              o.match.seed == 0 && o.match.max_cycle == 0 &&
              o.match.window == 0 && o.match.dedup_radius == 0,
          "defaults: the match options are matchcl_match()'s");
}

/* The validations that need no device: a zeroed matcher stands in (the
 * call refuses before it touches the matcher), and the images are
 * static buffers. */
static float dataA[128 * 128 * 3];
static float dataB[128 * 128 * 3];

static struct matchcl_image img(float *data, int rows, int cols, int bands)
{
    struct matchcl_image im;

    memset(&im, 0, sizeof(im));
    im.rows = rows;
    im.cols = cols;
    im.bands = bands;
    im.stride = (size_t)cols * bands;
    im.data = data;
    return im;
}

static void test_validation(void)
{
    struct matchcl_matcher_s fake;
    struct matchcl_image A, B;
    struct matchcl_search_options o;
    struct matchcl_matches *ms;
    char err[512];
    int rc;

    memset(&fake, 0, sizeof(fake));
    A = img(dataA, 64, 64, 3);
    B = img(dataB, 100, 100, 3);

    rc = matchcl_search(NULL, &A, &B, NULL, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "matcher must not be NULL"),
          "validation: NULL matcher (%d: %s)", rc, err);

    rc = matchcl_search(&fake, &A, &B, NULL, NULL, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "matches must not be NULL"),
          "validation: NULL out (%d: %s)", rc, err);

    A = img(dataA, 128, 128, 3); /* larger than B on both sides */
    rc = matchcl_search(&fake, &A, &B, NULL, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "no larger than B"),
          "validation: A larger than B (%d: %s)", rc, err);
    A = img(dataA, 64, 128, 3); /* larger on one side only */
    rc = matchcl_search(&fake, &A, &B, NULL, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "no larger than B"),
          "validation: A wider than B (%d: %s)", rc, err);
    A = img(dataA, 64, 64, 3);

    matchcl_search_options_default(&o);
    o.stride = -1;
    rc = matchcl_search(&fake, &A, &B, &o, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "stride="),
          "validation: negative stride (%d: %s)", rc, err);

    matchcl_search_options_default(&o);
    o.keep_score = 1.5;
    rc = matchcl_search(&fake, &A, &B, &o, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "keep_score="),
          "validation: keep_score over 1 (%d: %s)", rc, err);
    matchcl_search_options_default(&o);
    o.keep_score = -0.5;
    rc = matchcl_search(&fake, &A, &B, &o, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "keep_score="),
          "validation: negative keep_score (%d: %s)", rc, err);

    matchcl_search_options_default(&o);
    o.match.certainty = 2.0;
    rc = matchcl_search(&fake, &A, &B, &o, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "certainty="),
          "validation: certainty over 1 (%d: %s)", rc, err);
    matchcl_search_options_default(&o);
    o.match.num = -1;
    rc = matchcl_search(&fake, &A, &B, &o, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "num="),
          "validation: negative num (%d: %s)", rc, err);
    matchcl_search_options_default(&o);
    o.match.tile = -5;
    rc = matchcl_search(&fake, &A, &B, &o, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "tile="),
          "validation: negative tile, ignored but refused (%d: %s)", rc,
          err);

    A = img(dataA, 64, 64, 1); /* one band against B's three */
    rc = matchcl_search(&fake, &A, &B, NULL, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "same number of bands"),
          "validation: bands differ (%d: %s)", rc, err);
    A = img(NULL, 64, 64, 3);
    rc = matchcl_search(&fake, &A, &B, NULL, &ms, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && strstr(err, "need data"),
          "validation: no data (%d: %s)", rc, err);
}

int main(void)
{
    test_plan_square();
    test_plan_shift_back();
    test_plan_stride();
    test_plan_nonsquare();
    test_plan_counts();
    test_defaults();
    test_validation();
    printf("%d failure(s)\n", failures);
    return failures > 0;
}