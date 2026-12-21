/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Check of the sampler (sample.c): the fixed seed makes
 *               a sample repeat, the counts and the min_cert filter
 *               hold, the certainty-weighted draw follows the
 *               certainties, and the balanced mode spreads over the
 *               image and drops the isolated matches, as RoMa's
 *               RegressionMatcher.sample does. CPU only. Built by
 *               CMake, not installed; exits 1 on any failure. With
 *               --dump-kde <in> <out>, computes the balancing KDE of
 *               the points in <in> (n, down, std, then n x 4 floats)
 *               into <out> (n doubles) for tests/sample_compare.py.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "log.h"
#include "sample.h"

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

static unsigned long long rng = 987654321;

static double urand(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (rng >> 11) * (1.0 / 9007199254740992.0);
}

/* The --dump-kde mode: the KDE of a file of points, for the Python
 * comparison. */
static int dump_kde(const char *in_path, const char *out_path)
{
    FILE *fp = fopen(in_path, "rb");
    int n = 0, down = 1;
    double std = 0.1;
    float *pts;
    double *dens;

    if (!fp || fread(&n, sizeof(n), 1, fp) != 1 ||
        fread(&down, sizeof(down), 1, fp) != 1 ||
        fread(&std, sizeof(std), 1, fp) != 1 || n < 1) {
        fprintf(stderr, "bad KDE input <%s>\n", in_path);
        return 1;
    }
    pts = malloc((size_t)4 * (size_t)n * sizeof(*pts));
    if (fread(pts, sizeof(*pts), (size_t)4 * n, fp) != (size_t)4 * n) {
        fprintf(stderr, "short KDE input <%s>\n", in_path);
        return 1;
    }
    fclose(fp);
    dens = malloc((size_t)n * sizeof(*dens));
    mc_sample_kde(n, pts, std, down, dens);
    fp = fopen(out_path, "wb");
    if (!fp || fwrite(dens, sizeof(*dens), (size_t)n, fp) != (size_t)n) {
        fprintf(stderr, "cannot write <%s>\n", out_path);
        return 1;
    }
    fclose(fp);
    return 0;
}

static void test_repeat(void)
{
    /* The same input and seed give the same indices; another seed
     * gives another sample. */
    enum { N = 20000 };
    static float cert[N];
    int *a = malloc(N * sizeof(*a)), *b = malloc(N * sizeof(*b));
    int *c = malloc(N * sizeof(*c));
    struct sample_opts o;
    int na = 0, nb = 0, nc = 0, i, same = 1, diff = 0, asc;

    for (i = 0; i < N; i++)
        cert[i] = 0.01 + 0.99 * urand();
    sample_opts_init(&o);
    o.num = 500;
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, a, &na);
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, b, &nb);
    o.seed += 1;
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, c, &nc);
    for (i = 0; i < na && i < nb; i++)
        same &= a[i] == b[i];
    for (i = 0; i < na && i < nc; i++)
        diff |= a[i] != c[i];
    check(na == 500 && nb == 500 && nc == 500, "repeat: 500 of %d each (%d)", N,
          na);
    check(same, "repeat: the same seed gives the same indices");
    check(diff, "repeat: another seed gives another sample");
    asc = 1;
    for (i = 1; i < na; i++)
        asc &= a[i - 1] < a[i];
    check(asc, "repeat: the indices come out ascending");
    free(a);
    free(b);
    free(c);
}

static void test_counts(void)
{
    enum { N = 1000 };
    static float cert[N];
    int *idx = malloc(N * sizeof(*idx));
    struct sample_opts o;
    int n = 0, i;

    for (i = 0; i < N; i++)
        cert[i] = 0.5f;
    sample_opts_init(&o);
    o.num = 100;
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, idx, &n);
    check(n == 100, "counts: num=100 gives 100 (got %d)", n);
    o.num = 5000;
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, idx, &n);
    check(n == N, "counts: num above n gives n (got %d)", n);
    o.num = 0;
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, idx, &n);
    check(n == 0, "counts: num=0 gives none (got %d)", n);
    /* min_cert drops the low certainties. */
    for (i = 0; i < N; i++)
        cert[i] = i % 2 ? 0.8f : 0.01f;
    o.num = 100;
    o.min_cert = 0.5;
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, idx, &n);
    check(n == 100, "counts: min_cert still fills num (got %d)", n);
    for (i = 0; i < n; i++)
        if (cert[idx[i]] < 0.5f)
            n = -1;
    check(n == 100, "min_cert: every pick is at or above it");
    /* All certainties zero: nothing, not a crash. */
    for (i = 0; i < N; i++)
        cert[i] = 0;
    o.min_cert = 0;
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, idx, &n);
    check(n == 0, "counts: all-zero certainties select nothing (got %d)", n);
    /* A NaN certainty drops out. */
    cert[0] = (float)NAN;
    for (i = 1; i < N; i++)
        cert[i] = 0.5f;
    o.num = N;
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, idx, &n);
    check(n == N - 1, "counts: a NaN certainty drops out (got %d)", n);
    free(idx);
}

static void test_weighted(void)
{
    /* The weighted draw follows the certainties: ten thousand at 0.9
     * against ten thousand at 0.001 must put nearly every pick in the
     * first group (RoMa's sample() in its plain mode). */
    enum { N = 20000, HALF = 10000 };
    static float cert[N];
    int *idx = malloc(N * sizeof(*idx));
    struct sample_opts o;
    int n = 0, i, hi = 0;

    for (i = 0; i < N; i++)
        cert[i] = i < HALF ? 0.9f : 0.001f;
    sample_opts_init(&o);
    o.num = 2000;
    mc_sample(N, NULL, NULL, NULL, NULL, cert, &o, idx, &n);
    for (i = 0; i < n; i++)
        hi += idx[i] < HALF;
    check(n == 2000 && hi * 100 >= 95 * n,
          "weighted: %d of %d picks in the certain group (>= 95%%)", hi, n);
    free(idx);
}

static void test_spread(void)
{
    /* A dense blob over a uniform field, every certainty equal: the
     * weighted draw copies the blob's density, the balanced one
     * down-weights the crowded neighbourhoods (RoMa's KDE) and spreads
     * the picks over the field. Count the picks per 60 x 60 cell of a
     * 10 x 10 grid over the 600 x 600 region: the blob (cells 4 and 5
     * of each axis) must hold a smaller share of the balanced picks
     * than of the weighted ones, and the balanced variance must be
     * the smaller. */
    enum { N = 6000, BLOB = 4000 };
    static float x[N], y[N], cert[N];
    int *idxw = malloc(N * sizeof(*idxw)), *idxb = malloc(N * sizeof(*idxb));
    struct sample_opts o;
    int nw = 0, nb = 0, i, k, cw_blob = 0, cb_blob = 0;
    double mw = 0, mb = 0, vw = 0, vb = 0;
    static int cw[100], cb[100];

    rng = 5551212;
    for (i = 0; i < N; i++) {
        if (i < BLOB) { /* the blob: 100 x 100 at the centre */
            x[i] = (float)(250.0 + 100.0 * urand());
            y[i] = (float)(250.0 + 100.0 * urand());
        }
        else { /* the field: the whole region */
            x[i] = (float)(600.0 * urand());
            y[i] = (float)(600.0 * urand());
        }
        cert[i] = 1.0f;
    }
    sample_opts_init(&o);
    o.num = 500;
    mc_sample(N, x, y, x, y, cert, &o, idxw, &nw);
    o.balanced = 1;
    o.kde_down = 1;
    mc_sample(N, x, y, x, y, cert, &o, idxb, &nb);
    memset(cw, 0, sizeof(cw));
    memset(cb, 0, sizeof(cb));
    for (i = 0; i < nw; i++)
        cw[(int)(y[idxw[i]] / 60) * 10 + (int)(x[idxw[i]] / 60)]++;
    for (i = 0; i < nb; i++)
        cb[(int)(y[idxb[i]] / 60) * 10 + (int)(x[idxb[i]] / 60)]++;
    for (k = 0; k < 100; k++) {
        mw += cw[k];
        mb += cb[k];
    }
    mw /= 100;
    mb /= 100;
    for (k = 0; k < 100; k++) {
        int col = k % 10, row = k / 10;

        vw += (cw[k] - mw) * (cw[k] - mw);
        vb += (cb[k] - mb) * (cb[k] - mb);
        if (col >= 4 && col <= 5 && row >= 4 && row <= 5) {
            cw_blob += cw[k];
            cb_blob += cb[k];
        }
    }
    check(nw == 500 && nb == 500, "spread: 500 picks each (%d, %d)", nw, nb);
    check(cb_blob * 4 < cw_blob,
          "spread: the blob holds %d of %d balanced picks against %d of "
          "%d weighted",
          cb_blob, nb, cw_blob, nw);
    check(vb * 2 < vw,
          "spread: the balanced draw is the plainer one "
          "(variance %.1f against %.1f)",
          vb / 100, vw / 100);
    free(idxw);
    free(idxb);
}

static void test_isolated(void)
{
    /* A dense blob of less certain matches and one far-away certain
     * match: the weighted draw reaches the lone match (its certainty
     * outweighs the blob's), the balanced mode drops it (its KDE
     * density is below RoMa's 10: no near neighbours to back it). */
    enum { N = 401 };
    static float x[N], y[N], cert[N];
    int *idxw = malloc(N * sizeof(*idxw)), *idxb = malloc(N * sizeof(*idxb));
    struct sample_opts o;
    int nw = 0, nb = 0, i, iso_w = 0, iso_b = 0;

    rng = 424242;
    for (i = 0; i < N - 1; i++) {
        x[i] = (float)(100.0 + 5.0 * urand());
        y[i] = (float)(100.0 + 5.0 * urand());
        cert[i] = 0.001f;
    }
    x[N - 1] = 900;
    y[N - 1] = 900;
    cert[N - 1] = 1.0f;
    sample_opts_init(&o);
    o.num = 50;
    mc_sample(N, x, y, x, y, cert, &o, idxw, &nw);
    o.balanced = 1;
    o.kde_down = 1;
    mc_sample(N, x, y, x, y, cert, &o, idxb, &nb);
    for (i = 0; i < nw; i++)
        iso_w += idxw[i] == N - 1;
    for (i = 0; i < nb; i++)
        iso_b += idxb[i] == N - 1;
    check(nw == 50 && nb == 50, "isolated: 50 picks each (%d, %d)", nw, nb);
    check(iso_w >= 1,
          "isolated: the weighted draw reaches the lone match "
          "(%d of %d)",
          iso_w, nw);
    check(!iso_b, "isolated: the balanced mode drops the lone match (%d of %d)",
          iso_b, nb);
    free(idxw);
    free(idxb);
}

int main(int argc, char **argv)
{
    if (argc == 4 && !strcmp(argv[1], "--dump-kde"))
        return dump_kde(argv[2], argv[3]);
    test_repeat();
    test_counts();
    test_weighted();
    test_spread();
    test_isolated();
    printf("%d failure(s)\n", failures);
    return failures > 0;
}