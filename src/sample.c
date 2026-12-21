/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Dense field to matches, RoMa's way (RegressionMatcher
 *               .sample, sample_mode "threshold_balanced"): certainty
 *               saturation, a certainty-weighted draw without
 *               replacement, a KDE of the drawn matches that
 *               down-weights the dense and suppresses the isolated, and
 *               the final draw. Seeded, so a sample repeats.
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

#include "sample.h"

void sample_opts_init(struct sample_opts *o)
{
    o->num = 5000;
    o->min_cert = 0;
    o->thresh = 0.05;
    o->balanced = 0;
    o->kde_std = 0.1;
    o->kde_down = 8;
    o->seed = 0x5EED1221u;
}

/* splitmix64 (Steele et al.): one seeded 64-bit stream, keyed by the
 * candidate's position, so the draws do not depend on how the
 * candidates are grouped. */
static uint64_t sm64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* A uniform draw in (0, 1] from the stream at position i. */
static double u01(unsigned seed, int i)
{
    return 1.0 - (double)(sm64((uint64_t)seed + (uint64_t)i) >> 11) *
                     (1.0 / 9007199254740992.0);
}

struct skey {
    double k; /* log(u) / weight: larger draws first (A-Res). */
    int32_t i;
};

static int skey_cmp(const void *a, const void *b)
{
    const struct skey *x = a, *y = b;

    if (x->k > y->k)
        return -1;
    if (x->k < y->k)
        return 1;
    return x->i < y->i ? -1 : x->i > y->i ? 1 : 0;
}

static int i32_cmp(const void *a, const void *b)
{
    return *(const int32_t *)a < *(const int32_t *)b   ? -1
           : *(const int32_t *)a > *(const int32_t *)b ? 1
                                                       : 0;
}

/* Weighted draws without replacement (the Efraimidis-Spirakis A-Res
 * algorithm, on log keys so tiny weights do not underflow): of n
 * candidates of positive weight, return k candidate indices, the k
 * largest log(u_i) / w_i. torch.multinomial's replacement-free draws,
 * for a seed that repeats. */
static int ares_select(int n, const double *w, unsigned seed, int k,
                       int32_t *out)
{
    struct skey *keys;
    int i, nk = 0;

    if (n <= 0 || k <= 0)
        return 0;
    keys = mc_malloc((size_t)n * sizeof(*keys));
    for (i = 0; i < n; i++)
        if (w[i] > 0) {
            keys[nk].k = log(u01(seed, i)) / w[i];
            keys[nk].i = i;
            nk++;
        }
    if (nk == 0) {
        mc_free(keys);
        return 0;
    }
    qsort(keys, (size_t)nk, sizeof(*keys), skey_cmp);
    if (k > nk)
        k = nk;
    for (i = 0; i < k; i++)
        out[i] = keys[i].i;
    mc_free(keys);
    return k;
}

void mc_sample_kde(int n, const float *pts, double std, int down,
                   double *density)
{
    double lo[4], inv[4];
    double *np;
    double s2;
    int i, j, axis;

    if (n <= 0)
        return;
    if (down < 1)
        down = 1;
    for (axis = 0; axis < 4; axis++) {
        double a = pts[axis], b = a;

        for (i = 1; i < n; i++) {
            double v = pts[4 * (size_t)i + axis];

            if (v < a)
                a = v;
            if (v > b)
                b = v;
        }
        lo[axis] = a;
        inv[axis] = b > a ? 1.0 / (b - a) : 0.0;
    }
    np = mc_malloc((size_t)4 * (size_t)n * sizeof(*np));
    for (i = 0; i < n; i++)
        for (axis = 0; axis < 4; axis++)
            np[4 * (size_t)i + axis] =
                ((double)pts[4 * (size_t)i + axis] - lo[axis]) * inv[axis];
    s2 = 2.0 * std * std;
#pragma omp parallel for schedule(static)
    for (i = 0; i < n; i++) {
        const double *pi = np + 4 * (size_t)i;
        double sum = 0;

        /* The references are the rows taken every down-th one, RoMa's
         * x[::down]; a point outside them misses its own term, as in
         * RoMa's KDE. */
        for (j = 0; j < n; j += down) {
            const double *pj = np + 4 * (size_t)j;
            double d0 = pi[0] - pj[0], d1 = pi[1] - pj[1];
            double d2 = pi[2] - pj[2], d3 = pi[3] - pj[3];

            sum += exp(-(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) / s2);
        }
        density[i] = sum;
    }
    mc_free(np);
}

void mc_sample(int n, const float *x1, const float *y1, const float *x2,
               const float *y2, const float *cert, const struct sample_opts *o,
               int *idx, int *n_out)
{
    struct sample_opts def;
    double *w;
    int32_t *kept, *draw, *draw2;
    int nk = 0, i, k1, nn = 0;

    sample_opts_init(&def);
    if (!o)
        o = &def;
    if (o->num < 0)
        mc_fatal(_("sample num= must not be negative"));
    if (o->kde_std <= 0)
        mc_fatal(_("sample kde_std= must be positive"));
    if (o->min_cert < 0 || o->min_cert > 1)
        mc_fatal(_("sample min_cert= must lie in 0..1"));
    if (o->thresh <= 0 || o->thresh > 1)
        mc_fatal(_("sample thresh= must lie in 0..1"));
    if (!cert)
        mc_fatal(_("sample needs the certainties"));
    if (o->balanced && (!x1 || !y1 || !x2 || !y2))
        mc_fatal(_("the balanced sample needs the match coordinates"));
    *n_out = 0;
    if (n <= 0 || o->num == 0)
        return;

    /* The candidates: certainties at or above min_cert (a NaN cert
     * fails the comparison and drops out). */
    kept = mc_malloc((size_t)n * sizeof(*kept));
    for (i = 0; i < n; i++)
        if (cert[i] >= o->min_cert)
            kept[nk++] = i;
    if (nk == 0) {
        mc_free(kept);
        return;
    }

    /* RoMa's saturation: above the threshold the certainties are all
     * one, so the draw ranks the rest by certainty alone. */
    w = mc_malloc((size_t)nk * sizeof(*w));
    for (i = 0; i < nk; i++) {
        double c = cert[kept[i]];

        if (c < 0)
            c = 0;
        if (o->balanced && c > o->thresh)
            c = 1;
        w[i] = c;
    }

    /* The first draw: num (balanced: 4 x num, RoMa's expansion
     * factor) of the candidates, without replacement, by certainty. */
    draw = mc_malloc((size_t)nk * sizeof(*draw));
    if (o->balanced) {
        long long want = 4LL * o->num;

        k1 = want > nk ? nk : (int)want;
    }
    else
        k1 = o->num;
    nn = ares_select(nk, w, o->seed, k1, draw);
    if (nn == 0) {
        mc_warning(_("sample: every certainty is zero, nothing selected"));
        mc_free(kept);
        mc_free(w);
        mc_free(draw);
        return;
    }

    /* The balance: the KDE of the drawn matches ranks them by how
     * crowded their neighbourhood is; p = 1 / (density + 1) spreads
     * the draw over the image, and the density < 10 rule drops the
     * matches with no near neighbours to back them (RoMa: "at least 10
     * perfect neighbours, or around 100 ok ones"). */
    if (o->balanced) {
        float *pts;
        double *dens, *p;
        unsigned seed2;
        int k2;

        pts = mc_malloc((size_t)4 * (size_t)nn * sizeof(*pts));
        for (i = 0; i < nn; i++) {
            int c = kept[draw[i]];

            pts[4 * (size_t)i] = x1[c];
            pts[4 * (size_t)i + 1] = y1[c];
            pts[4 * (size_t)i + 2] = x2[c];
            pts[4 * (size_t)i + 3] = y2[c];
        }
        dens = mc_malloc((size_t)nn * sizeof(*dens));
        p = mc_malloc((size_t)nn * sizeof(*p));
        mc_sample_kde(nn, pts, o->kde_std, o->kde_down < 1 ? 1 : o->kde_down,
                      dens);
        for (i = 0; i < nn; i++)
            p[i] = dens[i] < 10 ? 1e-7 : 1.0 / (dens[i] + 1.0);
        mc_free(pts);
        mc_free(dens);
        /* The second draw reseeds from the first stream's state, so
         * the two draws do not share their uniforms. */
        seed2 = (unsigned)(sm64((uint64_t)o->seed) & 0xFFFFFFFFu);
        draw2 = mc_malloc((size_t)nn * sizeof(*draw2));
        k2 = o->num > nn ? nn : o->num;
        nn = ares_select(nn, p, (unsigned)seed2, k2, draw2);
        /* Two levels of indirection: the second draw picks positions
         * in the first draw's result, which holds positions in kept;
         * the tail of mc_sample maps those to the original indices. */
        for (i = 0; i < nn; i++)
            draw2[i] = draw[draw2[i]];
        for (i = 0; i < nn; i++)
            draw[i] = draw2[i];
        mc_free(draw2);
        mc_free(p);
    }

    /* Ascending original indices, so the sample reads in image order. */
    draw = mc_realloc(draw, (size_t)nn * sizeof(*draw));
    for (i = 0; i < nn; i++)
        draw[i] = kept[draw[i]];
    qsort(draw, (size_t)nn, sizeof(*draw), i32_cmp);
    for (i = 0; i < nn; i++)
        idx[i] = draw[i];
    *n_out = nn;
    mc_debug(3, "sample: %d of %d cells selected", nn, n);
    mc_free(kept);
    mc_free(w);
    mc_free(draw);
}