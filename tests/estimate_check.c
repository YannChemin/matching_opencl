/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Check of the public robust estimation (src/estimate.c,
 *               P5): the unit checks on synthetic fits (the models and
 *               methods, the inverse, the leave-one-out residuals, the
 *               plausibility, the error paths), and the replay of the
 *               addon's golden point tables. For the goldens whose
 *               merge dropped nothing, points.csv holds exactly the
 *               points the addon's per-tile estimate_points() fitted
 *               (its map coordinates and costs), tile by tile: the
 *               inliers, weights and residuals must come out of
 *               matchcl_estimate again, and the kept counts must match
 *               what the addon logged. CPU only, no OpenCL. Built by
 *               CMake, not installed; exits 1 on any failure.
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

static int failures;

static void check(int ok, const char *fmt, ...)
{
    va_list ap;

    printf("%s ", ok ? "ok  " : "FAIL");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
    if (!ok)
        failures++;
}

/* ------------------------------------------------------------------ */
/* The unit checks. */

static unsigned long long rng = 987654321987654321ULL;

static double urand(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (double)(rng >> 11) * (1.0 / 9007199254740992.0);
}

static double nrand(void)
{
    double u = urand() + 1e-300, v = urand();

    return sqrt(-2 * log(u)) * cos(2 * M_PI * v);
}

static void test_names(void)
{
    static const char *const models[] = {"similarity", "affine", "homography",
                                         "poly2", "poly3"};
    static const char *const methods[] = {"ransac", "magsac", "gcransac",
                                          "superansac"};
    int i, ok = 1;

    for (i = 0; i < MATCHCL_NMODELS; i++)
        if (matchcl_model_parse(models[i]) != i ||
            strcmp(matchcl_model_name((enum matchcl_model)i), models[i]))
            ok = 0;
    for (i = 0; i < MATCHCL_NMETHODS; i++)
        if (matchcl_method_parse(methods[i]) != i ||
            strcmp(matchcl_method_name((enum matchcl_method)i), methods[i]))
            ok = 0;
    check(ok, "names and parse round-trip for the 5 models and 4 methods");
    check(matchcl_model_parse("none") == -1 &&
              matchcl_model_parse("translation") == -1 &&
              matchcl_model_parse(NULL) == -1 &&
              matchcl_method_parse("none") == -1 &&
              matchcl_method_parse("magsac++") == -1 &&
              matchcl_method_parse(NULL) == -1,
          "the addon's \"none\" and unknown names do not parse");
    check(matchcl_model_name((enum matchcl_model)99) == NULL &&
              matchcl_method_name((enum matchcl_method) - 1) == NULL,
          "out-of-range names are NULL");
}

static void test_defaults(void)
{
    struct matchcl_estimate_options o;
    int ok = 1;

    matchcl_estimate_options_default(&o);
    ok = o.model == MATCHCL_AFFINE && o.method == MATCHCL_SUPERANSAC &&
         o.threshold == 0 && o.confidence == 0.99 && o.min_iters == 50 &&
         o.max_iters == 5000 && o.spacing == 0 && o.scale_bound == 2 &&
         o.gc_lambda == 0.1 && o.gc_radius == 20 && o.gc_neighbours == 8 &&
         o.seed == 0x9e3779b97f4a7c15ULL;
    check(ok, "the defaults are the addon's standalone ones (affine, "
              "superansac, no threshold)");
}

/* A known transformation over [0, 1000]^2, Gaussian noise, uniform
 * outliers, as tests/robust_check.c does. */
static void test_synth(void)
{
    enum { NI = 200, NO = 100, N = NI + NO };
    double pts[4 * N];
    struct matchcl_estimate_options o;
    struct matchcl_estimate *e = NULL;
    char err[256];
    int i, ok = 1, worst = 0;
    double wx = 0, wy = 0, errmax = 0;

    /* A similarity: X = 0.9 x - 0.2 y + 40, Y = 0.2 x + 0.9 y - 25. */
    for (i = 0; i < NI; i++) {
        double x = urand() * 1000, y = urand() * 1000;

        pts[4 * i + 0] = x;
        pts[4 * i + 1] = y;
        pts[4 * i + 2] = 0.9 * x - 0.2 * y + 40 + nrand() * 0.3;
        pts[4 * i + 3] = 0.2 * x + 0.9 * y - 25 + nrand() * 0.3;
    }
    for (i = NI; i < N; i++) {
        double x = urand() * 1000, y = urand() * 1000;

        pts[4 * i + 0] = x;
        pts[4 * i + 1] = y;
        /* Far outside the model's range over the domain: no outlier
         * lands near the model by chance. */
        pts[4 * i + 2] = 1500 + urand() * 500;
        pts[4 * i + 3] = 1500 + urand() * 500;
    }
    matchcl_estimate_options_default(&o);
    o.method = MATCHCL_MAGSAC;
    o.threshold = 2.7;
    err[0] = 0;
    check(matchcl_estimate(pts, N, NULL, &o, &e, err, sizeof(err)) ==
                  MATCHCL_OK &&
              e,
          "the estimate call succeeds (%s)", err);
    if (!e)
        return;
    check(e->ok && e->ninliers >= NI - 10,
          "magsac finds the model and most inliers (%d of %d, %d iters)",
          e->ninliers, N, e->iters);
    for (i = 0; i < N; i++) {
        int in = e->inlier[i];

        if (in) {
            worst = i >= NI;
            if (fabs(e->residual[i]) > 2.7 + 1e-9)
                ok = 0;
            if (!(e->weight[i] > 0))
                ok = 0;
        }
        else if (isfinite(e->residual[i]) && e->residual[i] < 2.7)
            ok = 0;
    }
    check(ok && !worst,
          "the inlier labels separate the noise from the outliers");
    /* The model against the truth over the domain. */
    for (i = 0; i < 25; i++)
        for (int j = 0; j < 25; j++) {
            double x = i * 40.0, y = j * 40.0, X, Y;

            matchcl_model_apply(&e->model, x, y, &X, &Y);
            wx = fmax(wx, fabs(X - (0.9 * x - 0.2 * y + 40)));
            wy = fmax(wy, fabs(Y - (0.2 * x + 0.9 * y - 25)));
            errmax = fmax(errmax, fmax(wx, wy));
        }
    check(errmax < 1.0, "the fitted model is within %.3f of the truth", errmax);
    check(e->has_inverse && e->inverse.type == MATCHCL_AFFINE,
          "the affine model has its inverse");
    {
        double back = 0;

        for (i = 0; i < N; i++) {
            double X, Y, x2, y2;

            matchcl_model_apply(&e->model, pts[4 * i], pts[4 * i + 1], &X, &Y);
            matchcl_model_apply(&e->inverse, X, Y, &x2, &y2);
            back = fmax(back,
                        fmax(fabs(x2 - pts[4 * i]), fabs(y2 - pts[4 * i + 1])));
        }
        check(back < 1e-9, "the inverse maps back to within %.2e", back);
    }
    check(e->loo != NULL, "the affine model has leave-one-out residuals");
    if (e->loo) {
        double m = 0;
        int k = 0;

        for (i = 0; i < N; i++) {
            if (e->inlier[i]) {
                m += e->loo[i];
                k++;
                if (!isfinite(e->loo[i]) || e->loo[i] > 10)
                    ok = 0;
            }
            else if (!isnan(e->loo[i]))
                ok = 0;
        }
        check(ok && k > 0,
              "the inliers' leave-one-out residuals average "
              "%.3f, the outliers' are NAN",
              k ? m / k : 0.0);
    }
    matchcl_estimate_free(e);
}

static void test_models(void)
{
    enum { N = 40 };
    double pts[4 * N];
    struct matchcl_estimate_options o;
    struct matchcl_estimate *e = NULL;
    char err[256];
    int i;

    /* Points on a projective map: X = (x + 0.0002 x y) / (1 + 1e-5 x),
     * Y = y - 0.0001 x y, over [0, 1000]^2 with noise. */
    for (i = 0; i < N; i++) {
        double x = 50 + (i % 8) * 120 + urand() * 20;
        double y = 50 + (i / 8) * 200 + urand() * 20;
        double d = 1 + 1e-5 * x;

        pts[4 * i + 0] = x;
        pts[4 * i + 1] = y;
        pts[4 * i + 2] = (x + 0.0002 * x * y) / d + nrand() * 0.05;
        pts[4 * i + 3] = y - 0.0001 * x * y + nrand() * 0.05;
    }
    matchcl_estimate_options_default(&o);
    o.method = MATCHCL_MAGSAC;
    o.threshold = 1.0;
    o.model = MATCHCL_HOMOGRAPHY;
    err[0] = 0;
    check(matchcl_estimate(pts, N, NULL, &o, &e, err, sizeof(err)) ==
              MATCHCL_OK,
          "the homography call succeeds (%s)", err);
    if (e) {
        check(e->ok && e->has_inverse && e->loo == NULL,
              "the homography fits (%d inliers), has its closed-form "
              "inverse and no leave-one-out",
              e->ninliers);
        if (e->ok) {
            /* The inverse maps the model back onto its own points. */
            double back = 0;
            int i2;

            for (i2 = 0; i2 < N; i2++) {
                double X, Y, x2, y2;

                matchcl_model_apply(&e->model, pts[4 * i2], pts[4 * i2 + 1], &X,
                                    &Y);
                matchcl_model_apply(&e->inverse, X, Y, &x2, &y2);
                back = fmax(back, fmax(fabs(x2 - pts[4 * i2]),
                                       fabs(y2 - pts[4 * i2 + 1])));
            }
            check(back < 1e-6,
                  "the homography inverse maps back to "
                  "within %.2e",
                  back);
        }
        matchcl_estimate_free(e);
    }
    e = NULL;
    o.model = MATCHCL_POLY2;
    err[0] = 0;
    check(matchcl_estimate(pts, N, NULL, &o, &e, err, sizeof(err)) ==
              MATCHCL_OK,
          "the poly2 call succeeds (%s)", err);
    if (e) {
        check(e->ok && !e->has_inverse && e->loo != NULL,
              "poly2 fits (%d inliers), no inverse, leave-one-out "
              "residuals",
              e->ninliers);
        matchcl_estimate_free(e);
    }
    e = NULL;
    o.model = MATCHCL_POLY3;
    err[0] = 0;
    check(matchcl_estimate(pts, N, NULL, &o, &e, err, sizeof(err)) ==
              MATCHCL_OK,
          "the poly3 call succeeds (%s)", err);
    if (e) {
        check(e->ok && !e->has_inverse, "poly3 fits (%d inliers), no inverse",
              e->ninliers);
        matchcl_estimate_free(e);
    }
}

static void test_determinism(void)
{
    enum { N = 300 };
    double pts[4 * N];
    struct matchcl_estimate_options o;
    struct matchcl_estimate *a = NULL, *b = NULL;
    char err[256];
    int i, ok = 1;

    for (i = 0; i < N; i++) {
        double x = urand() * 1000, y = urand() * 1000;

        pts[4 * i + 0] = x;
        pts[4 * i + 1] = y;
        pts[4 * i + 2] = 0.5 * x + 0.3 * y + 10 + nrand() * 0.5;
        pts[4 * i + 3] = -0.3 * x + 0.5 * y - 4 + nrand() * 0.5;
        if (i % 5 == 0) {
            pts[4 * i + 2] += 40;
            pts[4 * i + 3] -= 30;
        }
    }
    matchcl_estimate_options_default(&o);
    o.threshold = 3.0;
    matchcl_estimate(pts, N, NULL, &o, &a, err, sizeof(err));
    matchcl_estimate(pts, N, NULL, &o, &b, err, sizeof(err));
    check(a && b && a->ok && b->ok && a->iters == b->iters &&
              a->ninliers == b->ninliers,
          "the same input and seed give the same fit (%d, %d iters)",
          a ? a->ninliers : -1, a ? a->iters : -1);
    if (a && b) {
        for (i = 0; i < N; i++)
            if (a->inlier[i] != b->inlier[i] ||
                a->residual[i] != b->residual[i] ||
                a->weight[i] != b->weight[i])
                ok = 0;
        check(ok, "point by point identical");
    }
    o.seed = 42;
    matchcl_estimate_free(b);
    b = NULL;
    matchcl_estimate(pts, N, NULL, &o, &b, err, sizeof(err));
    /* Another sampling of the same clean points converges on the same
     * model: what matters is that the seed does not change the fit. */
    check(a && b && a->ok && b->ok && a->ninliers == b->ninliers &&
              memcmp(a->inlier, b->inlier, N) == 0,
          "another seed still finds the same fit (%d inliers)",
          b ? b->ninliers : -1);
    matchcl_estimate_free(a);
    matchcl_estimate_free(b);
}

static void test_errors(void)
{
    double pts[8];
    float cost[2];
    struct matchcl_estimate_options o;
    struct matchcl_estimate *e = (void *)1;
    char err[256];
    int rc;

    matchcl_estimate_options_default(&o);
    o.threshold = 2.0;
    for (int i = 0; i < 2; i++) {
        pts[4 * i] = 100.0 * i;
        pts[4 * i + 1] = 50.0;
        pts[4 * i + 2] = 100.0 * i + 5;
        pts[4 * i + 3] = 55.0;
    }
    cost[0] = 0.5f;
    cost[1] = 0.25f;

    err[0] = 0;
    rc = matchcl_estimate(pts, -1, NULL, &o, &e, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && !e && err[0], "n < 0: EINVAL and a message");
    err[0] = 0;
    rc = matchcl_estimate(NULL, 4, NULL, &o, &e, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && !e, "NULL points: EINVAL");
    e = (void *)1;
    pts[2] = NAN;
    err[0] = 0;
    rc = matchcl_estimate(pts, 2, NULL, &o, &e, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && !e && strstr(err, "not finite"),
          "a NaN coordinate: EINVAL, the message says so (%s)", err);
    pts[2] = 105.0;
    err[0] = 0;
    rc = matchcl_estimate(pts, 2, cost, &o, &e, err, sizeof(err));
    check(rc == MATCHCL_OK && e && !e->ok,
          "too few points: a result, not "
          "an error (ok = %d)",
          e ? e->ok : -1);
    if (e) {
        check(e->ninliers == 0 && isinf(e->residual[0]) &&
                  isinf(e->residual[1]) && e->weight[0] == 0 &&
                  e->weight[1] == 0 && e->loo == NULL && e->iters == 0,
              "every point an outlier: infinite residual, zero weight, "
              "no leave-one-out");
        matchcl_estimate_free(e);
    }
    e = (void *)1;
    cost[0] = NAN;
    err[0] = 0;
    rc = matchcl_estimate(pts, 2, cost, &o, &e, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && !e && strstr(err, "not finite"),
          "a NaN cost: EINVAL (%s)", err);
    cost[0] = 0.5f;
    err[0] = 0;
    o.threshold = 0;
    rc = matchcl_estimate(pts, 2, cost, &o, &e, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && !e && strstr(err, "threshold"),
          "threshold = 0: EINVAL, the message says so (%s)", err);
    o.threshold = 2.0;
    o.method = MATCHCL_NMETHODS;
    err[0] = 0;
    rc = matchcl_estimate(pts, 2, cost, &o, &e, err, sizeof(err));
    check(rc == MATCHCL_EINVAL && !e && strstr(err, "method"),
          "a method out of range: EINVAL (%s)", err);
    o.method = MATCHCL_SUPERANSAC;
    err[0] = 0;
    rc = matchcl_estimate(pts, 0, NULL, &o, &e, err, sizeof(err));
    check(rc == MATCHCL_OK && e && e->ok == 0 && e->n == 0 && e->ninliers == 0,
          "no points at all: an empty result");
    matchcl_estimate_free(e);
    matchcl_estimate_free(NULL);
    check(1, "free(NULL) is a no-op");
    err[0] = 0;
    rc = matchcl_estimate(pts, 2, NULL, &o, NULL, err, sizeof(err));
    check(rc == MATCHCL_EINVAL, "a NULL result pointer: EINVAL");
}

static void test_plausible(void)
{
    enum { N = 8 };
    double pts[4 * N];
    struct matchcl_estimate_options o;
    struct matchcl_estimate *e = NULL;
    char err[256];
    int i;

    /* The identity, then a x10 scale: plausible, then not. */
    for (i = 0; i < N; i++) {
        double x = 100.0 * (i % 4), y = 100.0 * (i / 4);

        pts[4 * i + 0] = x;
        pts[4 * i + 1] = y;
        pts[4 * i + 2] = x;
        pts[4 * i + 3] = y;
    }
    matchcl_estimate_options_default(&o);
    o.threshold = 1.0;
    o.model = MATCHCL_SIMILARITY;
    matchcl_estimate(pts, N, NULL, &o, &e, err, sizeof(err));
    check(e && e->ok && matchcl_model_plausible(&e->model, 150, 150, 2) &&
              !matchcl_model_plausible(NULL, 0, 0, 2) &&
              !matchcl_model_plausible(&e->model, 150, 150, 0.5),
          "the identity is plausible at bound 2, not below 1");
    matchcl_estimate_free(e);
    e = NULL;
    for (i = 0; i < N; i++)
        pts[4 * i + 2] *= 10, pts[4 * i + 3] *= 10;
    /* A x10 scale is beyond the fit's own plausibility bound (2), so
     * the fit must be told to look that far: this checks the public
     * matchcl_model_plausible, not the fit's acceptance. */
    o.scale_bound = 100;
    matchcl_estimate(pts, N, NULL, &o, &e, err, sizeof(err));
    check(e && e->ok && !matchcl_model_plausible(&e->model, 150, 150, 2) &&
              matchcl_model_plausible(&e->model, 150, 150, 20),
          "a x10 scale is not plausible at bound 2, is at bound 20");
    matchcl_estimate_free(e);
    check(matchcl_model_apply(NULL, 0, 0, &(double){0}, &(double){0}) ==
              MATCHCL_EINVAL,
          "apply on a NULL model: EINVAL");
}

/* ------------------------------------------------------------------ */
/* The golden replay: the addon's per-tile estimates, again. */

struct grow {
    double pts[4];
    float cost;
    int tile;
    double weight, residual;
    int has_residual, inlier;
};

static char *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    char *s;
    long n;

    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    s = malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        fclose(f);
        return NULL;
    }
    s[n] = 0;
    fclose(f);
    return s;
}

/* The value of "key": number in a JSON object (the goldens' meta.json
 * writes it as "nsres": 10.0). */
static int json_number(const char *s, const char *key, double *out)
{
    char pat[64];
    const char *p;

    snprintf(pat, sizeof(pat), "\"%s\"", key);
    p = strstr(s, pat);
    if (!p)
        return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == ':')
        p++;
    *out = strtod(p, NULL);
    return 1;
}

/* "Per tile (superansac, affine model, threshold 0.36): 16 of 2048
 * matches kept". */
static int parse_tile_log(const char *log, struct matchcl_estimate_options *o,
                          double *thr, int *kept)
{
    const char *p = strstr(log, "Per tile (");
    char method[32], model[32];

    if (!p)
        return 0;
    /* %lf, not %g: this machine's sscanf treats a bare %g as a float
     * conversion (4 bytes), which corrupts a double argument. */
    if (sscanf(p, "Per tile (%31[a-z], %31[a-z] model, threshold %lf): %d",
               method, model, thr, kept) != 4)
        return 0;
    o->method = (enum matchcl_method)matchcl_method_parse(method);
    o->model = (enum matchcl_model)matchcl_model_parse(model);
    return o->method >= 0 && o->model >= 0;
}

/* The CSV's fields, split manually (strtok would collapse the empty
 * trailing ones). A field always exists, possibly empty; the callers
 * bound the count. */
static void csv_field(char **p, char *out, size_t outlen)
{
    char *s = *p, *c = strchr(s, ',');
    size_t n = c ? (size_t)(c - s) : strlen(s);

    if (n >= outlen)
        n = outlen - 1;
    memcpy(out, s, n);
    out[n] = 0;
    *p = c ? c + 1 : s + n;
}

static void replay(const char *root, const char *name)
{
    char path[512], meta_path[512], log_path[512], csv_path[512];
    char *meta, *log, *csv, *line, *save;
    struct matchcl_estimate_options o;
    double nsres = 0, ewres = 0, thr = 0, cell;
    int kept = -1, i, j, ok;
    struct grow *rows = NULL;
    int nrows = 0, cap = 0;
    static const char *const want[17] = {
        "cat",    "src_east", "src_north", "ref_east", "ref_north", "dx",
        "dy",     "shift",    "dist",      "tile",     "refined",   "matches",
        "weight", "residual", "inlier",    "sd",       "cycle"};

    snprintf(path, sizeof(path), "%s/%s", root, name);
    snprintf(meta_path, sizeof(path), "%s/meta.json", path);
    snprintf(log_path, sizeof(path), "%s/stderr.log", path);
    snprintf(csv_path, sizeof(path), "%s/points.csv", path);
    meta = read_file(meta_path);
    log = read_file(log_path);
    csv = read_file(csv_path);
    if (!meta || !log || !csv) {
        printf("skip %s (no golden at %s)\n", name, path);
        free(meta);
        free(log);
        free(csv);
        return;
    }
    matchcl_estimate_options_default(&o);
    ok = json_number(meta, "nsres", &nsres) &&
         json_number(meta, "ewres", &ewres) &&
         parse_tile_log(log, &o, &thr, &kept);
    if (!ok) {
        check(0, "%s: meta.json and stderr.log carry the fit's settings", name);
        goto out;
    }
    cell = sqrt(ewres * nsres); /* the addon's cell, map units */
    o.threshold = thr;
    o.spacing = 8 * cell;
    o.gc_radius = 20 * cell;

    /* The header, then the rows. */
    line = strtok_r(csv, "\n", &save);
    if (!line)
        goto out;
    {
        char *p = line;
        char field[64];
        int k = 0;

        /* The columns, in the addon's order (the rows are read by
         * position below). */
        while (k < 17) {
            csv_field(&p, field, sizeof(field));
            if (strcmp(field, want[k]) != 0)
                break;
            k++;
        }
        if (k < 17) {
            check(0,
                  "%s: points.csv has the addon's columns (found \"%s\" "
                  "where \"%s\" belongs)",
                  name, line, want[k]);
            goto out;
        }
    }
    while ((line = strtok_r(NULL, "\n", &save))) {
        char *p = line;
        char field[64];
        struct grow g;
        int k = 0;

        if (!line[0])
            continue;
        memset(&g, 0, sizeof(g));
        while (k < 17) {
            csv_field(&p, field, sizeof(field));
            switch (k) {
            case 1:
                g.pts[0] = strtod(field, NULL);
                break;
            case 2:
                g.pts[1] = strtod(field, NULL);
                break;
            case 3:
                g.pts[2] = strtod(field, NULL);
                break;
            case 4:
                g.pts[3] = strtod(field, NULL);
                break;
            case 8:
                g.cost = (float)strtod(field, NULL);
                break;
            case 9:
                g.tile = atoi(field);
                break;
            case 12:
                g.weight = strtod(field, NULL);
                break;
            case 13:
                g.has_residual = field[0] != 0;
                g.residual = strtod(field, NULL);
                break;
            case 14:
                g.inlier = atoi(field);
                break;
            }
            k++;
        }
        if (nrows == cap) {
            cap = cap ? cap * 2 : 64;
            rows = realloc(rows, (size_t)cap * sizeof(*rows));
        }
        rows[nrows++] = g;
    }
    {
        double n_points = 0;

        if (json_number(meta, "n_points", &n_points) && nrows != (int)n_points)
            check(0, "%s: %d rows read, meta.json says %g", name, nrows,
                  n_points);
        else
            check(nrows > 0, "%s: %d rows read, as meta.json says", name,
                  nrows);
    }

    /* Tile by tile, as the addon fitted them. */
    {
        int *tiles = malloc((size_t)nrows * sizeof(*tiles));
        struct matchcl_estimate *e = NULL;
        double *pts = NULL;
        float *cost = NULL;
        char err[256];
        int nt = 0, t, sum_kept = 0, bad_in = 0, bad_w = 0, bad_r = 0,
            bad_ok = 0, n = 0;

        for (i = 0; i < nrows; i++) {
            for (t = 0; t < nt; t++)
                if (tiles[t] == rows[i].tile)
                    break;
            if (t == nt)
                tiles[nt++] = rows[i].tile;
        }
        for (t = 0; t < nt; t++) {
            int k = 0;

            for (i = 0; i < nrows; i++)
                if (rows[i].tile == tiles[t])
                    k++;
            pts = realloc(pts, (size_t)(4 * k + 4) * sizeof(*pts));
            cost = realloc(cost, (size_t)(k + 1) * sizeof(*cost));
            n = 0;
            for (i = 0; i < nrows; i++)
                if (rows[i].tile == tiles[t]) {
                    memcpy(pts + 4 * (size_t)n, rows[i].pts, 4 * sizeof(*pts));
                    cost[n] = rows[i].cost;
                    n++;
                }
            matchcl_estimate_free(e);
            e = NULL;
            if (matchcl_estimate(pts, n, cost, &o, &e, err, sizeof(err)) !=
                MATCHCL_OK) {
                check(0, "%s tile %d: the estimate call failed (%s)", name,
                      tiles[t], err);
                continue;
            }
            sum_kept += e->ninliers;
            k = 0;
            for (i = 0; i < nrows; i++) {
                const struct grow *g = &rows[i];
                double dw, dr;

                if (g->tile != tiles[t])
                    continue;
                if ((int)e->inlier[k] != g->inlier)
                    bad_in++;
                dw = fabs(e->weight[k] - g->weight);
                if (dw > 2e-3)
                    bad_w++;
                if (g->has_residual != (isfinite(e->residual[k]) && e->ok))
                    bad_ok++;
                else if (g->has_residual) {
                    dr = fabs(e->residual[k] - g->residual);
                    if (dr > 1e-3 + 1e-6 * fabs(g->residual))
                        bad_r++;
                }
                k++;
            }
        }
        check(sum_kept == kept,
              "%s: %d of %d points kept, as the addon logged (%d)", name,
              sum_kept, nrows, kept);
        check(bad_in == 0, "%s: every inlier label agrees (%d differ)", name,
              bad_in);
        check(bad_w == 0, "%s: every weight agrees to 2e-3 (%d differ)", name,
              bad_w);
        check(bad_ok == 0,
              "%s: residuals present exactly where the addon "
              "computed them (%d differ)",
              name, bad_ok);
        check(bad_r == 0, "%s: every residual agrees to 1e-3 (%d differ)", name,
              bad_r);
        matchcl_estimate_free(e);
        free(tiles);
        free(pts);
        free(cost);
    }
out:
    free(meta);
    free(log);
    free(csv);
    free(rows);
}

int main(int argc, char **argv)
{
    const char *root = argc > 1 ? argv[1] : "tests/golden";

    test_names();
    test_defaults();
    test_synth();
    test_models();
    test_determinism();
    test_errors();
    test_plausible();
    replay(root, "addon_s2_ream__eloftr");
    replay(root, "addon_s2_ream__matchanything");
    replay(root, "addon_s2_ream__roma");
    replay(root, "addon_expeSiteAlpha_lidar__matchanything");
    replay(root, "addon_expeSiteAlpha_lidar__roma");
    printf("%d failure(s)\n", failures);
    return failures > 0;
}