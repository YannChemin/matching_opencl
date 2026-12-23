/* SPDX-License-Identifier: Unlicense
 * golden_check.c — a real-imagery search golden (TODO.md §11 row 5).
 *
 * What this pins that nothing else here does. search_check.c is 18 150
 * window-plan and merge cases on synthetic images, and api_check.c's
 * end-to-end runs are synthetic pairs: neither ever reads a photograph.
 * The addon's expeSiteAlpha_lidar goldens cannot serve — its drone-to-LiDAR
 * pairs there have no mode (DISK keeps 16 of 1160 as inliers), so a model
 * fitted to them pins nothing. This is a chip of a real orthophoto searched
 * inside the scene around it, on ground truth from the two files' own
 * geotransforms: the chip's true cell inside the reference is known, so the
 * fitted model has an answer to be checked against, not just a residual.
 *
 * The pair stays out of git (.gitignore). It is derived from IGN BD ORTHO
 * imagery, licence Ouverte, fetched by the caller; the builder is
 * tests/pairs/build_real_pair.py, and it writes the two raw dumps plus
 * pair.txt beside this repository's tests/golden/pairs/<name>/. Without
 * them the check says NOT RUN and exits 2 — an exit code of its own, so a
 * missing pair is never mistaken for a pass, nor for a library bug.
 *
 * Usage: golden_check [pair_dir]   (or MATCHCL_GOLDEN_PAIR=<dir>)
 * Exit: 0 every check passed, 1 a check failed, 2 it did not run.
 */

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "matchcl.h"

/* Where the pair sits when no argument or variable is given. */
#ifndef MATCHCL_GOLDEN_DIR
#define MATCHCL_GOLDEN_DIR "tests/golden/pairs/ortho_chip"
#endif

/* What the fitted model has to reproduce, in cells of the pair (the pair
 * measured here is 0.25 m cells, so 1 cell = 25 cm). RoMa matches dense and
 * the truth is exact to the grid, so these are strict on purpose: the run in
 * doc/pairs.md lands at 0.03 cells (0.8 cm) worst corner, so this is an
 * order of magnitude of headroom, and a fit off by a metre is a bug and not
 * noise. */
#define TOL_CELL_MEDIAN 0.5
#define TOL_CELL_MAX 1.0
/* The pair's two grids are the same, so the model's scale is 1 in both
 * axes. A fit that rescales the chip by more than this is wrong even if it
 * lands in the right place. Measured 1.0002. */
#define SCALE_TOL 0.01
/* Recorded at 800 matches, all 800 inliers. A quarter of it is a fall-over
 * bar, not a passing mark. */
#define MIN_INLIERS 200

static int failures;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            failures++;                                                        \
            fprintf(stderr, "golden_check: FAIL %s:%d: ", __FILE__,            \
                    __LINE__);                                                 \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
        }                                                                      \
    } while (0)

/* The reason for not running, printed the same way every time: NOT RUN, the
 * cause, and what to do about it. Returns 2 for main to exit with. */
static int not_run(const char *what)
{
    printf("golden_check: NOT RUN %s\n", what);
    printf("golden_check:   this golden is not a pass and not a failure. The\n");
    printf("golden_check:   pair is derived from licensed imagery and kept out\n");
    printf("golden_check:   of git; rebuild it with tests/pairs/build_real_pair.py\n");
    printf("golden_check:   (its --help shows the full command) or point\n");
    printf("golden_check:   MATCHCL_GOLDEN_PAIR at a pair of your own: a chip\n");
    printf("golden_check:   of real 8-bit RGB imagery inside a larger scene on\n");
    printf("golden_check:   the same grid, both georeferenced.\n");
    return 2;
}

struct pair {
    char name[128];
    int aw, ah, bw, bh;
    double res_m;
    long truth_dx, truth_dy;
    char sha_a[65], sha_b[65];
};

/* pair.txt is one "key value" per line; see build_real_pair.py. */
static int read_pair(const char *dir, struct pair *p, char *err, size_t errlen)
{
    char path[1040], key[64], val[512];
    FILE *f;

    memset(p, 0, sizeof(*p));
    snprintf(path, sizeof(path), "%.1024s/pair.txt", dir);
    f = fopen(path, "r");
    if (!f) {
        snprintf(err, errlen, "no %.700s (%s)", path, strerror(errno));
        return -1;
    }
    while (fscanf(f, "%63s %511[^\n]", key, val) == 2) {
        if (!strcmp(key, "name"))
            snprintf(p->name, sizeof(p->name), "%.127s", val);
        else if (!strcmp(key, "cols_a"))
            p->aw = atoi(val);
        else if (!strcmp(key, "rows_a"))
            p->ah = atoi(val);
        else if (!strcmp(key, "cols_b"))
            p->bw = atoi(val);
        else if (!strcmp(key, "rows_b"))
            p->bh = atoi(val);
        else if (!strcmp(key, "res_m"))
            p->res_m = atof(val);
        else if (!strcmp(key, "truth_dx"))
            p->truth_dx = atol(val);
        else if (!strcmp(key, "truth_dy"))
            p->truth_dy = atol(val);
        else if (!strcmp(key, "query_sha256"))
            snprintf(p->sha_a, sizeof(p->sha_a), "%.64s", val);
        else if (!strcmp(key, "reference_sha256"))
            snprintf(p->sha_b, sizeof(p->sha_b), "%.64s", val);
        if (fgetc(f) == EOF)
            break;
    }
    fclose(f);
    if (p->aw <= 0 || p->ah <= 0 || p->bw <= 0 || p->bh <= 0 ||
        p->res_m <= 0) {
        snprintf(err, errlen, "%.700s is missing sizes or res_m", path);
        return -1;
    }
    if (p->aw > p->bw || p->ah > p->bh) {
        snprintf(err, errlen,
                 "%.700s: the query (%dx%d) is larger than the reference "
                 "(%dx%d), so it cannot be searched inside it", path, p->aw,
                 p->ah, p->bw, p->bh);
        return -1;
    }
    if (p->truth_dx < 0 || p->truth_dy < 0 ||
        p->truth_dx + p->aw > p->bw || p->truth_dy + p->ah > p->bh) {
        snprintf(err, errlen,
                 "%.700s: the truth puts the chip at (%ld, %ld), outside the "
                 "reference", path, p->truth_dx, p->truth_dy);
        return -1;
    }
    return 0;
}

/* The whole file, exactly want bytes long, or NULL with the reason. The
 * length is checked because a dump from another pair would still read as
 * pixels and only the position assertion would notice, later and less
 * clearly. */
static unsigned char *read_dump(const char *dir, const char *file, long want,
                                char *err, size_t errlen)
{
    char path[1040];
    unsigned char *buf;
    long got;
    FILE *f;

    snprintf(path, sizeof(path), "%.1020s/%.15s", dir, file);
    f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "no %.700s (%s)", path, strerror(errno));
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    got = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (got != want) {
        snprintf(err, errlen, "%.700s is %ld bytes, pair.txt wants %ld", path,
                 got, want);
        fclose(f);
        return NULL;
    }
    buf = malloc((size_t)want);
    if (!buf) {
        snprintf(err, errlen, "out of memory reading %.700s", path);
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)want, f) != (size_t)want) {
        snprintf(err, errlen, "%.700s: short read", path);
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return buf;
}

/* Distance in cells from a projected corner to where the truth says it is. */
static double corner_err(double x, double y, double wx, double wy)
{
    return hypot(x - wx, y - wy);
}

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(int argc, char **argv)
{
    char err[1024], dir[1024];
    struct matchcl_image A, B;
    struct matchcl_ctx_options co;
    struct matchcl_search_options so;
    struct matchcl_estimate_options eo;
    struct matchcl_matches *ms = NULL;
    struct matchcl_estimate *est = NULL;
    struct matchcl_ctx *ctx = NULL;
    matchcl_matcher *roma = NULL;
    struct pair p;
    unsigned char *bufA = NULL, *bufB = NULL;
    double *pts = NULL;
    double wx[4], wy[4], got_x[4], got_y[4], err_cell[4];
    double median, sx, sy, t0, dt;
    long i, n;
    int rc, worst_i = 0;
    const char *env;

    if (argc > 1)
        snprintf(dir, sizeof(dir), "%s", argv[1]);
    else if ((env = getenv("MATCHCL_GOLDEN_PAIR")) && *env)
        snprintf(dir, sizeof(dir), "%s", env);
    else
        snprintf(dir, sizeof(dir), "%s", MATCHCL_GOLDEN_DIR);

    if (read_pair(dir, &p, err, sizeof(err)) != 0) {
        printf("golden_check: %s\n", err);
        return not_run("the pair is not here or not usable.");
    }
    bufA = read_dump(dir, "query.rgb", (long)p.aw * p.ah * 3, err, sizeof(err));
    if (!bufA) {
        printf("golden_check: %s\n", err);
        return not_run("the query dump is not here or not the recorded size.");
    }
    bufB = read_dump(dir, "reference.rgb", (long)p.bw * p.bh * 3, err,
                     sizeof(err));
    if (!bufB) {
        printf("golden_check: %s\n", err);
        free(bufA);
        return not_run("the reference dump is not here or not the recorded size.");
    }

    printf("golden_check: pair %s in %s\n", p.name[0] ? p.name : "?", dir);
    printf("golden_check:   query %dx%d, reference %dx%d, %g m cells\n",
           p.aw, p.ah, p.bw, p.bh, p.res_m);
    printf("golden_check:   truth: the chip sits at cell (%ld, %ld) of the "
           "reference\n", p.truth_dx, p.truth_dy);
    printf("golden_check:   recorded query sha256 %.16s... reference %.16s...\n",
           p.sha_a, p.sha_b);

    matchcl_ctx_options_default(&co);
    co.metamonitor = 0; /* no spool writes from the tests */
    ctx = matchcl_ctx_create(&co, err, sizeof(err));
    if (!ctx) {
        printf("golden_check: no OpenCL device (%s)\n", err);
        free(bufA);
        free(bufB);
        return not_run("there is no OpenCL device to search on.");
    }
    rc = matchcl_matcher_load(ctx, MATCHCL_ROMA, NULL, &roma, err, sizeof(err));
    if (rc == MATCHCL_ENOENT || rc == MATCHCL_EOPTIN) {
        printf("golden_check: no RoMa weights (%s)\n", err);
        matchcl_ctx_destroy(ctx);
        free(bufA);
        free(bufB);
        return not_run("the matcher weights are not installed.");
    }
    if (rc != MATCHCL_OK) {
        CHECK(0, "RoMa load failed: %s", err);
        goto out;
    }
    if (matchcl_image_from_array(bufA, MATCHCL_U8, 3, p.ah, p.aw,
                                 (size_t)p.aw * 3, NULL, &A, err,
                                 sizeof(err)) != MATCHCL_OK ||
        matchcl_image_from_array(bufB, MATCHCL_U8, 3, p.bh, p.bw,
                                 (size_t)p.bw * 3, NULL, &B, err,
                                 sizeof(err)) != MATCHCL_OK) {
        CHECK(0, "the dumps did not become images: %s", err);
        goto out;
    }

    /* What geovision's locate() asks of the same pair (its row 25 golden),
     * so the two goldens describe one run and not two similar ones. */
    matchcl_search_options_default(&so);
    so.match.num = 5000;
    t0 = now_s();
    rc = matchcl_search(roma, &A, &B, &so, &ms, err, sizeof(err));
    dt = now_s() - t0;
    if (rc != MATCHCL_OK) {
        CHECK(0, "search failed: %s", err);
        goto out;
    }
    n = ms->n;
    printf("golden_check:   %ld matches in %.1f s (a timing here carries "
           "about +-35%%: TODO.md §5)\n", n, dt);
    if (n < MIN_INLIERS) {
        CHECK(0, "only %ld matches: the pair or the matcher is not what this "
                 "golden was cut from", n);
        goto out;
    }

    pts = malloc(sizeof(double) * 4 * (size_t)n);
    if (!pts) {
        CHECK(0, "out of memory for %ld points", n);
        goto out;
    }
    for (i = 0; i < n; i++) {
        pts[4 * i] = ms->x1[i];
        pts[4 * i + 1] = ms->y1[i];
        pts[4 * i + 2] = ms->x2[i];
        pts[4 * i + 3] = ms->y2[i];
    }
    matchcl_estimate_options_default(&eo);
    eo.model = MATCHCL_AFFINE;
    eo.method = MATCHCL_SUPERANSAC;
    eo.threshold = 12.0; /* cells; the pair is 0.25 m, so 3 m */
    rc = matchcl_estimate(pts, (int)n, ms->cost, &eo, &est, err, sizeof(err));
    if (rc != MATCHCL_OK) {
        CHECK(0, "estimate failed: %s", err);
        goto out;
    }
    if (!est->ok) {
        CHECK(0, "no plausible model from %ld matches", n);
        goto out;
    }
    printf("golden_check:   %s fitted on %d points, %d inliers\n",
           matchcl_model_name(est->model.type), est->n, est->ninliers);
    CHECK(est->ninliers >= MIN_INLIERS, "only %d inliers of %ld (this golden "
          "was cut at 800)", est->ninliers, n);

    /* The chip's four corners, mapped into the reference by the fit. The
     * truth is the same four corners of the chip's own rectangle: it sits at
     * cell (truth_dx, truth_dy) of the reference, on the same grid. */
    {
        const double qx[4] = { 0.0, (double)p.aw, (double)p.aw, 0.0 };
        const double qy[4] = { 0.0, 0.0, (double)p.ah, (double)p.ah };

        wx[0] = p.truth_dx;        wy[0] = p.truth_dy;
        wx[1] = p.truth_dx + p.aw; wy[1] = p.truth_dy;
        wx[2] = p.truth_dx + p.aw; wy[2] = p.truth_dy + p.ah;
        wx[3] = p.truth_dx;        wy[3] = p.truth_dy + p.ah;
        for (i = 0; i < 4; i++) {
            if (matchcl_model_apply(&est->model, qx[i], qy[i], &got_x[i],
                                    &got_y[i]) != MATCHCL_OK) {
                CHECK(0, "corner %ld (%.0f, %.0f) did not project", i, qx[i],
                      qy[i]);
                err_cell[i] = 1e9;
                got_x[i] = got_y[i] = 0.0;
                continue;
            }
            err_cell[i] = corner_err(got_x[i], got_y[i], wx[i], wy[i]);
            printf("golden_check:   corner %ld (%.0f, %.0f) -> (%.2f, %.2f), "
                   "truth (%.0f, %.0f): %.2f cells = %.2f m\n", i, qx[i], qy[i],
                   got_x[i], got_y[i], wx[i], wy[i], err_cell[i],
                   err_cell[i] * p.res_m);
            if (err_cell[i] > err_cell[worst_i])
                worst_i = (int)i;
        }
    }
    {
        double v[4] = { err_cell[0], err_cell[1], err_cell[2], err_cell[3] };
        int a, b;

        for (a = 0; a < 4; a++)
            for (b = a + 1; b < 4; b++)
                if (v[b] < v[a]) {
                    double t = v[a];

                    v[a] = v[b];
                    v[b] = t;
                }
        median = (v[1] + v[2]) / 2.0;
    }
    CHECK(median <= TOL_CELL_MEDIAN, "median corner error %.2f cells > %.2f",
          median, TOL_CELL_MEDIAN);
    CHECK(err_cell[worst_i] <= TOL_CELL_MAX, "worst corner error %.2f cells "
          "> %.2f", err_cell[worst_i], TOL_CELL_MAX);

    /* Same grid on both sides: the fit must not rescale the chip. */
    sx = hypot(got_x[1] - got_x[0], got_y[1] - got_y[0]) / p.aw;
    sy = hypot(got_x[3] - got_x[0], got_y[3] - got_y[0]) / p.ah;
    printf("golden_check:   scale %.4f x %.4f (the two grids are one grid)\n",
           sx, sy);
    CHECK(fabs(sx - 1.0) <= SCALE_TOL, "the fit scales x by %.4f", sx);
    CHECK(fabs(sy - 1.0) <= SCALE_TOL, "the fit scales y by %.4f", sy);

out:
    if (est)
        matchcl_estimate_free(est);
    free(pts);
    if (ms)
        matchcl_matches_free(ms);
    matchcl_image_free(&A);
    matchcl_image_free(&B);
    if (roma)
        matchcl_matcher_free(roma);
    if (ctx)
        matchcl_ctx_destroy(ctx);
    free(bufA);
    free(bufB);

    if (failures) {
        fprintf(stderr, "golden_check: %d failure(s)\n", failures);
        return 1;
    }
    printf("golden_check: ok\n");
    return 0;
}
