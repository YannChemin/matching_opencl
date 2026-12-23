/****************************************************************************
 *
 * MODULE:       libmatchcl tests
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The P6 public API check: contexts and devices, the
 *               image paths, a matcher load and info, an end-to-end
 *               match over a synthetic shifted texture, the writers and
 *               the estimate over the matches. Links the shared
 *               library and uses matchcl_* symbols only.
 *               The device and weight parts skip (the call still
 *               passes) when this machine has no OpenCL device or no
 *               weights; the rest always runs.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <matchcl.h>

static int failures;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            failures++;                                                        \
            fprintf(stderr, "api_check: FAIL %s:%d: ", __FILE__, __LINE__);    \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
        }                                                                      \
    } while (0)

#define SKIP(...)                                                              \
    do {                                                                       \
        printf("api_check: SKIP: ");                                           \
        printf(__VA_ARGS__);                                                   \
        printf("\n");                                                          \
    } while (0)

/* ---- the parses, the names, the folders ------------------------------ */

static void test_parses(void)
{
    int i;

    for (i = 0; i <= MATCHCL_PROFILE_MAX; i++) {
        const char *name = matchcl_profile_name(i);
        int back;

        if (i == MATCHCL_PROFILE_MAX) {
            CHECK(name == NULL || matchcl_profile_parse(name) < 0,
                  "profile MAX has no name");
            continue;
        }
        CHECK(name && *name, "profile %d has no name", i);
        back = matchcl_profile_parse(name);
        CHECK(back == i, "profile round trip: <%s> gave %d", name, back);
    }
    CHECK(matchcl_profile_parse("IGPU") == MATCHCL_PROFILE_IGPU,
          "profile parse is case-insensitive");
    CHECK(matchcl_profile_parse("bogus") < 0, "unknown profile must fail");
    CHECK(matchcl_profile_parse(NULL) < 0, "NULL profile must fail");

    CHECK(matchcl_precision_parse("fp32") == MATCHCL_FP32, "fp32 parse");
    CHECK(matchcl_precision_parse("FP16") == MATCHCL_FP16, "FP16 parse");
    CHECK(matchcl_precision_parse("bogus") < 0, "unknown precision fails");
    CHECK(matchcl_precision_name(MATCHCL_FP16) &&
              matchcl_precision_parse(matchcl_precision_name(MATCHCL_FP16)) ==
                  MATCHCL_FP16,
          "precision round trip");

    for (i = 0; i < MATCHCL_NMATCHERS; i++) {
        const char *name = matchcl_matcher_name(i);

        CHECK(name && *name, "matcher %d has no name", i);
        CHECK(matchcl_matcher_parse(name) == i,
              "matcher round trip: <%s> gave %d", name,
              matchcl_matcher_parse(name));
    }
    CHECK(matchcl_matcher_parse("bogus") < 0, "unknown matcher fails");
    CHECK(matchcl_matcher_name(MATCHCL_NMATCHERS) == NULL,
          "out-of-range matcher name is NULL");

    CHECK(matchcl_model_parse("similarity") == MATCHCL_SIMILARITY,
          "model parse");
    CHECK(matchcl_method_parse("magsac") == MATCHCL_MAGSAC, "method parse");
    CHECK(matchcl_model_parse("bogus") < 0, "unknown model fails");

    {
        char buf[512];

        matchcl_default_models_dir(buf, sizeof(buf));
        CHECK(buf[0] == '\0' || buf[0] == '/',
              "models dir <%s> is not absolute", buf);
        matchcl_default_models_dir(NULL, 0); /* must not crash */
    }

    {
        char err[256];

        CHECK(matchcl_list_devices(NULL, 4, err, sizeof(err)) < 0,
              "list_devices(NULL) must fail");
        CHECK(err[0], "list_devices(NULL) sets err");
        {
            struct matchcl_device devs[4];
            int n;

            n = matchcl_list_devices(devs, 0, err, sizeof(err));
            CHECK(n < 0, "list_devices(max 0) must fail");
            n = matchcl_list_devices(devs, 4, err, sizeof(err));
            CHECK(n >= 0 && n <= 4, "list_devices gave %d", n);
            if (n > 0)
                CHECK(devs[0].name[0] && devs[0].platform[0],
                      "listed device has empty name or platform");
        }
    }
}

/* ---- the images ------------------------------------------------------- */

static void test_images(void)
{
    char err[256];
    struct matchcl_image img;
    /* 2 x 4, three bands, a caller stride of 14 elements per row. */
    float data[2 * 14];
    unsigned char valid[2 * 4] = {1, 1, 1, 0, 0, 1, 1, 1};
    int r, c, b;

    for (r = 0; r < 2; r++)
        for (c = 0; c < 4; c++)
            for (b = 0; b < 3; b++)
                data[r * 14 + c * 3 + b] = (float)(r * 4 + c) / 10.0f + b;

    /* F32, tight-enough stride: referenced, not copied. */
    CHECK(matchcl_image_from_array(data, MATCHCL_F32, 3, 2, 4, 14, valid, &img,
                                   err, sizeof(err)) == MATCHCL_OK,
          "f32 image: %s", err);
    CHECK(!img.owned && img.data == data && img.valid == valid &&
              img.stride == 14,
          "f32 image must reference the caller's buffer");
    CHECK(img.rows == 2 && img.cols == 4 && img.bands == 3, "image geometry");
    matchcl_image_free(&img); /* referenced: frees nothing */
    CHECK(img.data == data, "image_free must leave a referenced buffer alone");

    /* F32 with a too-small stride: rejected. */
    CHECK(matchcl_image_from_array(data, MATCHCL_F32, 3, 2, 4, 11, NULL, &img,
                                   err, sizeof(err)) == MATCHCL_EINVAL,
          "small stride must fail");
    CHECK(err[0], "small stride sets err");

    /* U8: converted, / 255, owned, tight stride. */
    {
        unsigned char u8[2 * 14];

        for (r = 0; r < 2 * 14; r++)
            u8[r] = (unsigned char)(r * 7);
        CHECK(matchcl_image_from_array(u8, MATCHCL_U8, 1, 2, 4, 14, valid, &img,
                                       err, sizeof(err)) == MATCHCL_OK,
              "u8 image: %s", err);
        CHECK(img.owned && img.stride == 4 && img.bands == 1,
              "u8 image must be converted to tight f32");
        CHECK(fabsf(img.data[0] - 0.0f) < 1e-6f &&
                  fabsf(img.data[4] - 98.0f / 255.0f) < 1e-6f,
              "u8 must divide by 255 (got %f)", (double)img.data[4]);
        matchcl_image_free(&img);
    }

    /* U16: converted, / 65535. */
    {
        unsigned short u16[2 * 14];
        float ref[2 * 12];
        int k;

        for (r = 0; r < 2; r++)
            for (c = 0; c < 4; c++)
                for (b = 0; b < 3; b++) {
                    unsigned short v = (unsigned short)(r * 1000 + c * 37 + b);

                    u16[r * 14 + c * 3 + b] = v;
                    ref[r * 12 + c * 3 + b] = v / 65535.0f;
                }
        CHECK(matchcl_image_from_array(u16, MATCHCL_U16, 3, 2, 4, 14, NULL,
                                       &img, err, sizeof(err)) == MATCHCL_OK,
              "u16 image: %s", err);
        CHECK(img.owned && img.valid == NULL, "u16 image owned, no mask");
        for (k = 0; k < 2 * 12; k++)
            if (fabsf(img.data[k] - ref[k]) > 1e-6f)
                break;
        CHECK(k == 2 * 12, "u16 must divide by 65535");
        matchcl_image_free(&img);
    }

    /* The rejections. */
    CHECK(matchcl_image_from_array(data, MATCHCL_F32, 2, 2, 4, 12, NULL, &img,
                                   err, sizeof(err)) == MATCHCL_EINVAL,
          "bands must be 1 or 3");
    CHECK(matchcl_image_from_array(data, MATCHCL_F32, 3, 0, 4, 12, NULL, &img,
                                   err, sizeof(err)) == MATCHCL_EINVAL,
          "rows must be positive");
    CHECK(matchcl_image_from_array(NULL, MATCHCL_F32, 3, 2, 4, 12, NULL, &img,
                                   err, sizeof(err)) == MATCHCL_EINVAL,
          "data must not be NULL");
    CHECK(matchcl_image_from_array(data, (enum matchcl_dtype)99, 3, 2, 4, 12,
                                   NULL, &img, err,
                                   sizeof(err)) == MATCHCL_EINVAL,
          "unknown dtype must fail");
    matchcl_image_free(NULL); /* must not crash */
}

/* ---- the estimate over matches ---------------------------------------- */

static void test_estimate_matches(void)
{
    char err[256];
    struct matchcl_matches ms;
    struct matchcl_estimate_options eo;
    struct matchcl_estimate *est = NULL;
    double X, Y;
    int i, n = 64;
    double *dbuf = malloc((size_t)n * 4 * sizeof(double));
    float *buf = malloc((size_t)n * sizeof(float));
    double *x1 = dbuf, *y1 = dbuf ? dbuf + n : NULL;
    double *x2 = y1 ? y1 + n : NULL;
    double *y2 = x2 ? x2 + n : NULL;
    float *cost = buf;

    if (!y2 || !cost) {
        CHECK(0, "out of memory in the test itself");
        return;
    }
    for (i = 0; i < n; i++) {
        x1[i] = (i * 37) % 500 + 0.5;
        y1[i] = (i * 53) % 480 + 0.5;
        x2[i] = x1[i] + 13.0; /* a pure translation, exactly */
        y2[i] = y1[i] - 7.0;
        cost[i] = 0.5f;
    }
    ms.n = n;
    ms.x1 = x1;
    ms.y1 = y1;
    ms.x2 = x2;
    ms.y2 = y2;
    ms.cost = cost;
    ms.sd = NULL;
    ms.cycle = NULL;

    matchcl_estimate_options_default(&eo);
    eo.model = MATCHCL_SIMILARITY;
    eo.method = MATCHCL_MAGSAC;
    eo.threshold = 2.0;
    CHECK(matchcl_estimate_matches(&ms, &eo, &est, err, sizeof(err)) ==
              MATCHCL_OK,
          "estimate_matches: %s", err);
    if (est) {
        CHECK(est->ok, "the exact translation must fit: %s", err);
        CHECK(est->n == n && est->ninliers >= n - 2,
              "expected (nearly) all inliers, got %d of %d", est->ninliers,
              est->n);
        CHECK(matchcl_model_apply(&est->model, 100.0, 200.0, &X, &Y) ==
                  MATCHCL_OK,
              "model apply");
        CHECK(fabs(X - 113.0) < 0.5 && fabs(Y - 193.0) < 0.5,
              "the fit must be the translation (13, -7): got (%f, %f)", X, Y);
        CHECK(matchcl_model_plausible(&est->model, 100.0, 200.0, 2.0),
              "the fit must be plausible");
        matchcl_estimate_free(est);
    }
    matchcl_estimate_free(NULL); /* must not crash */

    /* The rejections. */
    CHECK(matchcl_estimate_matches(NULL, NULL, &est, err, sizeof(err)) ==
              MATCHCL_EINVAL,
          "NULL matches must fail");
    ms.n = 3;
    ms.x2 = NULL; /* not whole */
    CHECK(matchcl_estimate_matches(&ms, &eo, &est, err, sizeof(err)) ==
              MATCHCL_EINVAL,
          "incomplete matches must fail");
    free(dbuf);
    free(buf);
}

/* ---- the contexts ------------------------------------------------------ */

struct cb_count {
    int logs, progress;
};

static void log_cb(void *user, int level, const char *msg)
{
    (void)level;
    (void)msg;
    ((struct cb_count *)user)->logs++;
}

static void progress_cb(void *user, double fraction, const char *stage)
{
    (void)fraction;
    (void)stage;
    ((struct cb_count *)user)->progress++;
}

static struct matchcl_ctx *make_ctx(struct cb_count *cb, char *err,
                                    size_t errlen)
{
    struct matchcl_ctx_options co;
    struct matchcl_ctx *ctx;

    matchcl_ctx_options_default(&co);
    co.metamonitor = 0; /* no spool writes from the tests */
    co.log = log_cb;
    co.log_user = cb;
    co.progress = progress_cb;
    co.progress_user = cb;
    ctx = matchcl_ctx_create(&co, err, errlen);
    return ctx;
}

static void test_ctx(void)
{
    char err[256];
    struct cb_count cb = {0, 0};
    struct matchcl_ctx *a, *b;

    a = make_ctx(&cb, err, sizeof(err));
    if (!a) {
        SKIP("no OpenCL device (%s); the device tests are skipped", err);
        return;
    }
    CHECK(matchcl_ctx_device_name(a) && *matchcl_ctx_device_name(a),
          "device name");
    CHECK(matchcl_ctx_platform_name(a) && *matchcl_ctx_platform_name(a),
          "platform name");
    CHECK(matchcl_ctx_profile(a) > MATCHCL_PROFILE_AUTO &&
              matchcl_ctx_profile(a) < MATCHCL_PROFILE_MAX,
          "profile %d out of range", matchcl_ctx_profile(a));
    CHECK(matchcl_ctx_profile_reason(a) && *matchcl_ctx_profile_reason(a),
          "profile reason");

    /* Two contexts in one process: the second gets its own device. */
    b = make_ctx(&cb, err, sizeof(err));
    CHECK(b != NULL, "second context: %s", err);
    if (b) {
        CHECK(b != a, "the two contexts differ");
        matchcl_ctx_destroy(b);
    }
    matchcl_ctx_destroy(a);
    matchcl_ctx_destroy(NULL); /* must not crash */

    /* The options default and the NULL-options path. */
    {
        struct matchcl_ctx_options co;

        matchcl_ctx_options_default(&co);
        CHECK(co.metamonitor == 1, "metamonitor defaults on");
        CHECK(co.device == NULL && co.platform == NULL &&
                  co.profile == MATCHCL_PROFILE_AUTO &&
                  co.precision == MATCHCL_FP32,
              "ctx options default");
    }
}

/* ---- the matcher, the run, the writers --------------------------------- */

#define TEX 512
#define SHIFT_X 13
#define SHIFT_Y (-7)

/* A smooth random texture, and the same texture shifted by (13, -7)
 * with its exposed strips edge-replicated. */
static void make_texture(float *A, float *B)
{
    unsigned int s = 12345u;
    float noise[TEX * TEX], blur[TEX * TEX];
    int x, y, k;

    for (y = 0; y < TEX; y++)
        for (x = 0; x < TEX; x++) {
            s = s * 1103515245u + 12345u;
            noise[y * TEX + x] = (float)((s >> 9) & 0xFFFF) / 65535.0f;
        }
    /* Two box blurs: smooth enough for a detector to latch onto. */
    for (k = 0; k < 2; k++) {
        for (y = 0; y < TEX; y++)
            for (x = 0; x < TEX; x++) {
                float sum = 0;
                int dx, dy, cnt = 0;

                for (dy = -1; dy <= 1; dy++)
                    for (dx = -1; dx <= 1; dx++) {
                        int xx = x + dx, yy = y + dy;

                        if (xx < 0)
                            xx = 0;
                        if (xx >= TEX)
                            xx = TEX - 1;
                        if (yy < 0)
                            yy = 0;
                        if (yy >= TEX)
                            yy = TEX - 1;
                        sum += noise[yy * TEX + xx];
                        cnt++;
                    }
                blur[y * TEX + x] = sum / cnt;
            }
        memcpy(noise, blur, sizeof(noise));
    }
    for (y = 0; y < TEX; y++)
        for (x = 0; x < TEX; x++)
            A[y * TEX + x] = noise[y * TEX + x];
    for (y = 0; y < TEX; y++)
        for (x = 0; x < TEX; x++) {
            int sx = x - SHIFT_X, sy = y - SHIFT_Y;

            if (sx < 0)
                sx = 0;
            if (sx >= TEX)
                sx = TEX - 1;
            if (sy < 0)
                sy = 0;
            if (sy >= TEX)
                sy = TEX - 1;
            B[y * TEX + x] = A[sy * TEX + sx];
        }
}

static int cmp_f(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;

    return (x > y) - (x < y);
}

static float median(float *v, int n)
{
    qsort(v, (size_t)n, sizeof(*v), cmp_f);
    return v[n / 2];
}

/* ---- the run's own memory --------------------------------------------- */

/* VmRSS in kB, or -1 where /proc has no status (not Linux: the caller
 * skips). No valgrind on this machine, and the leak this looks for is far
 * too big to need one. */
static long vm_rss_kib(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long kib = -1;

    if (!f)
        return -1;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "VmRSS: %ld kB", &kib) == 1)
            break;
    fclose(f);
    return kib;
}

#define LEAK_MAX_KIB 1024 /* 1 MiB over the runs: see the note below */

/* The three entry points that build a run_state, and no others. */
#define LEAK_MATCH 0
#define LEAK_DENSE 1
#define LEAK_MATCH_DENSE 2

/* One run of one entry point, with whatever the run handed out freed
 * again: only the run's own state is left behind. */
static int leak_one(matchcl_matcher *matcher, const struct matchcl_image *A,
                    const struct matchcl_image *B, int entry, char *err,
                    size_t errlen)
{
    struct matchcl_match_options mo;
    struct matchcl_matches *ms = NULL;
    struct matchcl_field *fd = NULL;
    int rc;

    matchcl_match_options_default(&mo);
    mo.num = 0; /* keep every match: the run allocates the most it can */
    if (entry == LEAK_DENSE)
        rc = matchcl_dense(matcher, A, B, &mo, &fd, err, errlen);
    else if (entry == LEAK_MATCH_DENSE)
        rc = matchcl_match_dense(matcher, A, B, &mo, &ms, &fd, err, errlen);
    else
        rc = matchcl_match(matcher, A, B, &mo, &ms, err, errlen);
    matchcl_matches_free(ms);
    matchcl_field_free(fd);
    return rc;
}

/* Repeated runs of one entry point must not grow the process. At this
 * fixture's 512 x 512 the state a run borrows is some 6.8 MB for match()
 * (the two padded RGB tiles and the two validity masks) and about 13 MB for
 * dense(), which adds the whole-image accumulators: until 0.1.2 none of it
 * came back on the success path, so six runs of match() grew the process by
 * some 40 MB. One warm-up run comes first: the matcher's own buffers are
 * allocated by its first run, and neither that nor the allocator's arenas
 * is a leak. Nothing measures fewer than three runs, and a refused run is
 * said out loud - flat memory from runs that never ran is not a pass. */
static void check_run_frees_its_state(matchcl_matcher *matcher,
                                      const struct matchcl_image *A,
                                      const struct matchcl_image *B, int entry,
                                      int runs)
{
    const char *what = entry == LEAK_DENSE          ? "dense"
                       : entry == LEAK_MATCH_DENSE ? "match_dense"
                                                   : "match";
    char err[256] = "";
    long before, after;
    int i, ran = 0;

    if (vm_rss_kib() < 0) {
        SKIP("no /proc/self/status: the run-memory check needs Linux");
        return;
    }
    if (leak_one(matcher, A, B, entry, err, sizeof(err)) != MATCHCL_OK) {
        SKIP("%s: the warm-up run was refused (%s)", what, err);
        return;
    }
    before = vm_rss_kib();
    for (i = 0; i < runs; i++) {
        char one[256];

        if (leak_one(matcher, A, B, entry, one, sizeof(one)) != MATCHCL_OK) {
            snprintf(err, sizeof(err), "run %d: %s", i + 1, one);
            break;
        }
        ran++;
    }
    after = vm_rss_kib();
    if (ran < runs) {
        SKIP("%s: only %d of %d runs measured (%s)", what, ran, runs, err);
        return;
    }
    CHECK(after - before <= LEAK_MAX_KIB,
          "%s: the process grew %ld kB over %d runs (limit %d): a run state "
          "is not being freed",
          what, after - before, runs, LEAK_MAX_KIB);
    printf("api_check: %s grew the process by %ld kB over %d runs\n", what,
           after - before, runs);
}

static void test_matcher_and_run(const char *json_dir)
{
    char err[256];
    struct cb_count cb = {0, 0};
    struct matchcl_ctx *ctx;
    static const enum matchcl_matcher order[] = {
        MATCHCL_DISK, MATCHCL_ELOFTR, MATCHCL_ROMA_V2REF, MATCHCL_ROMA,
        MATCHCL_MATCHANYTHING};
    matchcl_matcher *matcher = NULL;
    enum matchcl_matcher kind = MATCHCL_NMATCHERS;
    struct matchcl_matcher_info info;
    /* A1, B1 (grey) and a3, b3 (three bands): TEX^2 + TEX^2 +
     * 3 TEX^2 + 3 TEX^2 floats. */
    float *A1 = malloc((size_t)TEX * TEX * 8 * sizeof(float));
    float *B1 = A1 ? A1 + (size_t)TEX * TEX : NULL;
    float *a3 = B1 ? B1 + (size_t)TEX * TEX : NULL;
    float *b3 = a3 ? a3 + (size_t)TEX * TEX * 3 : NULL;
    struct matchcl_image A, B;
    struct matchcl_matches *matches = NULL;
    struct matchcl_match_options mo;
    struct matchcl_estimate_options eo;
    struct matchcl_estimate *est = NULL;
    struct matchcl_field *field = NULL;
    int i, n_ok = 0, dense_kind = 0;

    if (!b3) {
        CHECK(0, "out of memory in the test itself");
        return;
    }
    ctx = make_ctx(&cb, err, sizeof(err));
    if (!ctx) {
        SKIP("no OpenCL device (%s); the run tests are skipped", err);
        free(A1);
        return;
    }

    /* The first matcher whose weights are all there loads; the rest
     * skip. MATCHANYTHING_ROMA is opt-in and never tried. */
    for (i = 0; i < (int)(sizeof(order) / sizeof(order[0])); i++) {
        int rc = matchcl_matcher_load(ctx, order[i], NULL, &matcher, err,
                                      sizeof(err));

        if (rc == MATCHCL_OK) {
            kind = order[i];
            break;
        }
        if (rc != MATCHCL_ENOENT && rc != MATCHCL_EOPTIN) {
            CHECK(0, "matcher <%s> load failed: %s",
                  matchcl_matcher_name(order[i]), err);
            matchcl_ctx_destroy(ctx);
            free(A1);
            return;
        }
        matcher = NULL;
    }
    if (!matcher) {
        SKIP("no matcher weights here; the run tests are skipped");
        matchcl_ctx_destroy(ctx);
        free(A1);
        return;
    }
    printf("api_check: running end to end on <%s>\n",
           matchcl_matcher_name(kind));

    /* The info: the name round trips, the flags agree with the kind. */
    CHECK(matchcl_matcher_info(matcher, &info, err, sizeof(err)) == MATCHCL_OK,
          "matcher_info: %s", err);
    CHECK(!strcmp(info.name, matchcl_matcher_name(kind)),
          "info name <%s> != <%s>", info.name, matchcl_matcher_name(kind));
    CHECK(info.multiple >= 1, "multiple %d", info.multiple);
    dense_kind = kind == MATCHCL_ROMA_V2REF || kind == MATCHCL_ROMA ||
                 kind == MATCHCL_MATCHANYTHING_ROMA;
    CHECK(info.dense == dense_kind, "dense flag %d for %s", info.dense,
          info.name);
    CHECK(info.cycle == dense_kind, "cycle flag %d for %s", info.cycle,
          info.name);
    if (!info.dense) {
        CHECK(!info.has_sd, "a sparse matcher must not carry sd");
    }

    /* The texture pair, three bands (grey replicated), referenced. */
    make_texture(A1, B1);
    for (i = 0; i < TEX * TEX; i++) {
        a3[3 * (size_t)i + 0] = a3[3 * (size_t)i + 1] = a3[3 * (size_t)i + 2] =
            A1[i];
        b3[3 * (size_t)i + 0] = b3[3 * (size_t)i + 1] = b3[3 * (size_t)i + 2] =
            B1[i];
    }
    CHECK(matchcl_image_from_array(a3, MATCHCL_F32, 3, TEX, TEX,
                                   (size_t)TEX * 3, NULL, &A, err,
                                   sizeof(err)) == MATCHCL_OK,
          "image A: %s", err);
    CHECK(matchcl_image_from_array(b3, MATCHCL_F32, 3, TEX, TEX,
                                   (size_t)TEX * 3, NULL, &B, err,
                                   sizeof(err)) == MATCHCL_OK,
          "image B: %s", err);

    /* The match: the window narrows the search around the true shift. */
    matchcl_match_options_default(&mo);
    mo.window = 16;
    mo.num = 0;
    mo.seed = 42;
    cb.progress = 0;
    CHECK(matchcl_match(matcher, &A, &B, &mo, &matches, err, sizeof(err)) ==
              MATCHCL_OK,
          "match: %s", err);
    if (matches) {
        float *dx = malloc((size_t)matches->n * 2 * sizeof(float));
        float *dy = dx ? dx + matches->n : NULL;
        float mdx, mdy;
        int j, within = 0;

        CHECK(matches->n > 0, "the texture pair must match");
        if (matches->n > 0 && dx && dy) {
            for (j = 0; j < matches->n; j++) {
                dx[j] = matches->x2[j] - matches->x1[j];
                dy[j] = matches->y2[j] - matches->y1[j];
                /* The cost is the matcher's own: lower is better, no
                 * range promised. This fixture's overlap is pixel for
                 * pixel identical, so DISK's descriptor distance is
                 * legitimately 0 there; a negative or non-finite cost
                 * would be a bug. */
                CHECK(matches->cost[j] >= 0.0f && isfinite(matches->cost[j]),
                      "cost %f is not a finite, non-negative distance",
                      matches->cost[j]);
                if (fabsf(dx[j] - SHIFT_X) <= 1.5f &&
                    fabsf(dy[j] - SHIFT_Y) <= 1.5f)
                    within++;
            }
            mdx = median(dx, matches->n);
            mdy = median(dy, matches->n);
            CHECK(fabsf(mdx - SHIFT_X) <= 1.5f && fabsf(mdy - SHIFT_Y) <= 1.5f,
                  "median shift (%f, %f), expected (%d, %d)", (double)mdx,
                  (double)mdy, SHIFT_X, SHIFT_Y);
            CHECK(within * 2 >= matches->n,
                  "only %d of %d matches within 1.5 cells of the shift", within,
                  matches->n);
            if (info.has_sd)
                CHECK(matches->sd != NULL, "roma family must carry sd");
            CHECK(matches->cycle == NULL,
                  "the cycle array must be NULL when max_cycle is off");
            n_ok = 1;
            CHECK(cb.progress > 0, "the progress callback saw nothing");

            /* The estimate over the matches: the translation back. */
            matchcl_estimate_options_default(&eo);
            eo.model = MATCHCL_SIMILARITY;
            eo.threshold = 3.0;
            CHECK(matchcl_estimate_matches(matches, &eo, &est, err,
                                           sizeof(err)) == MATCHCL_OK,
                  "estimate_matches: %s", err);
            if (est) {
                double X, Y;

                CHECK(est->ok, "the run's matches must fit");
                CHECK(est->ninliers >= matches->n / 2, "only %d of %d inliers",
                      est->ninliers, est->n);
                if (est->ok && matchcl_model_apply(&est->model, 256.0, 256.0,
                                                   &X, &Y) == MATCHCL_OK)
                    CHECK(fabs(X - (256.0 + SHIFT_X)) < 2.0 &&
                              fabs(Y - (256.0 + SHIFT_Y)) < 2.0,
                          "fit maps (256, 256) to (%f, %f), expected (%f, "
                          "%f)",
                          X, Y, 256.0 + SHIFT_X, 256.0 + SHIFT_Y);
                matchcl_estimate_free(est);
                est = NULL;
            }

            /* The writers: JSON and NPZ, checked by the header only
             * (the Python suite reads the NPZ back in full). */
            {
                char path[512];
                FILE *f;

                snprintf(path, sizeof(path), "%s/matches.json", json_dir);
                CHECK(matchcl_write_json(matches, path, err, sizeof(err)) ==
                          MATCHCL_OK,
                      "write_json: %s", err);
                f = fopen(path, "r");
                CHECK(f != NULL, "json file");
                if (f) {
                    char head[64];
                    size_t got = fread(head, 1, sizeof(head) - 1, f);

                    head[got] = '\0';
                    CHECK(!strncmp(head, "{\n  \"n\":", 8),
                          "json must start with the n field: %.20s", head);
                    fclose(f);
                }
                snprintf(path, sizeof(path), "%s/matches.npz", json_dir);
                CHECK(matchcl_write_npz(matches, path, err, sizeof(err)) ==
                          MATCHCL_OK,
                      "write_npz: %s", err);
                f = fopen(path, "rb");
                CHECK(f != NULL, "npz file");
                if (f) {
                    unsigned char sig[4] = {0, 0, 0, 0};

                    if (fread(sig, 1, 4, f) != 4)
                        sig[0] = 0;
                    fclose(f);
                    CHECK(!memcmp(sig, "PK\3\4", 4), "npz must be a zip");
                }
            }
        }
        free(dx);
        matchcl_matches_free(matches);
        matches = NULL;
    }
    matchcl_matches_free(NULL); /* must not crash */

    /* The geometry is fixed by the first run: another tile size must
     * fail with a message saying to load the matcher again. */
    {
        struct matchcl_match_options mo2 = mo;
        struct matchcl_matches *m2 = NULL;

        mo2.tile = 256;
        CHECK(matchcl_match(matcher, &A, &B, &mo2, &m2, err, sizeof(err)) !=
                  MATCHCL_OK,
              "a second tile size must fail");
        CHECK(strstr(err, "again") != NULL,
              "the message must say to load again: <%s>", err);
        matchcl_matches_free(m2);
    }

    /* The same pair with a matcher loaded for a small tile instead: the
     * run then spans four tiles, and three of them have a nonzero
     * origin. P13 found two bugs here, neither visible with a single
     * tile: fill_tile() filled every tile but the first column with the
     * image's left strip, and tiles_run() left the B side of a match in
     * tile-local cells. */
    {
        matchcl_matcher *mt2 = NULL;
        struct matchcl_match_options mo2;
        struct matchcl_matches *m2 = NULL;

        matchcl_match_options_default(&mo2);
        mo2.tile = 256;
        if (matchcl_matcher_load(ctx, kind, NULL, &mt2, err, sizeof(err)) ==
            MATCHCL_OK) {
            CHECK(matchcl_match(mt2, &A, &B, &mo2, &m2, err, sizeof(err)) ==
                      MATCHCL_OK,
                  "multi-tile run: %s", err);
            if (m2 && m2->n > 0) {
                int j, within = 0;

                for (j = 0; j < m2->n; j++) {
                    CHECK(m2->x2[j] >= 0.0 && m2->x2[j] < (double)TEX &&
                          m2->y2[j] >= 0.0 && m2->y2[j] < (double)TEX,
                          "a multi-tile run reports the B side in tile-local "
                          "cells: (%f, %f)",
                          m2->x2[j], m2->y2[j]);
                    if (fabs(m2->x2[j] - m2->x1[j] - SHIFT_X) <= 1.5 &&
                        fabs(m2->y2[j] - m2->y1[j] - SHIFT_Y) <= 1.5)
                        within++;
                }
                CHECK(within * 2 >= m2->n,
                      "multi-tile: only %d of %d matches within 1.5 cells of "
                      "the shift", within, m2->n);
            }
            else
                CHECK(0, "the multi-tile run found nothing");
            matchcl_matcher_free(mt2);
            matchcl_matches_free(m2);
        }
    }

    /* The dense field, for the Roma family. */
    if (info.dense) {
        matchcl_match_options_default(&mo);
        CHECK(matchcl_dense(matcher, &A, &B, &mo, &field, err, sizeof(err)) ==
                  MATCHCL_OK,
              "dense: %s", err);
        if (field) {
            int within = 0, total = 0;

            CHECK(field->rows == TEX && field->cols == TEX, "field is %d x %d",
                  field->rows, field->cols);
            for (i = 0; i < field->rows * field->cols; i++) {
                CHECK(field->cert[i] >= 0.0f && field->cert[i] <= 1.0f,
                      "cert %f out of 0..1", field->cert[i]);
                if (field->cert[i] > 0.5f) {
                    total++;
                    if (!isnan(field->dx[i]) && !isnan(field->dy[i]) &&
                        fabsf(field->dx[i] - SHIFT_X) <= 2.0f &&
                        fabsf(field->dy[i] - SHIFT_Y) <= 2.0f)
                        within++;
                    if (info.has_sd)
                        CHECK(field->sd != NULL && !isnan(field->sd[i]),
                              "sd of a confident cell");
                }
                else if (field->cert[i] > 0.0f)
                    CHECK(!isnan(field->dx[i]) && !isnan(field->dy[i]),
                          "a cell with certainty must carry a shift");
            }
            CHECK(total > 0 && within * 2 >= total,
                  "dense: only %d of %d confident cells within 2 cells", within,
                  total);
            matchcl_field_free(field);
            field = NULL;
        }
        matchcl_field_free(NULL); /* must not crash */
    }
    else if (n_ok) {
        /* A sparse matcher gives no field: EINVAL, not a fatal. */
        matchcl_match_options_default(&mo);
        CHECK(matchcl_dense(matcher, &A, &B, &mo, &field, err, sizeof(err)) ==
                  MATCHCL_EINVAL,
              "dense on a sparse matcher must be EINVAL");
        CHECK(err[0], "dense on a sparse matcher sets err");
        matchcl_field_free(field);
    }

    /* The options of the run, default and rejected values. */
    {
        struct matchcl_match_options d;

        matchcl_match_options_default(&d);
        CHECK(d.tile == 1024 && d.overlap == 0 && d.num == 0 &&
                  d.certainty == 0 && d.window == 0 && d.max_cycle == 0 &&
                  d.seed == 0 && d.dedup_radius == 0,
              "match options default (%d %d %d %g %d %g %llu %d)", d.tile,
              d.overlap, d.num, d.certainty, d.window, d.max_cycle, d.seed,
              d.dedup_radius);
        mo.num = -1;
        CHECK(matchcl_match(matcher, &A, &B, &mo, &matches, err, sizeof(err)) ==
                  MATCHCL_EINVAL,
              "negative num must fail");
        mo = d;
        mo.overlap = 600; /* >= half the rounded tile */
        CHECK(matchcl_match(matcher, &A, &B, &mo, &matches, err, sizeof(err)) ==
                  MATCHCL_EINVAL,
              "huge overlap must fail");
    }
    CHECK(matchcl_match(NULL, &A, &B, NULL, &matches, err, sizeof(err)) ==
              MATCHCL_EINVAL,
          "NULL matcher must fail");
    {
        /* The two images must be the same size. */
        static float sm[64 * 64 * 3];
        struct matchcl_image small;

        CHECK(matchcl_image_from_array(sm, MATCHCL_F32, 3, 64, 64, 64 * 3, NULL,
                                       &small, err, sizeof(err)) == MATCHCL_OK,
              "small image: %s", err);
        CHECK(matchcl_match(matcher, &A, &small, NULL, &matches, err,
                            sizeof(err)) == MATCHCL_EINVAL,
              "mismatched sizes must fail");
        CHECK(err[0], "mismatched sizes set err");
        matchcl_image_free(&small);
    }
    matchcl_matches_free(matches);

    /* Whether a run gives its own state back. Here, before the search
     * below: that runs a 384 x 384 chip, and a matcher keeps the geometry
     * its first run fixed, so these 512 x 512 runs would be refused after
     * it. */
    if (n_ok) {
        check_run_frees_its_state(matcher, &A, &B, LEAK_MATCH, 6);
        if (info.dense) {
            check_run_frees_its_state(matcher, &A, &B, LEAK_DENSE, 3);
            check_run_frees_its_state(matcher, &A, &B, LEAK_MATCH_DENSE, 3);
        }
        else {
            /* The two dense entry points too, on a matcher that has them:
             * the first loadable matcher is usually the sparse one, and
             * dense()'s state - the images plus the whole-image
             * accumulators - is the largest of the three. A success path
             * nobody runs is how this leak survived in the first place.
             * Three runs, not six: RoMa takes seconds per run, and a leak
             * of 13 MB a run shows in one. */
            matchcl_matcher *roma = NULL;
            int rc = matchcl_matcher_load(ctx, MATCHCL_ROMA, NULL, &roma, err,
                                          sizeof(err));

            if (rc == MATCHCL_OK) {
                check_run_frees_its_state(roma, &A, &B, LEAK_DENSE, 3);
                check_run_frees_its_state(roma, &A, &B, LEAK_MATCH_DENSE, 3);
                matchcl_matcher_free(roma);
            }
            else if (rc != MATCHCL_ENOENT && rc != MATCHCL_EOPTIN)
                CHECK(0, "loading <roma> for the dense run-memory check: %s",
                      err);
            else
                printf("api_check: SKIP: no Roma weights here; the dense "
                       "run-memory check did not run\n");
        }
    }

    /* The search: a 384 x 384 chip of B, taken at (64, 64), searched
     * in the whole of B. The matcher is loaded again: the match above
     * fixed its geometry at 512 x 512, and the search's window is the
     * query's size (384), another geometry. The default stride (0)
     * steps the window by its own size, so the four windows overlap
     * (the last of a row or column shifts back to B's edge) and the
     * merge has the neighbours' duplicates to merge. */
    {
        struct matchcl_image Q;
        struct matchcl_search_options so;
        struct matchcl_matches *sm = NULL;
        const float *qdata = b3 + ((size_t)64 * TEX + 64) * 3;
        int reload_failed = 0;

        matchcl_matcher_free(matcher);
        matcher = NULL;
        for (i = 0; i < (int)(sizeof(order) / sizeof(order[0])); i++) {
            int rc = matchcl_matcher_load(ctx, order[i], NULL, &matcher, err,
                                          sizeof(err));

            if (rc == MATCHCL_OK) {
                kind = order[i];
                break;
            }
            if (rc != MATCHCL_ENOENT && rc != MATCHCL_EOPTIN) {
                CHECK(0, "search matcher <%s> load failed: %s",
                      matchcl_matcher_name(order[i]), err);
                reload_failed = 1;
                break;
            }
        }
        if (!matcher && !reload_failed)
            printf("api_check: no matcher weights for the search; skipped\n");
        if (matcher) {
            /* The query references the chip's place in b3 (a stride
             * over the whole texture row), so nothing is copied. */
            CHECK(matchcl_image_from_array(qdata, MATCHCL_F32, 3, 384, 384,
                                           (size_t)TEX * 3, NULL, &Q, err,
                                           sizeof(err)) == MATCHCL_OK,
                  "search query image: %s", err);
            matchcl_search_options_default(&so);
            CHECK(matchcl_search(matcher, &Q, &B, &so, &sm, err,
                                 sizeof(err)) == MATCHCL_OK,
                  "search: %s", err);
            if (sm) {
                float *dx = malloc((size_t)sm->n * 2 * sizeof(float));
                float *dy = dx ? dx + sm->n : NULL;
                float mdx, mdy;
                int j, within = 0;

                CHECK(sm->n > 0, "the search must find the chip");
                if (sm->n > 0 && dx && dy) {
                    for (j = 0; j < sm->n; j++) {
                        dx[j] = sm->x2[j] - sm->x1[j];
                        dy[j] = sm->y2[j] - sm->y1[j];
                        if (fabsf(dx[j] - 64.0f) <= 1.5f &&
                            fabsf(dy[j] - 64.0f) <= 1.5f)
                            within++;
                    }
                    mdx = median(dx, sm->n);
                    mdy = median(dy, sm->n);
                    CHECK(fabsf(mdx - 64.0f) <= 1.5f &&
                              fabsf(mdy - 64.0f) <= 1.5f,
                          "search median shift (%f, %f), expected (64, 64)",
                          (double)mdx, (double)mdy);
                    CHECK(within * 2 >= sm->n,
                          "search: only %d of %d matches within 1.5 cells",
                          within, sm->n);
                }
                free(dx);
            }
            matchcl_matches_free(sm);
            matchcl_image_free(&Q); /* references b3: frees nothing */
        }
    }

    /* The matcher frees, the context after it. */
    matchcl_matcher_free(NULL); /* must not crash */
    matchcl_matcher_free(matcher);
    matchcl_image_free(&A);
    matchcl_image_free(&B);
    matchcl_ctx_destroy(ctx);
    CHECK(cb.logs > 0, "the log callback saw nothing");
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "/tmp/opencode/matchcl_api_check";

    test_parses();
    test_images();
    test_estimate_matches();
    test_ctx();
    test_matcher_and_run(dir);

    if (failures) {
        fprintf(stderr, "api_check: %d failure(s)\n", failures);
        return 1;
    }
    printf("api_check: all checks passed\n");
    return 0;
}