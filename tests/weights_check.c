/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Check program for the weight layer: sha256 known
 *               answers, matcher names, and the lookup of the TODO's
 *               Section 4 in a temporary HOME. No network: fetch is
 *               only tried with downloads off. Built by CMake, not
 *               installed; exits 1 on any failure.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <matchcl.h>

#include "log.h"
#include "sha256.h"

static int failures;

static void check(int ok, const char *what)
{
    printf("%s   %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok)
        failures++;
}

static void check_eq(const char *got, const char *want, const char *what)
{
    if (strcmp(got, want) == 0)
        check(1, what);
    else {
        printf("FAIL   %s: got <%s>, want <%s>\n", what, got, want);
        failures++;
    }
}

static void sha256_of(const void *data, size_t n, char hex[65])
{
    struct sha256 c;
    unsigned char d[32];

    sha256_init(&c);
    sha256_update(&c, data, n);
    sha256_final(&c, d);
    sha256_hex(d, hex);
}

/* Create an empty file, making its parents. */
static void put(const char *path)
{
    char dir[PATH_MAX];
    char *slash;
    FILE *fp;

    snprintf(dir, sizeof(dir), "%s", path);
    if ((slash = strrchr(dir, '/'))) {
        *slash = '\0';
        for (char *p = dir + 1; *p; p++)
            if (*p == '/') {
                *p = '\0';
                mkdir(dir, 0777);
                *p = '/';
            }
        mkdir(dir, 0777);
    }
    if (!(fp = fopen(path, "w"))) {
        perror(path);
        exit(1);
    }
    fclose(fp);
}

static const char *const matcher_names[MATCHCL_NMATCHERS] = {
    "roma_v2ref",         "roma", "eloftr", "matchanything",
    "matchanything_roma", "disk"};
static const int matcher_counts[MATCHCL_NMATCHERS] = {3, 2, 1, 2, 2, 1};

int main(void)
{
    char hex[65], path[PATH_MAX], want[PATH_MAX],
        tmp[] = "/tmp/mc_wcheck_XXXXXX";
    char buf[1 << 20];
    struct matchcl_weights_info info[3];
    const char *dirs[] = {"ROMA_MODELS_DIR", "ROMAV2_MODELS_DIR",
                          "ELOFTR_MODELS_DIR", "MATCHANYTHING_MODELS_DIR",
                          "DISK_MODELS_DIR"};
    size_t i;
    int m;

    /* sha256 known answers (FIPS 180-4 examples). */
    sha256_of("", 0, hex);
    check_eq(hex,
             "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
             "sha256 of the empty input");
    sha256_of("abc", 3, hex);
    check_eq(hex,
             "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
             "sha256 of \"abc\"");
    sha256_of("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56,
              hex);
    check_eq(hex,
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
             "sha256 of the 56-character example");
    memset(buf, 'a', 1000000);
    {
        struct sha256 c;
        unsigned char d[32];
        size_t n = 1000000;

        sha256_init(&c);
        for (i = 0; i < n; i += 4096) { /* chunked, across blocks */
            size_t take = n - i < 4096 ? n - i : 4096;

            sha256_update(&c, buf + i, take);
        }
        sha256_final(&c, d);
        sha256_hex(d, hex);
    }
    check_eq(hex,
             "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
             "sha256 of a million 'a', fed in chunks");

    /* Matcher names and counts. */
    for (m = 0; m < MATCHCL_NMATCHERS; m++) {
        char what[128];

        snprintf(what, sizeof(what), "matcher name %d", m);
        check_eq((char *)matchcl_matcher_name(m), matcher_names[m], what);
        snprintf(what, sizeof(what), "matcher parse \"%s\"", matcher_names[m]);
        check(matchcl_matcher_parse(matcher_names[m]) == m, what);
        snprintf(what, sizeof(what), "matcher %d has %d weight files", m,
                 matcher_counts[m]);
        check(matchcl_weights_count(m) == matcher_counts[m], what);
    }
    check(matchcl_matcher_parse("bogus") == -1, "parse of an unknown name");
    check(matchcl_matcher_name(MATCHCL_NMATCHERS) == NULL,
          "name of a bad matcher");
    check(matchcl_weights_count(MATCHCL_NMATCHERS) == MATCHCL_EINVAL,
          "count of a bad matcher");
    check(matchcl_weights_status(MATCHCL_DISK, NULL, 1) == MATCHCL_EINVAL,
          "status with a NULL array");

    /* A temporary HOME, no addon variable, no central folder. */
    if (!mkdtemp(tmp)) {
        perror(tmp);
        return 1;
    }
    setenv("HOME", tmp, 1);
    unsetenv("MATCHCL_MODELS");
    unsetenv("MATCHCL_OFFLINE");
    for (i = 0; i < sizeof(dirs) / sizeof(dirs[0]); i++)
        unsetenv(dirs[i]);

    check(matchcl_weights_status(MATCHCL_ROMA, info, 2) == MATCHCL_OK,
          "status of roma");
    check(info[0].state == MATCHCL_W_MISSING &&
              info[1].state == MATCHCL_W_MISSING,
          "roma's weights are missing in an empty HOME");
    snprintf(want, sizeof(want), "%s/models/roma/roma_outdoor.pth", tmp);
    check_eq(info[0].path, want,
             "roma_outdoor.pth resolves under $HOME/models");
    snprintf(want, sizeof(want), "%s/models/roma/dinov2_vitl14_pretrain.pth",
             tmp);
    check_eq(info[1].path, want, "dinov2 resolves under $HOME/models");
    check(info[0].size == 445647516LL && info[1].size == 1217586395LL,
          "roma's weights sizes");

    check(matchcl_weights_status(MATCHCL_ROMA_V2REF, info, 3) == MATCHCL_OK,
          "status of roma_v2ref");
    snprintf(want, sizeof(want), "%s/models/romav2/romav2_refiners.pt", tmp);
    check_eq(info[2].path, want, "the refiners resolve in their own folder");
    check(info[2].size == 20485732LL, "the refiners' size");

    check(matchcl_weights_status(MATCHCL_MATCHANYTHING_ROMA, info, 2) ==
              MATCHCL_OK,
          "status of matchanything_roma");
    check(info[0].state == MATCHCL_W_OPTIN,
          "matchanything_roma.ckpt is opt-in, never fetched");
    snprintf(want, sizeof(want),
             "%s/models/matchanything/matchanything_roma.ckpt", tmp);
    check_eq(info[0].path, want, "the opt-in file's place");
    check(info[1].state == MATCHCL_W_MISSING,
          "matchanything_roma still needs DINOv2");

    check(matchcl_weights_status(MATCHCL_ELOFTR, info, 1) == MATCHCL_OK,
          "status of eloftr");
    check(info[0].state == MATCHCL_W_MISSING, "eloftr is missing");
    check(info[0].size == 64263488LL, "eloftr's size");

    /* An opt-in file that exists is present, like any other. */
    snprintf(path, sizeof(path),
             "%s/models/matchanything/matchanything_roma.ckpt", tmp);
    put(path);
    check(matchcl_weights_status(MATCHCL_MATCHANYTHING, info, 2) == MATCHCL_OK,
          "status of matchanything");
    check(info[0].state == MATCHCL_W_MISSING &&
              info[1].state == MATCHCL_W_PRESENT,
          "matchanything: eloftr weights missing, opt-in ckpt present");
    unlink(path);

    /* The lookup order: $MATCHCL_MODELS, then the addon's variable,
     * then $HOME/models; a fetch would use the first candidate. */
    snprintf(want, sizeof(want), "%s/central/eloftr/model.safetensors", tmp);
    put(want);
    snprintf(path, sizeof(path), "%s/central", tmp);
    setenv("MATCHCL_MODELS", path, 1);
    check(matchcl_weights_status(MATCHCL_ELOFTR, info, 1) == MATCHCL_OK,
          "status with a central folder");
    check(info[0].state == MATCHCL_W_PRESENT, "the central file is found");
    check_eq(info[0].path, want, "the central folder wins");

    unsetenv("MATCHCL_MODELS");
    snprintf(want, sizeof(want), "%s/addon/eloftr/model.safetensors", tmp);
    put(want);
    snprintf(path, sizeof(path), "%s/addon/eloftr", tmp);
    setenv("ELOFTR_MODELS_DIR", path, 1);
    check(matchcl_weights_status(MATCHCL_ELOFTR, info, 1) == MATCHCL_OK,
          "status with the addon's variable");
    check(info[0].state == MATCHCL_W_PRESENT, "the addon folder is found");
    check_eq(info[0].path, want, "the addon's variable wins over $HOME");

    /* The central folder set but empty: the addon's folder still
     * serves the file, and a fetch would use the central one. */
    snprintf(path, sizeof(path), "%s/empty", tmp);
    mkdir(path, 0777);
    setenv("MATCHCL_MODELS", path, 1);
    check(matchcl_weights_status(MATCHCL_ELOFTR, info, 1) == MATCHCL_OK,
          "status with an empty central folder");
    check(info[0].state == MATCHCL_W_PRESENT,
          "the file falls back to the addon folder");
    check_eq(info[0].path, want, "the fallback keeps the addon's file");

    unsetenv("ELOFTR_MODELS_DIR");
    check(matchcl_weights_status(MATCHCL_ELOFTR, info, 1) == MATCHCL_OK,
          "status with only an empty central folder");
    check(info[0].state == MATCHCL_W_MISSING, "eloftr is missing again");
    snprintf(want, sizeof(want), "%s/empty/eloftr/model.safetensors", tmp);
    check_eq(info[0].path, want, "a fetch would use the first candidate");

    /* Fetch with downloads off: nothing is transferred. */
    setenv("MATCHCL_OFFLINE", "1", 1);
    check(matchcl_weights_fetch(MATCHCL_ELOFTR, 0) == MATCHCL_EOFFLINE,
          "fetch of eloftr offline gives EOFFLINE");
    check(matchcl_weights_fetch(MATCHCL_ROMA_V2REF, 0) == MATCHCL_EOFFLINE,
          "fetch of roma_v2ref offline gives EOFFLINE");
    check(matchcl_weights_fetch(MATCHCL_MATCHANYTHING_ROMA, 0) ==
              MATCHCL_EOPTIN,
          "fetch of the opt-in matcher gives EOPTIN");
    unsetenv("MATCHCL_OFFLINE");

    /* Fetch with every file present: no network, MATCHCL_OK. */
    for (i = 0; i < 3; i++) {
        static const char *const p[] = {
            "%s/models/roma/roma_outdoor.pth",
            "%s/models/roma/dinov2_vitl14_pretrain.pth",
            "%s/models/romav2/romav2_refiners.pt"};

        snprintf(path, sizeof(path), p[i], tmp);
        put(path);
    }
    check(matchcl_weights_fetch(MATCHCL_ROMA_V2REF, 1) == MATCHCL_OK,
          "fetch with all files present is a no-op");
    /* The opt-in matcher's ckpt is not needed by matchanything: its
     * offline fetch fails on the eloftr weights alone. */
    check(matchcl_weights_fetch(MATCHCL_MATCHANYTHING, 1) == MATCHCL_EOFFLINE,
          "fetch of matchanything offline (its ckpt is not needed)");

    /* Cleanup. */
    snprintf(path, sizeof(path), "rm -rf %s", tmp);
    if (system(path)) {
        /* Best effort. */
    }
    printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}