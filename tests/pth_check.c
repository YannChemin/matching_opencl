/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Check program for the checkpoint readers (src/pth.c):
 *               the four formats of tests/pth_make.py, with tensors of
 *               known values, including a strided view. Built by
 *               CMake, not installed; exits 1 on any failure. A
 *               malformed file aborts through the library's fatal
 *               error, which is a failure too.
 *               The fixtures are checked in under tests/golden/pth, so
 *               the check runs anywhere; python3 tests/pth_make.py <dir>
 *               writes them again from PyTorch when they need changing.
 *               A folder without them exits 2 and says NOT RUN, which is
 *               not the reader failing.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "log.h"
#include "pth.h"

static int failures;

static void check(int ok, const char *what)
{
    printf("%s   %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok)
        failures++;
}

/* The tensor's values must be want[0 .. n-1], exactly. */
static void check_values(const struct pth_file *pf, const struct pth_tensor *t,
                         const float *want, int n, const char *what)
{
    float *v;
    int i, ok = pth_numel(t) == n;

    if (ok && t->dtype != PTH_F32) {
        printf("FAIL   %s: dtype %d, not F32\n", what, (int)t->dtype);
        failures++;
        return;
    }
    if (ok) {
        v = pth_read_f32(pf, t);
        for (i = 0; i < n && v[i] == want[i]; i++)
            ;
        ok = i == n;
        mc_free(v);
    }
    if (!ok) {
        printf("FAIL   %s: values\n", what);
        failures++;
    }
    else
        check(1, what);
}

int main(int argc, char *argv[])
{
    static const char *names[4] = {"zipfile.pth", "legacy.pth", "ckpt.ckpt",
                                   "model.safetensors"};
    struct pth_file pf;
    const struct pth_tensor *t;
    char path[PATH_MAX];
    float w[24], view[6], b[5];
    const long sh246[2] = {4, 6}, sh23[2] = {2, 3}, sh5[1] = {5};
    int r, c, i, missing = 0;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <fixture dir>, e.g. tests/golden/pth\n",
                argv[0]);
        return 1;
    }
    /* Without the fixtures there is nothing to read, and the library's
     * fatal error on an unopenable file aborts (exit 134) exactly like a
     * library bug would. So ask first, and leave a different exit code and
     * the way to get there. */
    for (i = 0; i < 4; i++) {
        snprintf(path, sizeof(path), "%s/%s", argv[1], names[i]);
        if (access(path, R_OK) != 0)
            missing++;
    }
    if (missing) {
        fprintf(stderr,
                "pth_check: NOT RUN, %d of the 4 fixtures are missing in %s\n"
                "  they are checked in under tests/golden/pth; to write them\n"
                "  again:  python3 tests/pth_make.py tests/golden/pth\n"
                "  exit 2 means the fixtures are absent, not the reader\n",
                missing, argv[1]);
        return 2;
    }
    for (i = 0; i < 24; i++)
        w[i] = (float)i;
    for (r = 0; r < 2; r++)
        for (c = 0; c < 3; c++)
            view[r * 3 + c] = (float)((1 + r) * 6 + 2 * c);
    for (i = 0; i < 5; i++)
        b[i] = i + 0.5f;

    /* torch >= 1.6 zip format, under a state_dict wrapper. */
    snprintf(path, sizeof(path), "%s/zipfile.pth", argv[1]);
    pth_open(&pf, path);
    check_values(&pf, pth_require(&pf, "conv.weight", 2, sh246), w, 24,
                 "zipfile.pth: conv.weight");
    check_values(&pf, pth_require(&pf, "conv.bias", 1, sh5), b, 5,
                 "zipfile.pth: conv.bias");
    t = pth_require(&pf, "view", 2, sh23);
    check_values(&pf, t, view, 6, "zipfile.pth: view");
    check(t->storage_offset == 6 && t->stride[0] == 6 && t->stride[1] == 2,
          "zipfile.pth: view's offset and strides");
    pth_close(&pf);

    /* legacy format (torch < 1.6). */
    snprintf(path, sizeof(path), "%s/legacy.pth", argv[1]);
    pth_open(&pf, path);
    check_values(&pf, pth_require(&pf, "conv.weight", 2, sh246), w, 24,
                 "legacy.pth: conv.weight");
    check_values(&pf, pth_require(&pf, "conv.bias", 1, sh5), b, 5,
                 "legacy.pth: conv.bias");
    t = pth_require(&pf, "view", 2, sh23);
    check_values(&pf, t, view, 6, "legacy.pth: view");
    check(t->storage_offset == 6 && t->stride[0] == 6 && t->stride[1] == 2,
          "legacy.pth: view's offset and strides");
    pth_close(&pf);

    /* PyTorch Lightning checkpoint, prefixed names. */
    snprintf(path, sizeof(path), "%s/ckpt.ckpt", argv[1]);
    pth_open(&pf, path);
    check(pth_strip_prefix(&pf, "matcher.model.") == 2,
          "ckpt.ckpt: the prefix strips from both tensors");
    check_values(&pf, pth_require(&pf, "conv.weight", 2, sh246), w, 24,
                 "ckpt.ckpt: conv.weight");
    check_values(&pf, pth_require(&pf, "conv.bias", 1, sh5), b, 5,
                 "ckpt.ckpt: conv.bias");
    pth_close(&pf);

    /* safetensors (contiguous tensors only). */
    snprintf(path, sizeof(path), "%s/model.safetensors", argv[1]);
    pth_open(&pf, path);
    check_values(&pf, pth_require(&pf, "conv.weight", 2, sh246), w, 24,
                 "model.safetensors: conv.weight");
    check_values(&pf, pth_require(&pf, "conv.bias", 1, sh5), b, 5,
                 "model.safetensors: conv.bias");
    pth_close(&pf);

    printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}