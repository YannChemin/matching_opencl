/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The public matcher calls (P6): load the weights of one
 *               of the matchers onto the device of a context (the files
 *               are resolved, opened, uploaded and closed again, as the
 *               addon does), report what a matcher gives, and free it.
 *               The tile geometry is fixed by the first run (the work
 *               buffers are allocated once); src/run.c enforces it.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <matchcl.h>

#include "internal.h"
#include "log.h"
#include "matcher_disk.h"
#include "matcher_eloftr.h"
#include "matcher_roma.h"
#include "progress.h"
#include "weights.h"

/* The addon's constants (its main.c): RoMa samples its matches in
 * blocks of ROMA_SPACING x ROMA_SPACING cells at a least certainty of
 * ROMA_MIN_CERT, and DISK keeps DISK_FEATURES keypoints per tile. */
#define ROMA_SPACING 8
#define ROMA_MIN_CERT 0.5f
#define DISK_FEATURES 2048

void matchcl_matcher_options_default(struct matchcl_matcher_options *o)
{
    o->min_cert = 0;  /* the addon's 0.5 */
    o->features = 0;  /* the addon's 2048 */
    o->threshold = 0; /* the addon's 0 */
    /* The AdaLAM fields: 0 takes each default (kornia's, with the
     * repository's overrides). */
    o->area_ratio = 0;
    o->search_expansion = 0;
    o->ransac_iters = 0;
    o->min_inliers = 0;
    o->min_confidence = 0;
    o->force_seed_mnn = 0;
    o->paths = NULL; /* resolve every file as usual */
}

/* The weight files a matcher opens, in order, out of its full file
 * list: MatchAnything's plain matcher needs its Efficient LoFTR
 * weights only, not the opt-in RoMa checkpoint that shares its folder
 * (weights_check.c says the same). Returns how many. */
static int needed_files(enum matchcl_matcher kind,
                        const struct weights_file *const *files,
                        const struct weights_file **need)
{
    switch (kind) {
    case MATCHCL_ROMA_V2REF:
        need[0] = files[0];
        need[1] = files[1];
        need[2] = files[2];
        return 3;
    case MATCHCL_ROMA:
        need[0] = files[0];
        need[1] = files[1];
        return 2;
    case MATCHCL_ELOFTR:
        need[0] = files[0];
        return 1;
    case MATCHCL_MATCHANYTHING:
        need[0] = files[0];
        return 1;
    case MATCHCL_MATCHANYTHING_ROMA:
        need[0] = files[0];
        need[1] = files[1];
        return 2;
    case MATCHCL_DISK:
        need[0] = files[0];
        return 1;
    default:
        return 0;
    }
}

int matchcl_matcher_load(struct matchcl_ctx *ctx, enum matchcl_matcher kind,
                         const struct matchcl_matcher_options *opts,
                         matchcl_matcher **out, char *err, size_t errlen)
{
    /* The three checkpoints of a load, in one allocation reached
     * through a volatile pointer: the error branch below reads them
     * after a longjmp, which log.h's setjmp() rules only allow through
     * a volatile indirection. calloc() zeroes them, so pth_close() on
     * the ones never opened is a no-op. */
    struct pth_files {
        struct pth_file pf, dino, v2r;
    } *volatile fs = NULL;
    struct matchcl_frame fr;
    struct matchcl_matcher_s *volatile w = NULL;
    struct matchcl_matcher_options def;
    const struct matchcl_matcher_options *o;
    const struct weights_file *const *files;
    const struct weights_file *need[3];
    char paths[3][PATH_MAX];
    volatile int code = MATCHCL_EINTERNAL; /* live across setjmp() */
    int total, i, nneed;
    float min_cert;
    /* The option values, copied out before the frame goes in: the
     * switch below reads them after setjmp(), and the option structures
     * may live in clobbered storage. */
    float min_cert_opt, threshold_opt;
    int features_opt;
    double area_ratio_opt, search_expansion_opt, min_confidence_opt;
    int ransac_iters_opt, min_inliers_opt, force_seed_mnn_opt;
    const char *path_opt[3]; /* the weights path overrides, NULL: usual */
    const char *name;

    if (!ctx || !ctx->have_device) {
        if (err && errlen)
            snprintf(err, errlen, "the context has no device");
        return MATCHCL_EINVAL;
    }
    if (!out) {
        if (err && errlen)
            snprintf(err, errlen, "matcher must not be NULL");
        return MATCHCL_EINVAL;
    }
    *out = NULL;
    if (kind < MATCHCL_ROMA_V2REF || kind >= MATCHCL_NMATCHERS) {
        if (err && errlen)
            snprintf(err, errlen, "kind is not a matcher");
        return MATCHCL_EINVAL;
    }
    matchcl_matcher_options_default(&def);
    o = opts ? opts : &def;
    if (o->min_cert < 0 || o->min_cert > 1) {
        if (err && errlen)
            snprintf(err, errlen,
                     "min_cert= must lie in 0..1 (0: the addon's 0.5)");
        return MATCHCL_EINVAL;
    }
    if (o->features < 0) {
        if (err && errlen)
            snprintf(err, errlen, "features= must not be negative (0: 2048)");
        return MATCHCL_EINVAL;
    }
    if (!(o->threshold >= 0)) {
        if (err && errlen)
            snprintf(err, errlen, "threshold= must not be negative (0)");
        return MATCHCL_EINVAL;
    }
    if (!(o->area_ratio >= 0) || !(o->search_expansion >= 0)) {
        if (err && errlen)
            snprintf(err, errlen,
                     "area_ratio= and search_expansion= must not be "
                     "negative (0: their defaults)");
        return MATCHCL_EINVAL;
    }
    if (o->ransac_iters < 0 || o->min_inliers < 0) {
        if (err && errlen)
            snprintf(err, errlen,
                     "ransac_iters= and min_inliers= must not be negative "
                     "(0: their defaults)");
        return MATCHCL_EINVAL;
    }
    if (!(o->min_confidence >= 0)) {
        if (err && errlen)
            snprintf(err, errlen,
                     "min_confidence= must not be negative (0: its default)");
        return MATCHCL_EINVAL;
    }
    if (o->force_seed_mnn != 0 && o->force_seed_mnn != 1) {
        if (err && errlen)
            snprintf(err, errlen, "force_seed_mnn= is 0 or 1");
        return MATCHCL_EINVAL;
    }
    min_cert_opt = o->min_cert;
    features_opt = o->features;
    threshold_opt = o->threshold;
    area_ratio_opt = o->area_ratio;
    search_expansion_opt = o->search_expansion;
    ransac_iters_opt = o->ransac_iters;
    min_inliers_opt = o->min_inliers;
    min_confidence_opt = o->min_confidence;
    force_seed_mnn_opt = o->force_seed_mnn;
    name = matchcl_matcher_name(kind);
    files = weights_files((enum weights_matcher)kind, &total);
    nneed = needed_files(kind, files, need);
    /* The path overrides, copied out with the other option values:
     * the load below reads them after setjmp(), and the caller's
     * array may live in clobbered storage. Indexed like the file
     * table (needed_files() is a prefix of it), so paths[i] names
     * need[i]. */
    for (i = 0; i < nneed; i++)
        path_opt[i] = opts && opts->paths && opts->paths[i] ? opts->paths[i]
                                                            : NULL;

    w = calloc(1, sizeof(*w));
    fs = calloc(1, sizeof(*fs));
    if (!w || !fs) {
        free(w);
        free(fs);
        if (err && errlen)
            snprintf(err, errlen, "out of memory");
        return MATCHCL_ENOMEM;
    }

    mc_enter(&fr, ctx, err, errlen);
    if (setjmp(fr.jb)) {
        /* matchcl_matcher_free() checks the vtable: it frees the
         * matcher's device state when the creation got that far, and
         * the wrapper either way. */
        matchcl_matcher_free((matchcl_matcher *)w);
        if (fs) {
            pth_close(&fs->pf);
            pth_close(&fs->dino);
            pth_close(&fs->v2r);
            free(fs);
        }
        progress_reset();
        mc_leave(&fr);
        return code;
    }

    /* The weight files: at the overridden path when one was given,
     * else resolved; and present (an opt-in file the licence withholds
     * is its own answer). */
    for (i = 0; i < nneed; i++) {
        enum matchcl_weights_state st;

        if (path_opt[i])
            snprintf(paths[i], sizeof(paths[i]), "%s", path_opt[i]);
        else
            weights_path(need[i], paths[i], sizeof(paths[i]));
        st = weights_state_at(need[i], paths[i]);
        if (st == MATCHCL_W_MISSING) {
            code = MATCHCL_ENOENT;
            mc_fatal(_("weights of <%s>: <%s> not found; run `matchcl fetch "
                       "%s` (or matchcl_weights_fetch), or put the file "
                       "there"),
                     name, paths[i], name);
        }
        if (st == MATCHCL_W_OPTIN) {
            code = MATCHCL_EOPTIN;
            mc_fatal(
                _("the weights of <%s> (%s) are not downloaded automatically: "
                  "read their licence (NOTICE, and the manual), then put the "
                  "file at <%s>"),
                name, need[i]->name, paths[i]);
        }
    }

    progress_reset();
    code = MATCHCL_EFORMAT;
    switch (kind) {
    case MATCHCL_ROMA_V2REF:
    case MATCHCL_ROMA: {
        int v2 = kind == MATCHCL_ROMA_V2REF;

        pth_open(&fs->pf, paths[0]);
        pth_open(&fs->dino, paths[1]);
        if (v2)
            pth_open(&fs->v2r, paths[2]);
        min_cert = min_cert_opt > 0 ? min_cert_opt : ROMA_MIN_CERT;
        matcher_roma_create(&w->m, &ctx->ops, &fs->pf, &fs->dino,
                            v2 ? &fs->v2r : NULL, name, 1 /* RoMa's
                                ImageNet normalisation */
                            ,
                            ROMA_SPACING, min_cert);
        pth_close(&fs->dino);
        if (v2)
            pth_close(&fs->v2r);
        break;
    }
    case MATCHCL_MATCHANYTHING_ROMA:
        pth_open(&fs->pf, paths[0]);
        pth_open(&fs->dino, paths[1]);
        min_cert = min_cert_opt > 0 ? min_cert_opt : ROMA_MIN_CERT;
        matcher_roma_create(&w->m, &ctx->ops, &fs->pf, &fs->dino, NULL, name,
                            0 /* not ImageNet normalisation */, ROMA_SPACING,
                            min_cert);
        pth_close(&fs->dino);
        break;
    case MATCHCL_ELOFTR:
    case MATCHCL_MATCHANYTHING:
        pth_open(&fs->pf, paths[0]);
        matcher_eloftr_create(&w->m, &ctx->ops, &fs->pf, name,
                              kind == MATCHCL_MATCHANYTHING ? 1 : 0);
        break;
    case MATCHCL_DISK: {
        struct disk_matcher_config dcfg;

        pth_open(&fs->pf, paths[0]);
        dcfg.features = features_opt > 0 ? features_opt : DISK_FEATURES;
        dcfg.threshold = threshold_opt;
        adalam_defaults(&dcfg.adalam);
        /* The addon's AdaLAM options: 0 takes the default above. */
        if (area_ratio_opt > 0)
            dcfg.adalam.area_ratio = area_ratio_opt;
        if (search_expansion_opt > 0)
            dcfg.adalam.search_expansion = search_expansion_opt;
        if (ransac_iters_opt > 0)
            dcfg.adalam.ransac_iters = ransac_iters_opt;
        if (min_inliers_opt > 0)
            dcfg.adalam.min_inliers = min_inliers_opt;
        if (min_confidence_opt > 0)
            dcfg.adalam.min_confidence = min_confidence_opt;
        dcfg.adalam.force_seed_mnn = force_seed_mnn_opt;
        matcher_disk_create(&w->m, &ctx->ops, &fs->pf, &dcfg);
        break;
    }
    default:
        break;
    }
    pth_close(&fs->pf);
    pth_close(&fs->dino);
    pth_close(&fs->v2r);
    free(fs);
    fs = NULL;

    w->ctx = ctx;
    w->dense = w->m.field != NULL;
    w->cycle = kind == MATCHCL_ROMA_V2REF || kind == MATCHCL_ROMA ||
               kind == MATCHCL_MATCHANYTHING_ROMA;
    {
        const char *dump = getenv("MATCHCL_DUMP");

        w->m.dump_dir = dump && *dump ? dump : NULL;
    }
    mc_leave(&fr);
    *out = (matchcl_matcher *)w;
    return MATCHCL_OK;
}

void matchcl_matcher_free(matchcl_matcher *matcher)
{
    struct matchcl_matcher_s *w = (struct matchcl_matcher_s *)matcher;

    if (!w)
        return;
    if (w->m.destroy)
        w->m.destroy(&w->m);
    free(w);
}

int matchcl_matcher_info(matchcl_matcher *matcher,
                         struct matchcl_matcher_info *info, char *err,
                         size_t errlen)
{
    struct matchcl_matcher_s *w = (struct matchcl_matcher_s *)matcher;

    if (!w || !info) {
        if (err && errlen)
            snprintf(err, errlen, "matcher and info must not be NULL");
        return MATCHCL_EINVAL;
    }
    info->name = w->m.name;
    info->dense = w->dense;
    info->has_sd = w->m.has_sd;
    info->cycle = w->cycle;
    info->multiple = w->m.multiple;
    return MATCHCL_OK;
}