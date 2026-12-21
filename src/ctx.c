/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The public context (P6): one OpenCL device with its
 *               kernel cache, the caller's callbacks, and the
 *               MetaMonitor slot. Two contexts in one process each hold
 *               their own device; the library keeps no other state.
 *               Also the device listing, the profile and precision
 *               parses, and the MetaMonitor sink the contexts use when
 *               the caller gives no progress callback.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "internal.h"
#include "log.h"
#include "mm.h"
#include "progress.h"

/* The default progress sink: the MetaMonitor slot of the context.
 * Best effort -- mm_write() does nothing without a spool directory. */
static void mm_sink(void *user, double fraction, const char *stage)
{
    struct matchcl_ctx *ctx = user;

    mm_write(&ctx->mm, "matchcl", fraction * 100.0,
             stage && *stage ? stage : "", fraction >= 1.0 ? "done" : "running",
             fraction >= 1.0);
}

void matchcl_ctx_options_default(struct matchcl_ctx_options *o)
{
    o->device = NULL;
    o->platform = NULL;
    o->profile = MATCHCL_PROFILE_AUTO;
    o->precision = MATCHCL_FP32;
    o->verbose = 1;
    o->progress = NULL;
    o->progress_user = NULL;
    o->log = NULL;
    o->log_user = NULL;
    o->metamonitor = 1;
}

struct matchcl_ctx *matchcl_ctx_create(const struct matchcl_ctx_options *opts,
                                       char *err, size_t errlen)
{
    struct matchcl_frame fr;
    struct matchcl_ctx *volatile ctx = NULL;
    struct matchcl_ctx_options def;
    const struct matchcl_ctx_options *o;
    /* Copied out of the caller's options before the frame goes in, so a
     * fatal error unwinding cannot leave them indeterminate. */
    matchcl_log_fn log;
    void *log_user;
    matchcl_progress_fn progress;
    void *progress_user;
    int verbose, metamonitor, fp16w;
    const char *device, *platform;
    const char *pname;

    matchcl_ctx_options_default(&def);
    o = opts ? opts : &def;
    if (o->profile < MATCHCL_PROFILE_AUTO ||
        o->profile > MATCHCL_PROFILE_EGPU) {
        if (err && errlen)
            snprintf(err, errlen, "profile= is not a device profile");
        return NULL;
    }
    if (o->precision != MATCHCL_FP32 && o->precision != MATCHCL_FP16) {
        if (err && errlen)
            snprintf(err, errlen, "precision= is fp32 or fp16");
        return NULL;
    }
    if (o->verbose < 0 || o->verbose > 3) {
        if (err && errlen)
            snprintf(err, errlen, "verbose= lies in 0..3");
        return NULL;
    }
    log = o->log;
    log_user = o->log_user;
    progress = o->progress;
    progress_user = o->progress_user;
    verbose = o->verbose;
    metamonitor = o->metamonitor;
    device = o->device;
    platform = o->platform;
    fp16w = o->precision == MATCHCL_FP16;
    pname = matchcl_profile_name(o->profile);

    ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        if (err && errlen)
            snprintf(err, errlen, "out of memory");
        return NULL;
    }
    ctx->log = log;
    ctx->log_user = log_user;
    ctx->progress = progress;
    ctx->progress_user = progress_user;
    ctx->verbose = verbose;
    if (!ctx->progress && metamonitor) {
        mm_init(&ctx->mm, "matchcl");
        ctx->progress = mm_sink;
        ctx->progress_user = ctx;
    }

    mc_enter(&fr, ctx, err, errlen);
    if (setjmp(fr.jb)) {
        /* ocl_free() and ops_free() are safe on what they were given:
         * a calloc'd context, and a backend or ops half built when
         * ocl_init() or ops_init() failed partway. */
        ops_free(&ctx->ops);
        ocl_free(&ctx->ocl);
        if (ctx->mm.dir[0])
            mm_write(&ctx->mm, "matchcl", 0, "device", "failed", 1);
        progress_reset();
        free(ctx);
        mc_leave(&fr);
        return NULL;
    }
    {
        struct ocl_opts oo;

        memset(&oo, 0, sizeof(oo));
        oo.device = device; /* NULL: "auto" inside ocl_init() */
        oo.platform = platform;
        oo.profile = pname;
        oo.fp16w = fp16w;
        progress_reset();
        progress_plan(PG_BUILD, 1);
        progress_begin(PG_BUILD, 1);
        ocl_init(&ctx->ocl, &oo);
        ops_init(&ctx->ops, &ctx->ocl);
        progress_end();
        progress_finish(); /* the build is this call's whole run */
    }
    ctx->have_device = 1;
    mc_leave(&fr);
    return ctx;
}

void matchcl_ctx_destroy(struct matchcl_ctx *ctx)
{
    if (!ctx)
        return;
    if (ctx->have_device) {
        ops_free(&ctx->ops);
        ocl_free(&ctx->ocl);
    }
    free(ctx);
}

const char *matchcl_ctx_device_name(const struct matchcl_ctx *ctx)
{
    return ctx && ctx->have_device ? ctx->ocl.device_name : "(no device)";
}

const char *matchcl_ctx_platform_name(const struct matchcl_ctx *ctx)
{
    return ctx && ctx->have_device ? ctx->ocl.platform_name : "(no device)";
}

enum matchcl_profile matchcl_ctx_profile(const struct matchcl_ctx *ctx)
{
    /* enum ocl_arch (CPU .. EGPU) maps onto MATCHCL_PROFILE_CPU ..
     * MATCHCL_PROFILE_EGPU by + 1. */
    return ctx && ctx->have_device ? (enum matchcl_profile)(ctx->ocl.arch + 1)
                                   : MATCHCL_PROFILE_AUTO;
}

const char *matchcl_ctx_profile_reason(const struct matchcl_ctx *ctx)
{
    return ctx && ctx->have_device ? ctx->ocl.arch_why : "(no device)";
}

const char *matchcl_profile_name(enum matchcl_profile p)
{
    switch (p) {
    case MATCHCL_PROFILE_AUTO:
        return "auto";
    case MATCHCL_PROFILE_CPU:
        return "cpu";
    case MATCHCL_PROFILE_IGPU:
        return "igpu";
    case MATCHCL_PROFILE_DGPU:
        return "dgpu";
    case MATCHCL_PROFILE_EGPU:
        return "egpu";
    default:
        return "unknown";
    }
}

int matchcl_profile_parse(const char *s)
{
    static const char *const names[MATCHCL_PROFILE_MAX] = {
        "auto", "cpu", "igpu", "dgpu", "egpu"};
    int i;

    if (!s)
        return -1;
    for (i = 0; i < MATCHCL_PROFILE_MAX; i++)
        if (!strcasecmp(s, names[i]))
            return i;
    return -1;
}

int matchcl_precision_parse(const char *s)
{
    if (!s)
        return -1;
    if (!strcasecmp(s, "fp32"))
        return MATCHCL_FP32;
    if (!strcasecmp(s, "fp16"))
        return MATCHCL_FP16;
    return -1;
}

const char *matchcl_precision_name(int precision)
{
    return precision == MATCHCL_FP32   ? "fp32"
           : precision == MATCHCL_FP16 ? "fp16"
                                       : "unknown";
}

/* One device's name and platform into an entry. */
static void dev_fill(cl_device_id d, const char *plat,
                     struct matchcl_device *out)
{
    char name[256];
    size_t len = 0;
    cl_device_type ty = 0;

    name[0] = '\0';
    if (clGetDeviceInfo(d, CL_DEVICE_NAME, 0, NULL, &len) == CL_SUCCESS &&
        len && len <= sizeof(name))
        clGetDeviceInfo(d, CL_DEVICE_NAME, len, name, NULL);
    if (!name[0])
        snprintf(name, sizeof(name), "(unknown device)");
    snprintf(out->name, sizeof(out->name), "%s", name);
    snprintf(out->platform, sizeof(out->platform), "%s", plat);
    clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof(ty), &ty, NULL);
    out->is_gpu =
        (ty & CL_DEVICE_TYPE_GPU) != 0 || ty == CL_DEVICE_TYPE_ACCELERATOR;
}

int matchcl_list_devices(struct matchcl_device *out, int max, char *err,
                         size_t errlen)
{
    cl_platform_id plats[16];
    cl_uint n_plats = 0, i, d, n_dev;
    int n = 0;

    if (!out || max <= 0) {
        if (err && errlen)
            snprintf(err, errlen,
                     "out must not be NULL and max must be positive");
        return MATCHCL_EINVAL;
    }
    if (clGetPlatformIDs((cl_uint)(sizeof(plats) / sizeof(plats[0])), plats,
                         &n_plats) != CL_SUCCESS ||
        n_plats == 0)
        return 0; /* no OpenCL: an empty list, not an error */
    for (i = 0; i < n_plats && n < max; i++) {
        char plat[128];
        cl_device_id *devs;

        plat[0] = '\0';
        clGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof(plat), plat, NULL);
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, 0, NULL, &n_dev) !=
                CL_SUCCESS ||
            n_dev == 0)
            continue;
        devs = malloc(n_dev * sizeof(*devs));
        if (!devs)
            continue;
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, n_dev, devs, NULL) !=
            CL_SUCCESS) {
            free(devs);
            continue;
        }
        for (d = 0; d < n_dev && n < max; d++)
            dev_fill(devs[d], plat, &out[n++]);
        free(devs);
    }
    return n;
}