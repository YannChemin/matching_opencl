/* SPDX-License-Identifier: Unlicense */

/* The part of the public API that needs no context: the version pair,
 * the matcher names and the weight lookup and fetch. The context,
 * matcher, image, run and estimation calls come with P6 (TODO.md);
 * every one of them enters a matchcl_frame so that a fatal error below
 * returns its MATCHCL_E* code and message instead of unwinding through
 * the caller. */

#include <setjmp.h>
#include <stdio.h>

#include <matchcl.h>

#include "internal.h"
#include "log.h"
#include "weights.h"

MATCHCL_EXPORT const char *matchcl_version(void) { return "0.1.0"; }

MATCHCL_EXPORT int matchcl_abi_version(void) { return MATCHCL_ABI_VERSION; }

/* The weights calls need no device, and P2 has no context yet: they
 * report through this default sink on stderr. P6 gives every call a
 * context with the caller's sinks. */
static void wlog(void *user, int level, const char *msg)
{
    (void)user;
    fputs("matchcl: ", stderr);
    if (level == 0)
        fputs("warning: ", stderr);
    fputs(msg, stderr);
    fputc('\n', stderr);
}

static struct matchcl_ctx weights_ctx = {.log = wlog, .verbose = 1};

/* The message of the fatal error a weights call unwound from, kept
 * outside the frame's locals (which setjmp() rules restrict). */
static _Thread_local char werr[2048];

static int wbounds(enum matchcl_matcher matcher)
{
    return matcher >= 0 && matcher < MATCHCL_NMATCHERS;
}

MATCHCL_EXPORT const char *matchcl_matcher_name(enum matchcl_matcher matcher)
{
    if (!wbounds(matcher))
        return NULL;
    return weights_name((enum weights_matcher)matcher);
}

MATCHCL_EXPORT int matchcl_matcher_parse(const char *name)
{
    enum weights_matcher m = weights_parse(name);

    return m == WM_NMATCHERS ? -1 : (int)m;
}

MATCHCL_EXPORT int matchcl_weights_count(enum matchcl_matcher matcher)
{
    int n;

    if (!wbounds(matcher))
        return MATCHCL_EINVAL;
    weights_files((enum weights_matcher)matcher, &n);
    return n;
}

MATCHCL_EXPORT int matchcl_weights_status(enum matchcl_matcher matcher,
                                          matchcl_weights_info *info, int n)
{
    struct matchcl_frame fr;
    const struct weights_file *const *files;
    volatile int cnt; /* live across setjmp(): volatile (log.h's rule) */
    int total, i;

    if (!wbounds(matcher) || !info || n < 0)
        return MATCHCL_EINVAL;
    files = weights_files((enum weights_matcher)matcher, &total);
    cnt = n < total ? n : total;
    mc_enter(&fr, &weights_ctx, werr, sizeof(werr));
    if (setjmp(fr.jb)) {
        if (werr[0])
            wlog(NULL, 1, werr);
        mc_leave(&fr);
        return MATCHCL_EIO;
    }
    for (i = 0; i < cnt; i++) {
        weights_path(files[i], info[i].path, sizeof(info[i].path));
        info[i].state = weights_state(files[i]);
        info[i].size = files[i]->size;
    }
    mc_leave(&fr);
    return MATCHCL_OK;
}

MATCHCL_EXPORT int matchcl_weights_fetch(enum matchcl_matcher matcher,
                                         int offline)
{
    struct matchcl_frame fr;
    int rc;

    if (!wbounds(matcher))
        return MATCHCL_EINVAL;
    mc_enter(&fr, &weights_ctx, werr, sizeof(werr));
    if (setjmp(fr.jb)) {
        if (werr[0])
            wlog(NULL, 1, werr);
        mc_leave(&fr);
        return MATCHCL_EIO;
    }
    rc = weights_fetch((enum weights_matcher)matcher, offline);
    mc_leave(&fr);
    return rc;
}