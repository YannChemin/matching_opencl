/* SPDX-License-Identifier: Unlicense */

/* Definitions shared inside the library. The public API is
 * include/matchcl.h. */

#ifndef MATCHCL_INTERNAL_H
#define MATCHCL_INTERNAL_H

#include <matchcl.h>

#include "matcher.h"
#include "mm.h"
#include "ocl.h"
#include "ops.h"

/* One library session: where the log and progress callbacks send their
 * output and how much they say, the device of this context with its
 * kernel cache, and the MetaMonitor slot (the metamonitor option). Two
 * contexts in one process each hold their own device; nothing else may
 * keep global state, so that two contexts in one process work. */
struct matchcl_ctx {
    matchcl_log_fn log;
    void *log_user;
    matchcl_progress_fn progress;
    void *progress_user;
    int verbose; /* 0 quiet, 1 warnings and messages, 2 detail, 3 debug. */
    struct ocl_backend ocl;
    struct ops ops;
    int have_device;  /* ocl and ops are live (every context, once P6) */
    struct mm_slot mm; /* MetaMonitor slot, empty dir when none is usable */
};

/* A loaded matcher (P6): the vtable of matcher.h plus what the public
 * calls need to know about it. The tile geometry (H, W) and the reverse
 * warp (cycle_buf) are fixed by the first run -- the work buffers are
 * allocated once, as in the addon -- and 0 until then. */
struct matchcl_matcher_s {
    struct matcher m;
    struct matchcl_ctx *ctx; /* the context it was loaded on */
    int dense;               /* m.field: matchcl_dense works on it */
    int cycle;               /* matches carry a forward-backward cycle error */
    int H, W;
    int cycle_buf; /* the first run allocated the reverse warp */
};

#endif /* MATCHCL_INTERNAL_H */