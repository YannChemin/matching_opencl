/* SPDX-License-Identifier: Unlicense */

/* Definitions shared inside the library. The public API is
 * include/matchcl.h. */

#ifndef MATCHCL_INTERNAL_H
#define MATCHCL_INTERNAL_H

#include <matchcl.h>

/* One library session: where the log and progress callbacks send their
 * output and how much they say. The device and the matchers hang off
 * the context once the API grows (P6); nothing else may keep global
 * state, so that two contexts in one process work. */
struct matchcl_ctx {
    matchcl_log_fn log;
    void *log_user;
    matchcl_progress_fn progress;
    void *progress_user;
    int verbose; /* 0 quiet, 1 warnings and messages, 2 detail, 3 debug. */
};

#endif /* MATCHCL_INTERNAL_H */