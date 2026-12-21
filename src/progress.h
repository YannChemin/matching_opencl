/* SPDX-License-Identifier: Unlicense */

/* Whole-run progress: one rising fraction from the first band read to
 * the last output written, passed to the context's progress callback
 * (which the matchcl command forwards to MetaMonitor,
 * https://github.com/YannChemin/MetaMonitor), so the caller shows one
 * bar for the run instead of one 0-100 % bar per stage. */

#ifndef MATCHCL_PROGRESS_H
#define MATCHCL_PROGRESS_H

#include <stddef.h>

enum progress_kind {
    PG_READ,  /* Input bands, in millions of cells. */
    PG_LOAD,  /* Checkpoint tensors, in GiB. */
    PG_BUILD, /* OpenCL program build. */
    PG_TILE,  /* The matcher's device stage on one tile, in tiles. */
    PG_MATCH, /* Matching and AdaLAM filtering, in tiles. */
    PG_WRITE, /* Output: matches, dense fields, estimates. */
    PG_NKINDS
};

/* Add units of work of one kind to the run's plan. */
void progress_plan(enum progress_kind k, double units);

/* Start units of work of one kind (planned or not), advance through them
 * with progress_part(), and close them with progress_end(). */
void progress_begin(enum progress_kind k, double units);
void progress_part(double done, double total);
void progress_end(void);

/* Bytes read from the checkpoint, advancing an open PG_LOAD stage. */
void progress_bytes(size_t n);

/* Seconds spent so far in the closed stages of one kind. */
double progress_seconds(enum progress_kind k);

/* Report 100 %. */
void progress_finish(void);

/* Forget the plan of the previous call (on this thread). */
void progress_reset(void);

/* Report a fraction directly, outside a plan (downloads). */
void progress_raw(double fraction, const char *stage);

#endif /* MATCHCL_PROGRESS_H */