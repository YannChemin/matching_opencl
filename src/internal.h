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
#include "tiles.h"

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

/* The helpers run.c shares with search.c (P13), and the search window
 * plan (search.c): the run calls are thin over them, so a search and a
 * match agree on the geometry pinning, the filters and the sampling. */

/* One rectangle of an image into the padded (3, H, W) buffer and its
 * packed h x w validity (run.c's fill_tile). */
void fill_tile(const struct matchcl_image *img, float *out,
               unsigned char *valid, int x0, int y0, int w, int h, int H,
               int W);

/* The run options' validations (run.c). */
int bad_options(const struct matchcl_match_options *o, char *err,
                size_t errlen);

/* The per-image checks every run call shares (run.c); the search adds
 * its own A-no-larger-than-B check on top. */
int bad_image(const struct matchcl_image *A, const struct matchcl_image *B,
              char *err, size_t errlen);

/* The MetaMonitor slot of a failed run (run.c). */
void mm_fail(struct matchcl_ctx *ctx, const char *detail);

/* The per-match filter: certainty, cycle error, shift window (run.c). */
int survives(const struct match *m, const struct matchcl_match_options *o);

/* The geometry the first run fixes, and the work buffers of that side
 * (run.c); p->tile only carries the tile side, rows and cols are the
 * image's. */
void run_alloc(struct matchcl_matcher_s *w, const struct tiles_plan *p,
               int rows, int cols, int want_cycle);

/* The run's matches, filtered and sampled, into the caller's ms
 * (run.c); the arrays are the matches' own, freed by
 * matchcl_matches_free(). */
void emit_matches(struct matchcl_matches *ms, const struct match_list *ml,
                  const struct matchcl_match_options *o, int has_sd);

/* The windows of a search (search.c): windows of aw x ah cells over a
 * bw x bh region, step_x/step_y apart, the last window of a row or
 * column shifted back to the region's edge (tiles_rect's rule). */
struct search_plan {
    int bw, bh, aw, ah;
    int step_x, step_y;
    int ntx, nty, n;
};

void search_plan_init(struct search_plan *p, int bw, int bh, int aw, int ah,
                      int stride);
void search_rect(const struct search_plan *p, int i, int *x0, int *y0);

#endif /* MATCHCL_INTERNAL_H */