/* SPDX-License-Identifier: Unlicense */

/* The weight files of each matcher: where they live, where they come
 * from, and whether their licence allows a download. The URLs, sizes
 * and folders are the addon's (its main.c); the sha256 digests are
 * those of the published files (the SHA256SUMS of ~/models/roma and
 * ~/models/romav2, computed on the others). */

#ifndef MATCHCL_WEIGHTS_H
#define MATCHCL_WEIGHTS_H

#include <stddef.h>

#include <matchcl.h>

/* The matchers, in the same order as enum matchcl_matcher. */
enum weights_matcher {
    WM_ROMA_V2REF,
    WM_ROMA,
    WM_ELOFTR,
    WM_MATCHANYTHING,
    WM_MATCHANYTHING_ROMA,
    WM_DISK,
    WM_NMATCHERS
};

struct weights_file {
    const char *name;   /* file name in the folder */
    const char *dir;    /* folder below the models root ("roma", ...) */
    const char *env;    /* the addon's variable naming the folder */
    const char *url;    /* download URL, NULL when never downloaded */
    long long size;     /* expected size in bytes, 0 when unknown */
    const char *sha256; /* hex digest checked after a download */
    int optin;          /* the licence forbids downloading */
};

/* Name of a matcher ("roma_v2ref", ...) and its parse (-1 unknown). */
const char *weights_name(enum weights_matcher m);
enum weights_matcher weights_parse(const char *name);

/* The weight files of a matcher, in order, and their number. */
const struct weights_file *const *weights_files(enum weights_matcher m, int *n);

/* Resolve one file's path: the first candidate that exists, else the
 * first candidate (where a fetch would put it). Candidates, in the
 * order of the TODO's Section 4: $MATCHCL_MODELS/<dir>/<name>, the
 * addon's variable $<env>/<name>, $HOME/models/<dir>/<name>. Fatal
 * when no candidate can be built. */
void weights_path(const struct weights_file *f, char *path, size_t n);

/* State of one file: present where weights_path() resolves it, else
 * opt-in or missing. weights_state_at() asks about one given path
 * instead (the path overrides of matchcl_matcher_load). */
enum matchcl_weights_state weights_state(const struct weights_file *f);
enum matchcl_weights_state weights_state_at(const struct weights_file *f,
                                            const char *path);

/* Download the missing files a matcher's licence allows (never an
 * opt-in file), checking size and sha256, with progress; offline (or
 * MATCHCL_OFFLINE=1) refuses any download. Returns MATCHCL_OK,
 * MATCHCL_EOFFLINE (offline and something missing) or MATCHCL_EOPTIN
 * (the opt-in matcher's own weights are missing, and the message says
 * where to put them); a failed download is a fatal error. */
int weights_fetch(enum weights_matcher m, int offline);

#endif /* MATCHCL_WEIGHTS_H */