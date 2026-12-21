/* SPDX-License-Identifier: Unlicense */

/* libmatchcl: learned image matching with OpenCL -- the matchers of
 * i.coregistration.opencl (RoMa, RoMa v2's refiners, Efficient LoFTR,
 * MatchAnything, DISK + AdaLAM) and their robust estimators, as a
 * library with a C header, a command and a Python module. No PyTorch,
 * CUDA or Python at run time.
 *
 * The API grows phase by phase (TODO.md is the work plan): this header
 * now carries the version pair, the error codes, the callback types,
 * the matcher names and the weight lookup and fetch; the context,
 * matcher, image, run and estimation calls come with P6. */

#ifndef MATCHCL_H
#define MATCHCL_H

#include <limits.h>

#if defined(__cplusplus)
extern "C" {
#endif

/* Exported from the shared library, which is built with hidden
 * visibility: only matchcl_* symbols cross the boundary. */
#if defined(MATCHCL_BUILDING) && defined(__GNUC__)
#define MATCHCL_EXPORT __attribute__((visibility("default")))
#else
#define MATCHCL_EXPORT
#endif

/* Bumped with the SONAME on any incompatible change; the Python module
 * checks it at import time. */
#define MATCHCL_ABI_VERSION 1

MATCHCL_EXPORT const char *matchcl_version(void);
MATCHCL_EXPORT int matchcl_abi_version(void);

/* Negative error codes of the calls that can fail; the message goes to
 * the context's log callback and, on the calls that take one, to the
 * caller's err buffer. */
enum matchcl_error {
    MATCHCL_OK = 0,
    MATCHCL_EINVAL = -1,    /* Bad argument or option. */
    MATCHCL_ENOMEM = -2,    /* Out of memory. */
    MATCHCL_ENOENT = -3,    /* Missing weight, model or input file. */
    MATCHCL_EIO = -4,       /* Read, write or download error. */
    MATCHCL_EFORMAT = -5,   /* Unreadable checkpoint or file format. */
    MATCHCL_EOPENCL = -6,   /* OpenCL device, program or run failure. */
    MATCHCL_EOFFLINE = -7,  /* Network needed, MATCHCL_OFFLINE=1 set. */
    MATCHCL_EINTERNAL = -8, /* Should not happen. */
    MATCHCL_EOPTIN = -9     /* Weights whose licence forbids downloading. */
};

/* Log callback: level 0 warning, 1 message, 2 detail, 3 debugging. */
typedef void (*matchcl_log_fn)(void *user, int level, const char *msg);

/* Progress callback: one rising fraction 0..1 over the whole call, with
 * the stage name. The command's default sink reports to MetaMonitor
 * (https://github.com/YannChemin/MetaMonitor). */
typedef void (*matchcl_progress_fn)(void *user, double fraction,
                                    const char *stage);

/* One library session: device, profile, callbacks. Opaque here; the
 * calls taking it come with P6. Two contexts in one process work, and
 * the library keeps no other global state. */
struct matchcl_ctx;

/* The matchers, by the names the command and the Python module use.
 * MATCHCL_MATCHANYTHING_ROMA's weights are opt-in (NOTICE): the
 * library never downloads them. The matching calls for these come
 * with P6. */
enum matchcl_matcher {
    MATCHCL_ROMA_V2REF = 0, /* RoMa + RoMa v2's refiners: the default. */
    MATCHCL_ROMA,
    MATCHCL_ELOFTR,
    MATCHCL_MATCHANYTHING,
    MATCHCL_MATCHANYTHING_ROMA, /* opt-in weights */
    MATCHCL_DISK,
    MATCHCL_NMATCHERS
};

/* Name of a matcher ("roma_v2ref", ...), NULL if not a matcher; and
 * the matcher of a name, -1 if unknown. */
MATCHCL_EXPORT const char *matchcl_matcher_name(enum matchcl_matcher matcher);
MATCHCL_EXPORT int matchcl_matcher_parse(const char *name);

/* State of one of a matcher's weight files. */
enum matchcl_weights_state {
    MATCHCL_W_MISSING = 0, /* absent; a fetch downloads it */
    MATCHCL_W_PRESENT,     /* present at path */
    MATCHCL_W_OPTIN        /* absent; its licence forbids downloading */
};

/* One weight file of a matcher. */
typedef struct matchcl_weights_info {
    char path[PATH_MAX]; /* where the file is, or where a fetch puts it */
    enum matchcl_weights_state state;
    long long size; /* expected size in bytes, 0 when unknown */
} matchcl_weights_info;

/* Number of weight files of a matcher, or a MATCHCL_E* code. */
MATCHCL_EXPORT int matchcl_weights_count(enum matchcl_matcher matcher);

/* Fill info[0 .. n-1] with the state of a matcher's weight files, at
 * most matchcl_weights_count(matcher) of them. Returns MATCHCL_OK or a
 * MATCHCL_E* code. */
MATCHCL_EXPORT int matchcl_weights_status(enum matchcl_matcher matcher,
                                          matchcl_weights_info *info, int n);

/* Download the missing weight files of a matcher that its licence
 * allows (never a MATCHCL_W_OPTIN file), checking size and sha256 and
 * reporting progress (a MetaMonitor slot named after the file,
 * https://github.com/YannChemin/MetaMonitor). offline refuses any
 * download; MATCHCL_OFFLINE=1 does the same. Returns MATCHCL_OK,
 * MATCHCL_EOFFLINE (offline and something missing), MATCHCL_EOPTIN (the
 * matcher's opt-in weights are missing; the message says where to put
 * them), or another MATCHCL_E* code on failure. These calls need no
 * context and report on stderr until P6 gives them one. */
MATCHCL_EXPORT int matchcl_weights_fetch(enum matchcl_matcher matcher,
                                         int offline);

#if defined(__cplusplus)
}
#endif

#endif /* MATCHCL_H */