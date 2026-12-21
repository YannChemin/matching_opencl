/* SPDX-License-Identifier: Unlicense */

/* Runtime services of libmatchcl: checked allocation, messages, and
 * fatal errors that unwind to the public API call in progress, which
 * reports them in its error buffer and returns a MATCHCL_E* code. This
 * lets the deep code keep the simple control flow of a command-line
 * program (the addon's mc_fatal and mc_malloc calls map onto it)
 * while the library returns an error instead of exiting. */

#ifndef MATCHCL_LOG_H
#define MATCHCL_LOG_H

#include <limits.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdlib.h>

#include <matchcl.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* Message strings are marked for a future translation catalogue. */
#define _(s) (s)

/* One public API call in progress on this thread. */
struct matchcl_frame {
    jmp_buf jb;
    char *err;
    size_t errlen;
    struct matchcl_ctx *ctx;
    struct matchcl_frame *prev;
};

/* Enter and leave an API call. Use as:
 *
 *     struct matchcl_frame fr;
 *     mc_enter(&fr, ctx, err, errlen);
 *     if (setjmp(fr.jb)) {
 *         mc_leave(&fr);
 *         ...release what the call had acquired...
 *         return MATCHCL_EINTERNAL;
 *     }
 *     ...
 *     mc_leave(&fr);
 *
 * Locals changed after setjmp() and read in the error branch must be
 * volatile. */
void mc_enter(struct matchcl_frame *fr, struct matchcl_ctx *ctx, char *err,
              size_t errlen);
void mc_leave(struct matchcl_frame *fr);

/* The context of the API call in progress (NULL outside one). */
struct matchcl_ctx *mc_ctx(void);

#if defined(__GNUC__)
#define MC_PRINTF(a, b) __attribute__((format(printf, a, b)))
#define MC_NORETURN __attribute__((noreturn))
#else
#define MC_PRINTF(a, b)
#define MC_NORETURN
#endif

/* Report an error and unwind to the API call; outside an API call,
 * print it and abort (which only a programming error can cause). */
MC_NORETURN void mc_fatal(const char *fmt, ...) MC_PRINTF(1, 2);

/* Messages, passed to the context's log callback or shown on stderr
 * according to the context's verbosity: warnings and messages from 1,
 * details from 2, debugging output from 3. Silent without a context. */
void mc_warning(const char *fmt, ...) MC_PRINTF(1, 2);
void mc_message(const char *fmt, ...) MC_PRINTF(1, 2);
void mc_verbose(const char *fmt, ...) MC_PRINTF(1, 2);
void mc_debug(int level, const char *fmt, ...) MC_PRINTF(2, 3);

/* Allocation that cannot fail: running out of memory is a fatal error
 * (MATCHCL_ENOMEM at the API boundary). */
void *mc_malloc(size_t n);
void *mc_calloc(size_t n, size_t size);
void *mc_realloc(void *p, size_t n);
void mc_free(void *p);
char *mc_strdup(const char *s);
int mc_asprintf(char **out, const char *fmt, ...) MC_PRINTF(2, 3);

#endif /* MATCHCL_LOG_H */