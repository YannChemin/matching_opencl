/* SPDX-License-Identifier: Unlicense */

/* Runtime services of libmatchcl: checked allocation, messages through
 * the context's log callback or stderr, and fatal errors unwinding to
 * the public API call in progress. */

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "internal.h"
#include "log.h"

static _Thread_local struct matchcl_frame *cur;

void mc_enter(struct matchcl_frame *fr, struct matchcl_ctx *ctx, char *err,
              size_t errlen)
{
    fr->err = err;
    fr->errlen = errlen;
    fr->ctx = ctx;
    fr->prev = cur;
    if (err && errlen)
        err[0] = '\0';
    cur = fr;
}

void mc_leave(struct matchcl_frame *fr) { cur = fr->prev; }

struct matchcl_ctx *mc_ctx(void) { return cur ? cur->ctx : NULL; }

MC_NORETURN void mc_fatal(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    if (cur) {
        if (cur->err && cur->errlen)
            vsnprintf(cur->err, cur->errlen, fmt, ap);
        va_end(ap);
        longjmp(cur->jb, 1);
    }
    fputs("matchcl: internal error outside an API call: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    abort();
}

/* Level 0 warning, 1 message, 2 detail, 3 debugging. */
static void vlog(int level, const char *fmt, va_list ap)
{
    struct matchcl_ctx *c = mc_ctx();
    char buf[2048];

    if (!c) {
        /* No API call in progress (standalone tools, unit tests):
         * warnings and messages go to stderr, the detail levels stay
         * quiet (no context to ask their verbosity). */
        if (level > 1)
            return;
        vsnprintf(buf, sizeof(buf), fmt, ap);
        fprintf(stderr, "matchcl: %s%s\n", level == 0 ? "warning: " : "", buf);
        return;
    }
    if (c->log) {
        vsnprintf(buf, sizeof(buf), fmt, ap);
        c->log(c->log_user, level, buf);
        return;
    }
    if (c->verbose < (level ? level : 1))
        return;
    vsnprintf(buf, sizeof(buf), fmt, ap);
    fprintf(stderr, "matchcl: %s%s\n", level == 0 ? "warning: " : "", buf);
}

void mc_warning(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vlog(0, fmt, ap);
    va_end(ap);
}

void mc_message(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vlog(1, fmt, ap);
    va_end(ap);
}

void mc_verbose(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vlog(2, fmt, ap);
    va_end(ap);
}

void mc_debug(int level, const char *fmt, ...)
{
    va_list ap;

    (void)level;
    va_start(ap, fmt);
    vlog(3, fmt, ap);
    va_end(ap);
}

void *mc_malloc(size_t n)
{
    void *p = malloc(n ? n : 1);

    if (!p)
        mc_fatal("out of memory (%zu bytes)", n);
    return p;
}

void *mc_calloc(size_t n, size_t size)
{
    void *p = calloc(n ? n : 1, size ? size : 1);

    if (!p)
        mc_fatal("out of memory (%zu x %zu bytes)", n, size);
    return p;
}

void *mc_realloc(void *p, size_t n)
{
    void *q = realloc(p, n ? n : 1);

    if (!q)
        mc_fatal("out of memory (%zu bytes)", n);
    return q;
}

void mc_free(void *p) { free(p); }

char *mc_strdup(const char *s)
{
    return s ? strcpy(mc_malloc(strlen(s) + 1), s) : NULL;
}

int mc_asprintf(char **out, const char *fmt, ...)
{
    va_list ap;
    int n;

    va_start(ap, fmt);
    n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    *out = mc_malloc((size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(*out, (size_t)n + 1, fmt, ap);
    va_end(ap);
    return n;
}