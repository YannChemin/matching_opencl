/* SPDX-License-Identifier: Unlicense */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "mm.h"

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

void mm_init(struct mm_slot *s, const char *id)
{
    const char *d = getenv("METAMONITOR_SPOOL");
    char buf[PATH_MAX];
    struct stat st;

    s->last = -2.0; /* the first write is never throttled */
    snprintf(s->id, sizeof(s->id), "%s", id);
    s->dir[0] = '\0';
    if (!d) {
        const char *x = getenv("XDG_RUNTIME_DIR");

        if (x)
            snprintf(buf, sizeof(buf), "%s/metamonitor/slots", x);
        else
            snprintf(buf, sizeof(buf), "/run/user/%u/metamonitor/slots",
                     (unsigned)getuid());
        d = buf;
    }
    if (stat(d, &st) == 0 && S_ISDIR(st.st_mode))
        snprintf(s->dir, sizeof(s->dir), "%s", d);
}

void mm_write(struct mm_slot *s, const char *name, double percent,
              const char *detail, const char *state, int force)
{
    char tmp[PATH_MAX + 128], dst[PATH_MAX + 128];
    const char *p;
    FILE *f;

    if (!s->dir[0] || (!force && now_s() - s->last < 1.0))
        return;
    s->last = now_s();
    snprintf(tmp, sizeof(tmp), "%s/.%s.tmp", s->dir, s->id);
    snprintf(dst, sizeof(dst), "%s/%s", s->dir, s->id);
    if (!(f = fopen(tmp, "w")))
        return;
    fprintf(f, "{\"name\":\"%s\",\"percent\":%.1f,\"detail\":\"", name,
            percent);
    /* Printable ASCII only, quotes and backslashes escaped. */
    for (p = detail; p && *p; p++)
        if (*p != '"' && *p != '\\' && (unsigned char)*p >= 0x20)
            fputc(*p, f);
    fprintf(f, "\",\"state\":\"%s\",\"pid\":%ld}\n", state, (long)getpid());
    if (fclose(f) == 0)
        (void)rename(tmp, dst);
    else
        (void)unlink(tmp);
}