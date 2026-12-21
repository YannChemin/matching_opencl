/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Download of missing checkpoints with libcurl: resumable,
 *               size-checked, atomic and safe against concurrent runs.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <curl/curl.h>

#include "download.h"
#include "log.h"
#include "mm.h"
#include "progress.h"
#include "sha256.h"

static long long file_size(const char *path)
{
    struct stat st;

    return stat(path, &st) == 0 && S_ISREG(st.st_mode) ? (long long)st.st_size
                                                       : -1;
}

/* mkdir -p of the folder holding path. */
static void make_parent(const char *path)
{
    char *dir = mc_strdup(path), *p;

    if ((p = strrchr(dir, '/')))
        *p = '\0';
    else {
        mc_free(dir);
        return;
    }
    for (p = dir + 1; *p; p++) {
        if (*p != '/')
            continue;
        *p = '\0';
        if (mkdir(dir, 0777) != 0 && errno != EEXIST)
            mc_fatal(_("Unable to create folder <%s>: %s"), dir,
                     strerror(errno));
        *p = '/';
    }
    if (mkdir(dir, 0777) != 0 && errno != EEXIST)
        mc_fatal(_("Unable to create folder <%s>: %s"), dir, strerror(errno));
    mc_free(dir);
}

struct progress {
    long long offset, total; /* Bytes already on disk, expected size. */
    struct mm_slot *slot;    /* MetaMonitor slot of this file. */
    const char *url;
};

/* Fraction of the whole file, so the callback sees one rising number
 * even when the download resumes. */
static int on_progress(void *data, curl_off_t dltotal, curl_off_t dlnow,
                       curl_off_t ultotal, curl_off_t ulnow)
{
    const struct progress *p = data;
    long long total = p->total ? p->total : p->offset + dltotal;

    (void)ultotal;
    (void)ulnow;
    if (total > 0) {
        double frac = (double)(p->offset + dlnow) / total;

        progress_raw(frac, "downloading");
        mm_write(p->slot, p->url, 100.0 * frac, "downloading", "running", 0);
    }
    return 0;
}

/* Hex sha256 of a whole file. */
static void sha256_file(const char *path, char hex[65])
{
    struct sha256 c;
    unsigned char digest[32], buf[1 << 20];
    size_t n;
    FILE *fp;

    if (!(fp = fopen(path, "rb")))
        mc_fatal(_("Unable to read <%s>: %s"), path, strerror(errno));
    sha256_init(&c);
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0)
        sha256_update(&c, buf, n);
    if (ferror(fp))
        mc_fatal(_("Unable to read <%s>: %s"), path, strerror(errno));
    fclose(fp);
    sha256_final(&c, digest);
    sha256_hex(digest, hex);
}

/* Slot file name of a path: "matchcl-download-<file>", its unsafe
 * characters replaced. */
static void slot_id(const char *path, char *id, size_t n)
{
    static const char prefix[] = "matchcl-download-";
    const char *base = strrchr(path, '/');
    char *o;

    base = base ? base + 1 : path;
    snprintf(id, n, "%s%s", prefix, base);
    for (o = id + sizeof(prefix) - 1; *o; o++)
        if (!(isalnum((unsigned char)*o) || *o == '.' || *o == '_' ||
              *o == '-'))
            *o = '_';
}

void download_file(const char *url, const char *path, long long size,
                   const char *sha256)
{
    char *part, *lock, err[CURL_ERROR_SIZE], id[128];
    struct progress prog;
    struct mm_slot slot;
    long long have;
    CURL *curl;
    CURLcode rc;
    FILE *fp;
    int lfd;

    if (file_size(path) >= 0 && (size == 0 || file_size(path) == size))
        return;

    slot_id(path, id, sizeof(id));
    mm_init(&slot, id);
    make_parent(path);
    mc_asprintf(&part, "%s.part", path);
    mc_asprintf(&lock, "%s.lock", path);

    lfd = open(lock, O_RDWR | O_CREAT, 0666);
    if (lfd < 0)
        mc_fatal(_("Unable to write in the folder of <%s>: %s"), path,
                 strerror(errno));
    if (flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        mc_message(_("Waiting for another process downloading <%s>..."), path);
        if (flock(lfd, LOCK_EX) != 0)
            mc_fatal(_("Unable to lock <%s>: %s"), lock, strerror(errno));
    }
    /* Another process may have completed it meanwhile. */
    if (file_size(path) >= 0 && (size == 0 || file_size(path) == size)) {
        close(lfd);
        mc_free(part);
        mc_free(lock);
        return;
    }

    have = file_size(part);
    if (have < 0 || (size && have >= size))
        have = 0;
    fp = fopen(part, have ? "ab" : "wb");
    if (!fp)
        mc_fatal(_("Unable to write <%s>: %s"), part, strerror(errno));

    if (have)
        mc_message(_("Resuming download of <%s> at %lld MiB..."), url,
                   have >> 20);
    else if (size)
        mc_message(_("Downloading <%s> (%lld MiB) to <%s>..."), url, size >> 20,
                   path);
    else
        mc_message(_("Downloading <%s> to <%s>..."), url, path);

    curl_global_init(CURL_GLOBAL_DEFAULT);
    curl = curl_easy_init();
    if (!curl)
        mc_fatal(_("Unable to initialize libcurl"));
    prog.offset = have;
    prog.total = size;
    prog.slot = &slot;
    prog.url = url;
    err[0] = '\0';
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, err);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "libmatchcl");
    curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, (curl_off_t)have);
    /* Give up on a stalled transfer: below 1 KiB/s for a minute. */
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, on_progress);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &prog);
    rc = curl_easy_perform(curl);
    curl_easy_cleanup(curl);
    curl_global_cleanup();
    if (fclose(fp) != 0 && rc == CURLE_OK)
        mc_fatal(_("Unable to write <%s>: %s"), part, strerror(errno));
    if (rc == CURLE_RANGE_ERROR)
        unlink(part); /* The server cannot resume: start over next time. */
    if (rc != CURLE_OK) {
        mm_write(&slot, url, 0, err[0] ? err : curl_easy_strerror(rc), "failed",
                 1);
        unlink(lock);
        mc_fatal(_("Download of <%s> failed: %s (partial file kept in "
                   "<%s>, the next run resumes it)"),
                 url, err[0] ? err : curl_easy_strerror(rc), part);
    }
    progress_raw(1.0, "downloading");

    have = file_size(part);
    if (size && have != size) {
        mm_write(&slot, url, 0, "wrong size", "failed", 1);
        unlink(part);
        unlink(lock);
        close(lfd);
        mc_fatal(_("Download of <%s> has %lld bytes instead of %lld; "
                   "removed"),
                 url, have, size);
    }
    if (sha256 && *sha256) {
        char got[65];

        sha256_file(part, got);
        if (strcasecmp(got, sha256) != 0) {
            mm_write(&slot, url, 0, "sha256 mismatch", "failed", 1);
            unlink(part);
            unlink(lock);
            close(lfd);
            mc_fatal(_("sha256 of <%s> is %s, expected %s; <%s> removed: "
                       "the published file changed or the download is "
                       "corrupt"),
                     url, got, sha256, part);
        }
    }
    mm_write(&slot, url, 100, "done", "done", 1);
    if (rename(part, path) != 0)
        mc_fatal(_("Unable to rename <%s> to <%s>: %s"), part, path,
                 strerror(errno));
    unlink(lock);
    close(lfd);
    mc_message(_("Checkpoint saved as <%s>"), path);
    mc_free(part);
    mc_free(lock);
}
