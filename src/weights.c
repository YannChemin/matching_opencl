/****************************************************************************
 *
 * MODULE:       libmatchcl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      The weight files of each matcher: folders and download
 *               URLs (the addon's), sha256 digests of the published
 *               files, and the lookup of the TODO's Section 4:
 *               $MATCHCL_MODELS/<dir>, then the addon's variables, then
 *               $HOME/models/<dir>.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "download.h"
#include "log.h"
#include "weights.h"

_Static_assert((int)MATCHCL_ROMA_V2REF == (int)WM_ROMA_V2REF &&
                   (int)MATCHCL_MATCHANYTHING_ROMA ==
                       (int)WM_MATCHANYTHING_ROMA &&
                   (int)MATCHCL_DISK == (int)WM_DISK &&
                   (int)MATCHCL_NMATCHERS == (int)WM_NMATCHERS,
               "enum matchcl_matcher and enum weights_matcher must agree");

/* RoMa's outdoor weights (MIT) and DINOv2 ViT-L/14's (Apache 2.0), the
 * URLs of RoMa's model zoo; the digests are the SHA256SUMS of
 * ~/models/roma. */
#define ROMA_URL                                                               \
    "https://github.com/Parskatt/storage/releases/download/roma/"              \
    "roma_outdoor.pth"
#define DINOV2_URL                                                             \
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/"                     \
    "dinov2_vitl14_pretrain.pth"

/* Efficient LoFTR outdoor weights converted by Hugging Face (Apache
 * 2.0); MatchAnything's Efficient LoFTR weights converted by Hugging
 * Face (Apache 2.0 on that model card), same size. */
#define ELOFTR_URL                                                             \
    "https://huggingface.co/zju-community/efficientloftr/resolve/main/"        \
    "model.safetensors"
#define MATCHANYTHING_URL                                                      \
    "https://huggingface.co/zju-community/matchanything_eloftr/resolve/"       \
    "main/model.safetensors"

/* RoMa v2's refiners and their VGG19-BN, without RoMa v2's DINOv3 and
 * coarse matcher (MIT, extracted from RoMa v2's romav2.0.1.pt); the
 * digest is from the SHA256SUMS of ~/models/romav2. */
#define ROMAV2R_URL                                                            \
    "https://github.com/YannChemin/romav2-refiners/releases/download/"         \
    "v2.0.1-refiners/romav2_refiners.pt"

/* Published DISK weights, trained with depth supervision (the addon's
 * default model=). */
#define DISK_URL                                                               \
    "https://raw.githubusercontent.com/cvlab-epfl/disk/master/depth-save.pth"

/* MatchAnything's RoMa weights: never downloaded (their licence), only
 * from the authors' Google Drive, as weights.zip. */
#define MA_ROMA_DRIVE                                                          \
    "https://drive.google.com/file/d/12L3g9-w8rR9K2L4rYaGaDJ7NqX1D713d/view"

static const struct weights_file w_roma = {
    "roma_outdoor.pth",
    "roma",
    "ROMA_MODELS_DIR",
    ROMA_URL,
    445647516LL,
    "c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba",
    0};

static const struct weights_file w_dinov2 = {
    "dinov2_vitl14_pretrain.pth",
    "roma",
    "ROMA_MODELS_DIR",
    DINOV2_URL,
    1217586395LL,
    "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
    0};

static const struct weights_file w_v2r = {
    "romav2_refiners.pt",
    "romav2",
    "ROMAV2_MODELS_DIR",
    ROMAV2R_URL,
    20485732LL,
    "aee6a6014b89c06e2ddc628c7cdeb6541a44ceb8904b414b2396090baa3cc977",
    0};

static const struct weights_file w_eloftr = {
    "model.safetensors",
    "eloftr",
    "ELOFTR_MODELS_DIR",
    ELOFTR_URL,
    64263488LL,
    "00a5edc343fa222eba763643553548ad37a05aa3d00d266553c9f6cf67bb0e64",
    0};

static const struct weights_file w_ma = {
    "model.safetensors",
    "matchanything",
    "MATCHANYTHING_MODELS_DIR",
    MATCHANYTHING_URL,
    64263488LL,
    "2f9fab3e87396a9de84488cb08b1cc54c82ab9ba510c737cf0a0945c6354b859",
    0};

static const struct weights_file w_ma_roma = {
    "matchanything_roma.ckpt",
    "matchanything",
    "MATCHANYTHING_MODELS_DIR",
    NULL,
    445649931LL,
    "fc85ea43162d606545a7c7491c878fe7fa7db79e7350f83432e0eb5a6898f74d",
    1};

static const struct weights_file w_disk = {
    "depth-save.pth",
    "disk",
    "DISK_MODELS_DIR",
    DISK_URL,
    4375832LL,
    "9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe",
    0};

static const struct weights_file *const files_v2ref[] = {&w_roma, &w_dinov2,
                                                         &w_v2r};
static const struct weights_file *const files_roma[] = {&w_roma, &w_dinov2};
static const struct weights_file *const files_eloftr[] = {&w_eloftr};
static const struct weights_file *const files_ma[] = {&w_ma, &w_ma_roma};
static const struct weights_file *const files_ma_roma[] = {&w_ma_roma,
                                                           &w_dinov2};
static const struct weights_file *const files_disk[] = {&w_disk};

static const char *const names[WM_NMATCHERS] = {
    "roma_v2ref",         "roma", "eloftr", "matchanything",
    "matchanything_roma", "disk"};

const char *weights_name(enum weights_matcher m) { return names[m]; }

enum weights_matcher weights_parse(const char *name)
{
    int i;

    if (!name)
        return WM_NMATCHERS;
    for (i = 0; i < WM_NMATCHERS; i++)
        if (strcmp(name, names[i]) == 0)
            return i;
    return WM_NMATCHERS;
}

const struct weights_file *const *weights_files(enum weights_matcher m, int *n)
{
    switch (m) {
    case WM_ROMA_V2REF:
        *n = 3;
        return files_v2ref;
    case WM_ROMA:
        *n = 2;
        return files_roma;
    case WM_ELOFTR:
        *n = 1;
        return files_eloftr;
    case WM_MATCHANYTHING:
        *n = 2;
        return files_ma;
    case WM_MATCHANYTHING_ROMA:
        *n = 2;
        return files_ma_roma;
    case WM_DISK:
        *n = 1;
        return files_disk;
    case WM_NMATCHERS:
        break;
    }
    *n = 0;
    return NULL;
}

static int file_exists(const char *path)
{
    struct stat st;

    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

void weights_path(const struct weights_file *f, char *path, size_t n)
{
    char cand[PATH_MAX], first[PATH_MAX];
    const char *env;
    int have = 0;

    path[0] = '\0';
    /* 1. The central folder of the library, $MATCHCL_MODELS/<dir>. */
    env = getenv("MATCHCL_MODELS");
    if (env && *env) {
        snprintf(cand, sizeof(cand), "%s/%s/%s", env, f->dir, f->name);
        if (!have) {
            snprintf(first, sizeof(first), "%s", cand);
            have = 1;
        }
        if (file_exists(cand)) {
            snprintf(path, n, "%s", cand);
            return;
        }
    }
    /* 2. The addon's variable, so existing setups keep working. */
    env = getenv(f->env);
    if (env && *env) {
        snprintf(cand, sizeof(cand), "%s/%s", env, f->name);
        if (!have) {
            snprintf(first, sizeof(first), "%s", cand);
            have = 1;
        }
        if (file_exists(cand)) {
            snprintf(path, n, "%s", cand);
            return;
        }
    }
    /* 3. The default folder, $HOME/models/<dir>. */
    env = getenv("HOME");
    if (env && *env) {
        snprintf(cand, sizeof(cand), "%s/models/%s/%s", env, f->dir, f->name);
        if (!have) {
            snprintf(first, sizeof(first), "%s", cand);
            have = 1;
        }
        if (file_exists(cand)) {
            snprintf(path, n, "%s", cand);
            return;
        }
    }
    if (!have)
        mc_fatal(_("No weights folder to look in for <%s>: set MATCHCL_MODELS, "
                   "%s or HOME"),
                 f->name, f->env);
    /* Nothing exists yet: a fetch would put it at the first candidate. */
    snprintf(path, n, "%s", first);
}

/* The central weights folder: $MATCHCL_MODELS when set, else
 * $HOME/models (the first candidate weights_path() resolves to). */
void matchcl_default_models_dir(char *buf, size_t len)
{
    const char *env = getenv("MATCHCL_MODELS");

    if (!buf || len == 0)
        return;
    if (env && *env)
        snprintf(buf, len, "%s", env);
    else {
        env = getenv("HOME");
        if (env && *env)
            snprintf(buf, len, "%s/models", env);
        else
            buf[0] = '\0';
    }
}

enum matchcl_weights_state weights_state_at(const struct weights_file *f,
                                            const char *path)
{
    if (file_exists(path))
        return MATCHCL_W_PRESENT;
    return f->optin ? MATCHCL_W_OPTIN : MATCHCL_W_MISSING;
}

enum matchcl_weights_state weights_state(const struct weights_file *f)
{
    char path[PATH_MAX];

    weights_path(f, path, sizeof(path));
    return weights_state_at(f, path);
}

/* The fetch itself: paths[i] overrides the file weights_files()
 * reports at index i (NULL: resolved as usual). Only weights_fetch()
 * calls it, with no override; the public download primitive is
 * matchcl_download(). */
static int weights_fetch_paths(enum weights_matcher m, const char *const *paths,
                               int offline)
{
    const struct weights_file *const *files;
    char optin_path[PATH_MAX];
    int n, i, rc = MATCHCL_OK, optin = 0;

    if (getenv("MATCHCL_OFFLINE"))
        offline = 1;
    files = weights_files(m, &n);
    optin_path[0] = '\0';
    for (i = 0; i < n; i++) {
        const struct weights_file *f = files[i];
        char path[PATH_MAX];

        if (paths && paths[i])
            snprintf(path, sizeof(path), "%s", paths[i]);
        else
            weights_path(f, path, sizeof(path));
        if (file_exists(path))
            continue;
        if (f->optin) {
            /* Never downloaded: only the opt-in matcher itself needs
             * them, and then the licence note is the answer. */
            if (m == WM_MATCHANYTHING_ROMA) {
                optin = 1;
                snprintf(optin_path, sizeof(optin_path), "%s", path);
            }
            continue;
        }
        if (offline) {
            mc_warning(_("Checkpoint <%s> not found and downloads are off "
                         "(offline=1 or MATCHCL_OFFLINE=1)"),
                       path);
            rc = MATCHCL_EOFFLINE;
            continue;
        }
        /* download_file() announces the size before starting. */
        download_file(f->url, path, f->size, f->sha256);
    }
    if (optin)
        mc_warning(_("MatchAnything's RoMa weights <%s> are not found. They "
                     "are not downloaded automatically: read their licence "
                     "(NOTICE, and the manual's section MatchAnything's "
                     "RoMa), then download weights.zip from <%s> and put "
                     "weights/matchanything_roma.ckpt from it at <%s>"),
                   optin_path, MA_ROMA_DRIVE, optin_path);
    return optin ? MATCHCL_EOPTIN : rc;
}

int weights_fetch(enum weights_matcher m, int offline)
{
    return weights_fetch_paths(m, NULL, offline);
}