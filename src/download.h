/* SPDX-License-Identifier: Unlicense */

#ifndef MATCHCL_DOWNLOAD_H
#define MATCHCL_DOWNLOAD_H

/* Download url to path unless path already exists with size bytes
 * (size 0: any size). The file is written to path.part (resumed if an
 * earlier download was interrupted), checked against size and, when
 * sha256 is given, against its digest (hex, case insensitive; a
 * mismatch removes the file), then renamed into place; concurrent
 * processes fetching the same file wait for each other. Progress goes
 * to the context's progress callback and to a MetaMonitor slot,
 * https://github.com/YannChemin/MetaMonitor, named after the file.
 * Missing parent folders are created. Fatal on any failure. */
void download_file(const char *url, const char *path, long long size,
                   const char *sha256);

#endif /* MATCHCL_DOWNLOAD_H */
